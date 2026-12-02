"""Persistent paper memory in a Chroma vector database (via `langchain-chroma`).

Every analyzed paper is stored with its embedding, AI summary, authors and the
topics it appeared in. Later runs use it to:

- reuse summaries of papers seen before (same OpenAlex id) or of near-duplicates
  (cosine >= DUPLICATE_SIMILARITY, e.g. preprint vs. journal version), so they
  skip PDF download and most of the LLM tokens;
- skip re-embedding known papers (stored vectors preload the embedder);
- provide author history for recognizing recurring research groups.

One collection per embedding model, because vector sizes differ.
"""

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient
from langchain_chroma import Chroma

from research_bot.embeddings import DUPLICATE_SIMILARITY, OpenRouterEmbeddings, paper_text
from research_bot.openalex import Paper

DB_DIR = Path(__file__).resolve().parents[2] / "data" / "vectordb"
_write_lock = threading.Lock()


@dataclass(frozen=True)
class CachedPaper:
    stored_id: str  # OpenAlex id of the stored paper
    title: str
    summary: str
    similarity: float  # 1.0 for the same paper id

    @property
    def is_duplicate(self) -> bool:
        return self.similarity < 1.0


_client_lock = threading.Lock()
_client_instance: chromadb.ClientAPI | None = None


def _client() -> chromadb.ClientAPI:
    """One shared Chroma client per process, created under a lock.

    Chroma's client creation is not thread-safe: parallel agents creating it at
    once can get a half-started shared system ("Could not connect to tenant"),
    and the failing one then stops it for everyone (KeyError on the DB path,
    "RustBindingsAPI has no attribute bindings"). A client broken that way is
    replaced, after resetting Chroma's process-wide system cache.
    """
    global _client_instance
    with _client_lock:
        if _client_instance is not None:
            try:
                _client_instance.heartbeat()
                return _client_instance
            except Exception:
                _client_instance = None
                SharedSystemClient.clear_system_cache()
        DB_DIR.mkdir(parents=True, exist_ok=True)
        try:
            _client_instance = chromadb.PersistentClient(path=str(DB_DIR))
        except Exception:
            # A stale or stopped system from an earlier failure: reset and retry once.
            SharedSystemClient.clear_system_cache()
            _client_instance = chromadb.PersistentClient(path=str(DB_DIR))
        return _client_instance


def _collection_name(embedding_model: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", embedding_model).strip("-._")
    return f"papers-{slug}"[:60]


class PaperStore:
    def __init__(self, embeddings: OpenRouterEmbeddings) -> None:
        self.embeddings = embeddings
        self.db = Chroma(
            client=_client(),
            collection_name=_collection_name(embeddings.model),
            embedding_function=embeddings,
            collection_configuration={"hnsw": {"space": "cosine"}},
        )

    def preload_vectors(self, papers: list[Paper]) -> int:
        """Load stored vectors of known papers into the embedder's cache."""
        if not papers:
            return 0
        found = self.db.get(ids=[p.id for p in papers], include=["embeddings"])
        by_id = {p.id: p for p in papers}
        for pid, vector in zip(found["ids"], found["embeddings"]):
            self.embeddings.remember(paper_text(by_id[pid]), list(vector))
        return len(found["ids"])

    def lookup(self, papers: list[Paper]) -> dict[str, CachedPaper]:
        """Find stored summaries for `papers` by id, else by near-duplicate vector."""
        if not papers:
            return {}
        result: dict[str, CachedPaper] = {}
        found = self.db.get(ids=[p.id for p in papers], include=["metadatas"])
        for pid, meta in zip(found["ids"], found["metadatas"]):
            if meta and meta.get("summary"):
                result[pid] = CachedPaper(pid, str(meta.get("title", "")), str(meta["summary"]), 1.0)

        if self.db._collection.count() == 0:
            return result
        for paper in papers:
            if paper.id in result:
                continue
            vector = self.embeddings.embed_query(paper_text(paper))
            hits = self.db.similarity_search_by_vector_with_relevance_scores(vector, k=1)
            if not hits:
                continue
            doc, distance = hits[0]
            similarity = 1.0 - float(distance)  # Cosine distance -> similarity
            meta = doc.metadata or {}
            if similarity >= DUPLICATE_SIMILARITY and meta.get("summary"):
                result[paper.id] = CachedPaper(
                    str(meta.get("paper_id", "")), str(meta.get("title", "")), str(meta["summary"]), similarity
                )
        return result

    def upsert(self, papers: list[Paper], summaries: dict[str, str], topic_key: str) -> int:
        """Store papers (with their summaries, authors and topic) for later runs."""
        if not papers:
            return 0
        existing = self.db.get(ids=[p.id for p in papers], include=["metadatas"])
        old_meta = dict(zip(existing["ids"], existing["metadatas"]))
        metadatas = []
        for p in papers:
            old = old_meta.get(p.id) or {}
            topics = set(filter(None, str(old.get("topics", "")).split(","))) | {topic_key}
            metadatas.append(
                {
                    "paper_id": p.id,
                    "title": p.title,
                    "published": p.published,
                    "publisher": p.publisher,
                    "open_access": p.is_open_access,
                    "summary": summaries.get(p.id) or str(old.get("summary", "")),
                    "topics": ",".join(sorted(topics)),
                    "authors_json": json.dumps(p.author_list),
                }
            )
        with _write_lock:
            # add_texts with existing ids upserts; vectors come from the embedder's cache.
            self.db.add_texts([paper_text(p) for p in papers], metadatas=metadatas, ids=[p.id for p in papers])
        return len(papers)

    def author_history(self, exclude_ids: set[str]) -> dict[str, list[tuple[str, str, str]]]:
        """Authors of every stored paper (except `exclude_ids`), keyed by paper id."""
        stored = self.db.get(include=["metadatas"])
        history = {}
        for pid, meta in zip(stored["ids"], stored["metadatas"]):
            if pid in exclude_ids or not meta:
                continue
            history[pid] = [tuple(a) for a in json.loads(str(meta.get("authors_json") or "[]"))]
        return history

    def size(self) -> int:
        return self.db._collection.count()
