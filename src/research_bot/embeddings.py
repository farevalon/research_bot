"""OpenRouter embeddings as a LangChain `Embeddings`, plus relevance ranking.

`langchain-openrouter` only ships a chat model, so this small class calls
OpenRouter's OpenAI-compatible /embeddings endpoint and records token usage and
cost for every request.
"""

import os
from dataclasses import replace

import numpy as np
import requests
from langchain_core.embeddings import Embeddings

from research_bot.openalex import Paper

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
# OpenRouter embedding model id -> display name ("" turns the relevance filter off).
EMBEDDING_OPTIONS = {
    "openai/text-embedding-3-small": "OpenAI text-embedding-3-small",
    "openai/text-embedding-3-large": "OpenAI text-embedding-3-large",
    "mistralai/mistral-embed-2312": "Mistral Embed",
    "qwen/qwen3-embedding-8b": "Qwen3 Embedding 8B",
    "google/gemini-embedding-2": "Gemini Embedding 2",
    "": "Off (no relevance filter)",
}
# Share of search candidates kept after relevance ranking; the newest papers
# are then picked from these.
RELEVANCE_KEEP_SHARE = 0.5
MAX_EMBED_CHARS = 2000


# Cosine similarity at or above which two papers count as the same work
# (e.g. a preprint and its journal version).
DUPLICATE_SIMILARITY = 0.95


def paper_text(paper: Paper) -> str:
    """The text embedded for a paper (also stored in the vector database)."""
    return f"{paper.title}\n{paper.abstract}"[:MAX_EMBED_CHARS]


class OpenRouterEmbeddings(Embeddings):
    """LangChain embeddings backed by OpenRouter.

    `usage` logs each request. Vectors are memoized by text, and `remember`
    can preload vectors (e.g. from the vector database) so known texts are
    never sent again.
    """

    def __init__(self, model: str, batch_size: int = 64, timeout: int = 60) -> None:
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout
        self.usage: list[dict] = []
        self._memo: dict[str, list[float]] = {}

    def drain_usage(self) -> list[dict]:
        """Return the usage entries logged since the last call and clear them."""
        drained, self.usage = self.usage, []
        return drained

    def remember(self, text: str, vector: list[float]) -> None:
        self._memo[text[:MAX_EMBED_CHARS] or " "] = list(vector)

    def _request(self, batch: list[str]) -> list[list[float]]:
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        response = requests.post(
            OPENROUTER_EMBEDDINGS_URL,
            json={"model": self.model, "input": batch},
            headers={"Authorization": f"Bearer {key}", "X-Title": "Research bot"},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"OpenRouter embeddings returned {response.status_code}: {response.text[:300]}"
            )
        body = response.json()
        usage = body.get("usage") or {}
        self.usage.append(
            {
                "kind": "embedding",
                "model": body.get("model", self.model),
                "input_tokens": usage.get("prompt_tokens") or usage.get("total_tokens") or 0,
                "output_tokens": 0,
                "cost": float(usage.get("cost") or 0.0),
            }
        )
        return [d["embedding"] for d in sorted(body["data"], key=lambda d: d["index"])]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        keys = [t[:MAX_EMBED_CHARS] or " " for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in self._memo))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            for text, vector in zip(batch, self._request(batch)):
                self._memo[text] = vector
        return [self._memo[k] for k in keys]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / (np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-12)


def rank_by_relevance(
    papers: list[Paper], topic_profile: str, embeddings: Embeddings, min_keep: int = 1
) -> list[Paper]:
    """Drop near-duplicates, then keep the papers most similar to the topic.

    Near-duplicates (cosine >= DUPLICATE_SIMILARITY) keep the open-access,
    newest copy. Of the unique papers, the top RELEVANCE_KEEP_SHARE (but at
    least `min_keep`, so the paper list can still be filled) are returned with
    `relevance` set, in their original order.
    """
    if not papers:
        return []
    query = _normalize(np.asarray(embeddings.embed_query(topic_profile), dtype=float))
    docs = _normalize(np.asarray(embeddings.embed_documents([paper_text(p) for p in papers]), dtype=float))

    # Newest first, then open access first (stable sort keeps date order).
    preference = sorted(range(len(papers)), key=lambda i: papers[i].published, reverse=True)
    preference.sort(key=lambda i: not papers[i].is_open_access)
    unique: list[int] = []
    for i in preference:
        if not unique or float(np.max(docs[unique] @ docs[i])) < DUPLICATE_SIMILARITY:
            unique.append(i)

    sims = docs @ query
    keep = max(1, min_keep, round(len(unique) * RELEVANCE_KEEP_SHARE))
    kept = set(sorted(unique, key=lambda i: -sims[i])[:keep])
    return [
        replace(p, relevance=round(float(sims[i]), 3)) for i, p in enumerate(papers) if i in kept
    ]

