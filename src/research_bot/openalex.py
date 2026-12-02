"""Fetch recent papers from the OpenAlex API (https://docs.openalex.org).

Only papers from the selected sources among IEEE, Springer (Nature),
Copernicus and arXiv are returned.
Each publisher gets its own pool of open-access candidates, so a large
publisher can't crowd out the others. Up to MAX_ABSTRACT_ONLY_SHARE of the
returned list is reserved for closed (abstract-only) papers; open-access
papers fill the rest.
"""

import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta

import requests

OPENALEX_URL = "https://api.openalex.org/works"
# Relevance-ranked candidates fetched per query; the newest are kept.
CANDIDATE_POOL = 50
MAX_ABSTRACT_ONLY_SHARE = 0.30
RATE_LIMIT_RETRIES = 3

# OpenAlex publisher IDs (matched against the publisher lineage, so imprints
# such as Springer Science+Business Media are included under Springer Nature).
PUBLISHERS = {
    "P4310319808": "IEEE",
    "P4322697011": "IEEE",
    "P4310319965": "Springer",
    "P4310313756": "Copernicus",
}
ARXIV = "arXiv"
ARXIV_SOURCE_ID = "S4306400194"
# Every selectable source, in display order.
ALL_PUBLISHERS = ["IEEE", "Springer", "Copernicus", ARXIV]

SELECT_FIELDS = (
    "id,title,publication_date,doi,authorships,primary_location,"
    "best_oa_location,open_access,abstract_inverted_index,cited_by_count"
)


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    authors: str
    venue: str
    publisher: str  # IEEE, Springer, Copernicus or arXiv
    published: str  # ISO date
    url: str
    pdf_url: str  # Open-access PDF, empty when none
    is_open_access: bool
    cited_by: int
    abstract: str
    relevance: float | None = None  # Cosine similarity to the topic, if ranked
    # (author key, display name, first institution); key is the OpenAlex author id
    author_list: tuple[tuple[str, str, str], ...] = ()


def _author_list(authorships: list[dict]) -> tuple[tuple[str, str, str], ...]:
    result = []
    for a in authorships:
        author = a.get("author") or {}
        name = author.get("display_name") or ""
        if not name:
            continue
        institutions = a.get("institutions") or []
        institution = (institutions[0].get("display_name") or "") if institutions else ""
        key = _short_id(author.get("id")) or name.lower()
        result.append((key, name, institution))
    return tuple(result)


def _short_id(openalex_url: str | None) -> str:
    return (openalex_url or "").rsplit("/", 1)[-1]


def _rebuild_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; rebuild the text."""
    if not inverted_index:
        return ""
    positions = [(pos, word) for word, poss in inverted_index.items() for pos in poss]
    return " ".join(word for _, word in sorted(positions))


def _format_authors(authorships: list[dict], limit: int = 3) -> str:
    names = [(a.get("author") or {}).get("display_name") or "" for a in authorships]
    names = [n for n in names if n]
    if len(names) > limit:
        return ", ".join(names[:limit]) + " et al."
    return ", ".join(names)


def _publisher_label(source: dict, allowed: set[str]) -> str:
    if _short_id(source.get("id")) == ARXIV_SOURCE_ID:
        return ARXIV
    for org in source.get("host_organization_lineage") or []:
        label = PUBLISHERS.get(_short_id(org))
        if label in allowed:
            return label
    # Matched through its arXiv copy (version of record elsewhere or deselected).
    return ARXIV


def _to_paper(work: dict, allowed: set[str]) -> Paper:
    location = work.get("primary_location") or {}
    source = location.get("source") or {}
    oa_location = work.get("best_oa_location") or {}
    open_access = work.get("open_access") or {}
    is_oa = bool(open_access.get("is_oa"))
    return Paper(
        id=_short_id(work["id"]),
        title=(work.get("title") or "Untitled").strip(),
        authors=_format_authors(work.get("authorships") or []),
        venue=source.get("display_name") or "",
        publisher=_publisher_label(source, allowed),
        published=work.get("publication_date") or "",
        url=work.get("doi") or location.get("landing_page_url") or work["id"],
        pdf_url=(oa_location.get("pdf_url") or open_access.get("oa_url") or "") if is_oa else "",
        is_open_access=is_oa,
        cited_by=work.get("cited_by_count") or 0,
        abstract=_rebuild_abstract(work.get("abstract_inverted_index")),
        author_list=_author_list(work.get("authorships") or []),
    )


def _query(base_filters: list[str], extra_filters: list[str], allowed: set[str]) -> list[Paper]:
    params: dict[str, str | int] = {
        "filter": ",".join(base_filters + extra_filters),
        "per_page": CANDIDATE_POOL,
        "select": SELECT_FIELDS,
    }
    if api_key := os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = api_key
    # Parallel topic runs can briefly exceed the per-second rate limit: back off
    # and retry. A 429 that persists means the daily budget is exhausted.
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        response = requests.get(OPENALEX_URL, params=params, timeout=30)
        if response.status_code != 429:
            break
        if attempt < RATE_LIMIT_RETRIES:
            time.sleep(1.5 * 2**attempt)
    if response.status_code == 429:
        raise RuntimeError(
            "OpenAlex rate limit or daily request budget exhausted. Add a free "
            "OPENALEX_API_KEY (https://openalex.org/settings/api) to .env, lower the "
            "parallel workers, or try again later."
        )
    response.raise_for_status()
    return [_to_paper(w, allowed) for w in response.json().get("results", [])]


def _dedupe_newest_first(papers: list[Paper]) -> list[Paper]:
    """Drop repeats (same work, or preprint + journal version with one title)."""
    seen: set[str] = set()
    unique = []
    for p in sorted(papers, key=lambda p: p.published, reverse=True):
        keys = {p.id, p.title.lower()}
        if not keys & seen:
            seen |= keys
            unique.append(p)
    return unique


def max_abstract_only(
    open_count: int, limit: int, share: float = MAX_ABSTRACT_ONLY_SHARE
) -> int:
    """Most closed papers allowed so they stay within `share` (0-1) of the list."""
    if share >= 1:
        return max(0, limit - open_count)
    by_share = int(open_count * share / (1 - share) + 1e-9)
    return max(0, min(limit - open_count, by_share))


def fetch_recent_papers(
    query: str,
    lookback_days: int,
    limit: int = 15,
    max_abstract_share: float = MAX_ABSTRACT_ONLY_SHARE,
    publishers: list[str] | None = None,
    relevance_filter: Callable[[list[Paper]], list[Paper]] | None = None,
    balance_publishers: bool = False,
) -> list[Paper]:
    """Return up to `limit` recent papers on `query`, open access first.

    `publishers` limits the sources (labels from ALL_PUBLISHERS; default all).
    `relevance_filter`, if given, receives all candidates and returns the ones
    to keep (e.g. the most semantically relevant) before the newest are picked.
    Up to `max_abstract_share` (0-1) of the returned list is reserved for
    abstract-only (closed) papers when there are any; open access fills the rest. `balance_publishers` picks round-robin across publishers
    (newest first within each) instead of the newest overall.
    """
    allowed = set(publishers if publishers is not None else ALL_PUBLISHERS)
    publisher_ids = [pid for pid, label in PUBLISHERS.items() if label in allowed]
    if not publisher_ids and ARXIV not in allowed:
        return []

    today = date.today()
    start = today - timedelta(days=lookback_days)
    base = [
        f"title_and_abstract.search:{query}",
        f"from_publication_date:{start.isoformat()}",
        f"to_publication_date:{today.isoformat()}",
        "has_abstract:true",
    ]

    def lineage_filter(ids: list[str]) -> str:
        return "primary_location.source.host_organization_lineage:" + "|".join(ids)

    # Run the OpenAlex queries concurrently: one open-access query per
    # publisher (each with its own candidate pool, so e.g. Springer can't crowd
    # out IEEE Access), one for closed papers of all publishers, one for arXiv.
    queries: dict[str, list[str]] = {}
    for label in dict.fromkeys(PUBLISHERS[pid] for pid in publisher_ids):
        ids = [pid for pid, name in PUBLISHERS.items() if name == label]
        queries[f"open:{label}"] = [lineage_filter(ids), "is_oa:true"]
    # arXiv is always open access, so only publishers add abstract-only papers.
    if publisher_ids and max_abstract_share > 0:
        queries["closed"] = [lineage_filter(publisher_ids), "is_oa:false"]
    if ARXIV in allowed:
        queries["arxiv"] = [f"locations.source.id:{ARXIV_SOURCE_ID}"]
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        futures = {name: pool.submit(_query, base, extra, allowed) for name, extra in queries.items()}
        results = {name: future.result() for name, future in futures.items()}

    # Dedupe open access first, so an OA copy wins over the closed version.
    open_candidates = _dedupe_newest_first(
        [p for name, papers in results.items() if name != "closed" for p in papers]
    )
    open_titles = {p.title.lower() for p in open_candidates}
    closed_candidates = [
        p for p in _dedupe_newest_first(results.get("closed", [])) if p.title.lower() not in open_titles
    ]
    candidates = sorted(
        open_candidates + closed_candidates, key=lambda p: p.published, reverse=True
    )
    if relevance_filter and candidates:
        candidates = relevance_filter(candidates)

    open_all = [p for p in candidates if p.is_open_access]
    closed_all = [p for p in candidates if not p.is_open_access]
    # Reserve up to the share for abstract-only papers; open access fills the
    # rest. If open access runs short, the share still caps abstract-only papers.
    reserved = min(len(closed_all), int(limit * max_abstract_share + 1e-9))
    n_open = min(len(open_all), limit - reserved)
    n_closed = min(len(closed_all), max_abstract_only(n_open, limit, max_abstract_share))

    selected = _pick(open_all, n_open, balance_publishers) + _pick(
        closed_all, n_closed, balance_publishers
    )
    return sorted(selected, key=lambda p: p.published, reverse=True)


def _pick(papers: list[Paper], k: int, balance_publishers: bool) -> list[Paper]:
    """Take `k` papers (given newest first), optionally round-robin across publishers."""
    if not balance_publishers:
        return papers[:k]
    queues: dict[str, list[Paper]] = {}
    for p in papers:  # Publishers ordered by their newest paper
        queues.setdefault(p.publisher, []).append(p)
    picked: list[Paper] = []
    while len(picked) < k and any(queues.values()):
        for queue in queues.values():
            if queue and len(picked) < k:
                picked.append(queue.pop(0))
    return picked
