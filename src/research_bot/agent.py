r"""Research agent: a LangGraph workflow that searches, reads and analyzes papers.

The search step optionally ranks candidates by embedding similarity to the
topic (OpenRouter embeddings) and drops the least relevant half. Every model
call records its tokens and cost in `state["usage"]`.

    search_papers -> read_full_texts -> analyze -> END
                 \-> END (no papers found)

The analysis step calls an OpenRouter model through LangChain
(`langchain-openrouter`) with structured output, so the result can be both
rendered as text and plotted (themes, methods and trend momentum).
"""

import os
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Any, TypedDict

from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from research_bot.embeddings import OpenRouterEmbeddings, rank_by_relevance
from research_bot.fulltext import fetch_full_texts
from research_bot.groups import ResearchGroup, identify_groups
from research_bot.openalex import Paper, fetch_recent_papers, max_abstract_only
from research_bot.runner import Job
from research_bot.topics import TOPICS, Topic
from research_bot.vectorstore import CachedPaper, PaperStore

DEFAULT_MODEL = "openai/gpt-6-luna"
# OpenRouter model id -> display name for the model dropdown.
MODEL_OPTIONS = {
    "openai/gpt-6-luna": "GPT-6 Luna (OpenAI)",
    "openai/gpt-6-luna-pro": "GPT-6 Luna Pro (OpenAI)",
    "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5 (Anthropic)",
    "mistralai/mistral-large-4-0": "Mistral Large 4 (Mistral)",
    "mistralai/mistral-medium-3-5": "Mistral Medium 3.5 (Mistral)",
}
MAX_ABSTRACT_CHARS = 2500
PAPER_LIMIT = 15  # Default number of papers per topic
MAX_PAPER_LIMIT = 30

TOPICS_BY_KEY = {t.key: t for t in TOPICS}


# --- Structured output schema --------------------------------------------------


class PaperInsight(BaseModel):
    id: str = Field(description="The exact paper id from the input.")
    summary: str = Field(
        description="3-4 sentences for open-access papers: problem, method/data, key "
        "findings and any stated limitation. Empty string for abstract-only papers."
    )
    themes: list[str] = Field(description="1-3 labels copied exactly from `themes`.")
    methods: list[str] = Field(description="1-3 labels copied exactly from `methods`.")
    application_domains: list[str] = Field(
        description="1-2 labels copied exactly from `application_domains`."
    )
    technologies: list[str] = Field(
        default_factory=list,
        description="1-4 labels copied exactly from `technologies` (empty if that list is empty).",
    )


class TrendScore(BaseModel):
    trend: str = Field(description="Short name (max 4 words) of an emerging trend.")
    momentum: int = Field(description="Momentum from 0 (fading) to 10 (rapidly growing).")
    rationale: str = Field(description="One sentence citing the evidence in these papers.")


class TopicAnalysis(BaseModel):
    themes: list[str] = Field(
        description="5-8 short labels (max 4 words) for the research themes across all papers."
    )
    methods: list[str] = Field(
        description="5-8 short labels (max 4 words) for the methods, models or data "
        "sources used across all papers, e.g. 'Deep learning', 'Sentinel-2 imagery'."
    )
    application_domains: list[str] = Field(
        description="4-8 short labels (max 4 words) for the use cases / application "
        "domains the papers address, e.g. 'Urban air monitoring', 'Coastal management', "
        "'Agriculture', 'Public health', 'Disaster response'."
    )
    technologies: list[str] = Field(
        default_factory=list,
        description="Only when the prompt asks for it, otherwise empty: 6-10 short labels "
        "(max 4 words) for the sensors, devices and enabling technologies used across all "
        "papers, e.g. 'Low-cost PM2.5 sensor', 'LoRaWAN', 'ESP32 microcontroller', 'Edge AI'.",
    )
    papers: list[PaperInsight] = Field(description="One entry for every paper.")
    trends: list[TrendScore] = Field(description="5-8 emerging trends in this topic.")
    overall_summary: str = Field(
        description="Markdown overview (1-2 short paragraphs) of what this recent work "
        "covers and the directions it is taking."
    )
    assessment: str = Field(
        description="Markdown assessment with bolded headings **State of the field**, "
        "**Strengths**, **Gaps and limitations** and **Opportunities**, each followed by "
        "bullet points. Reference papers by short title where useful."
    )

    def theme_counts(self) -> Counter[str]:
        return count_labels(self.themes, (p.themes for p in self.papers))

    def method_counts(self) -> Counter[str]:
        return count_labels(self.methods, (p.methods for p in self.papers))

    def domain_counts(self) -> Counter[str]:
        return count_labels(self.application_domains, (p.application_domains for p in self.papers))

    def technology_counts(self) -> Counter[str]:
        return count_labels(self.technologies, (p.technologies for p in self.papers))


def count_labels(vocabulary: list[str], per_paper: Any) -> Counter[str]:
    """Count papers per label, ignoring labels the model invented off-list."""
    canonical = {label.lower(): label for label in vocabulary}
    counts: Counter[str] = Counter({label: 0 for label in vocabulary})
    for labels in per_paper:
        matched = {canonical[lbl.lower()] for lbl in labels if lbl.lower() in canonical}
        for label in matched:
            counts[label] += 1
    return counts


SYSTEM_PROMPT = """You are a senior research analyst writing a briefing for an \
environmental-science research group. You read recent papers and produce \
accurate, concise, evidence-based summaries and assessments. Use only the \
information provided; never invent results, numbers or datasets."""


TECH_INSTRUCTION = """
Also define the `technologies` vocabulary (sensors, devices, connectivity and computing technologies, e.g. specific sensor types, LoRaWAN, NB-IoT, edge AI) and tag each paper's `technologies` from it."""


def _build_prompt(
    topic: Topic,
    papers: list[Paper],
    full_texts: dict[str, str],
    cache: dict[str, CachedPaper],
    groups: dict[str, ResearchGroup],
    paper_groups: dict[str, list[str]],
) -> str:
    blocks = []
    for p in papers:
        if p.id in cache:
            # Already summarized in an earlier run: send the stored summary only.
            access, body = "cached", f"Stored summary: {cache[p.id].summary}"
        elif not p.is_open_access:
            access, body = "abstract-only", f"Abstract: {p.abstract[:MAX_ABSTRACT_CHARS]}"
        elif p.id in full_texts:
            access, body = "open-access-full-text", f"Full text (excerpt): {full_texts[p.id]}"
        else:
            access, body = "open-access-abstract", f"Abstract: {p.abstract[:MAX_ABSTRACT_CHARS]}"
        group_line = ", ".join(groups[g].label for g in paper_groups.get(p.id, []))
        blocks.append(
            f'<paper id="{p.id}" access="{access}">\nTitle: {p.title}\n'
            f"Published: {p.published}\nVenue: {p.venue or 'n/a'} ({p.publisher})\n"
            f"Research groups: {group_line or 'none identified'}\n{body}\n</paper>"
        )
    return f"""Topic: {topic.label}
Focus areas: {topic.focus}

These are the {len(papers)} most recent papers on this topic from \
{", ".join(sorted({p.publisher for p in papers}))}. Give an empty summary to \
papers with access="abstract-only" (not open access) or access="cached" \
(already summarized), but tag the themes, methods and application domains of \
every paper and use all of them for the overall summary, trends and \
assessment. When full text is given, summarize from it rather than repeating \
the abstract. Research groups are recurring author clusters with stable ids \
(e.g. RG-1A2B3C); mention notable active groups by id in the overall summary.{TECH_INSTRUCTION if topic.track_technologies else ""}

{"\n\n".join(blocks)}"""


# --- Graph -----------------------------------------------------------------------


class ResearchState(TypedDict, total=False):
    topic_key: str
    query: str
    lookback_days: int
    model: str
    max_abstract_share: float  # 0-1 cap on abstract-only papers in the list
    publishers: list[str]  # Selected sources (labels from openalex.ALL_PUBLISHERS)
    parallel_workers: int  # Concurrent PDF downloads
    max_papers: int  # Papers selected per topic
    balance_publishers: bool  # Round-robin across sources
    embedding_model: str  # OpenRouter embedding model ("" = no ranking, no vector DB)
    usage: list[dict]  # One entry per LLM/embedding request: tokens and cost
    papers: list[Paper]
    cache: dict[str, CachedPaper]  # Papers whose summary came from the vector DB
    groups: list[ResearchGroup]
    paper_groups: dict[str, list[str]]  # paper id -> research group ids
    memory_size: int  # Papers in the vector DB after this run
    full_texts: dict[str, str]
    analysis: TopicAnalysis | None
    skipped_analysis: str  # Reason the AI step did not run
    ran_at: str  # Set by the app when the run finishes
    # Run-scoped helpers (cleared by the last step; never persisted)
    embedder: OpenRouterEmbeddings | None
    store: PaperStore | None


RUNTIME_KEYS = ("embedder", "store")


def has_api_key() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


def default_model() -> str:
    return os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)


def _with_embedding_usage(state: ResearchState) -> list[dict]:
    embedder = state.get("embedder")
    return [*state.get("usage", []), *(embedder.drain_usage() if embedder else [])]


def search_papers(state: ResearchState) -> ResearchState:
    topic = TOPICS_BY_KEY[state["topic_key"]]
    embedder: OpenRouterEmbeddings | None = None
    store: PaperStore | None = None
    relevance_filter = None
    if state.get("embedding_model") and has_api_key():
        embedder = OpenRouterEmbeddings(state["embedding_model"])
        store = PaperStore(embedder)
        profile = f"{topic.label}. Research on {topic.focus}. Search terms: {state['query']}"

        def relevance_filter(candidates: list[Paper]) -> list[Paper]:
            store.preload_vectors(candidates)  # Known papers need no new embedding
            # Keep enough candidates that the list can still be filled after the
            # open-access preference and the abstract-only cap.
            return rank_by_relevance(candidates, profile, embedder, min_keep=2 * limit)

    limit = state.get("max_papers", PAPER_LIMIT)
    papers = fetch_recent_papers(
        state["query"],
        state["lookback_days"],
        limit=limit,
        max_abstract_share=state["max_abstract_share"],
        publishers=state["publishers"],
        relevance_filter=relevance_filter,
        balance_publishers=state.get("balance_publishers", False),
    )
    if store and len(papers) < limit:
        papers = _fill_from_memory(papers, store, state, limit)
    update: ResearchState = {"papers": papers, "embedder": embedder, "store": store}
    update["usage"] = _with_embedding_usage({**state, **update})
    if not papers:  # The run ends here: drop run-scoped helpers
        update.update({"embedder": None, "store": None})
    return update


def _fill_from_memory(
    papers: list[Paper], store: PaperStore, state: ResearchState, limit: int
) -> list[Paper]:
    """Fill free slots with this topic's papers from earlier searches (no new model calls).

    Only stored papers inside the publication window and from the selected
    sources are used, newest first; the abstract-only cap still applies.
    """
    since = (date.today() - timedelta(days=state["lookback_days"])).isoformat()
    titles = {p.title.lower() for p in papers}
    stored = [
        p
        for p in store.topic_papers(
            state["topic_key"], since, set(state["publishers"]), {p.id for p in papers}
        )
        if p.title.lower() not in titles
    ]
    selected = list(papers)
    for p in [*(p for p in stored if p.is_open_access), *(p for p in stored if not p.is_open_access)]:
        if len(selected) >= limit:
            break
        n_open = sum(q.is_open_access for q in selected)
        n_closed = len(selected) - n_open
        if not p.is_open_access and n_closed + 1 > max_abstract_only(
            n_open, limit, state["max_abstract_share"]
        ):
            continue
        selected.append(p)
    # Stored vectors go into the embedder's cache, so saving these papers again
    # at the end of the run needs no new embedding.
    store.preload_vectors([p for p in selected if p.id not in {q.id for q in papers}])
    return sorted(selected, key=lambda p: p.published, reverse=True)


def check_memory(state: ResearchState) -> ResearchState:
    """Reuse stored summaries (same or near-duplicate papers); find research groups."""
    papers, store = state["papers"], state.get("store")
    cache = store.lookup(papers) if store else {}
    history = store.author_history({p.id for p in papers}) if store else {}
    groups, paper_groups = identify_groups(papers, history)
    return {
        "cache": cache,
        "groups": groups,
        "paper_groups": paper_groups,
        "usage": _with_embedding_usage(state),
    }


def read_full_texts(state: ResearchState) -> ResearchState:
    cache = state.get("cache", {})
    new_papers = [p for p in state["papers"] if p.id not in cache]
    return {"full_texts": fetch_full_texts(new_papers, state["parallel_workers"])}


def analyze(state: ResearchState) -> ResearchState:
    if not has_api_key():
        return {"analysis": None, "skipped_analysis": "OPENROUTER_API_KEY is not set."}
    model = ChatOpenRouter(
        model=state["model"],
        temperature=0.2,
        max_tokens=12_000,
        app_title="Research bot",
        max_retries=2,
    )
    # include_raw keeps the AIMessage so token usage and cost can be recorded.
    structured = model.with_structured_output(TopicAnalysis, include_raw=True)
    topic = TOPICS_BY_KEY[state["topic_key"]]
    cache = state.get("cache", {})
    groups = {g.id: g for g in state.get("groups", [])}
    prompt = _build_prompt(
        topic,
        state["papers"],
        state.get("full_texts", {}),
        cache,
        groups,
        state.get("paper_groups", {}),
    )
    result = structured.invoke([("system", SYSTEM_PROMPT), ("human", prompt)])
    assert isinstance(result, dict)
    raw = result.get("raw")
    usage = [*state.get("usage", [])]
    if raw is not None:
        tokens = getattr(raw, "usage_metadata", None) or {}
        usage.append(
            {
                "kind": "chat",
                "model": raw.response_metadata.get("model_name", state["model"]),
                "input_tokens": tokens.get("input_tokens", 0),
                "output_tokens": tokens.get("output_tokens", 0),
                "cost": float(raw.response_metadata.get("cost") or 0.0),
            }
        )
    analysis = result.get("parsed")
    if not isinstance(analysis, TopicAnalysis):
        # Keep the usage (the call was billed) and report instead of raising.
        error = result.get("parsing_error") or "the model returned no structured analysis"
        return {
            "analysis": None,
            "skipped_analysis": f"Could not parse the model's analysis: {error}. "
            "Try running again or pick another model.",
            "usage": usage,
        }
    # Fill in the stored summaries the model was told not to rewrite.
    insights = {p.id: p for p in analysis.papers}
    for pid, cached in cache.items():
        if pid in insights and not insights[pid].summary:
            insights[pid].summary = cached.summary
        elif pid not in insights:
            analysis.papers.append(
                PaperInsight(
                    id=pid, summary=cached.summary, themes=[], methods=[], application_domains=[]
                )
            )
    return {"analysis": analysis, "usage": usage}


def store_results(state: ResearchState) -> ResearchState:
    """Save papers and summaries to the vector DB, then drop run-scoped helpers."""
    store = state.get("store")
    memory_size = 0
    if store:
        analysis = state.get("analysis")
        summaries = {p.id: p.summary for p in analysis.papers} if analysis else {}
        store.upsert(state["papers"], summaries, state["topic_key"])
        memory_size = store.size()
    return {
        "memory_size": memory_size,
        "usage": _with_embedding_usage(state),
        "embedder": None,
        "store": None,
    }


def _after_search(state: ResearchState) -> str:
    return "check_memory" if state.get("papers") else END


@lru_cache(maxsize=1)
def build_graph():
    graph = StateGraph(ResearchState)  # ty: ignore[invalid-argument-type]
    graph.add_node("search_papers", search_papers)
    graph.add_node("check_memory", check_memory)
    graph.add_node("read_full_texts", read_full_texts)
    graph.add_node("analyze", analyze)
    graph.add_node("store_results", store_results)
    graph.add_edge(START, "search_papers")
    graph.add_conditional_edges("search_papers", _after_search, ["check_memory", END])
    graph.add_edge("check_memory", "read_full_texts")
    graph.add_edge("read_full_texts", "analyze")
    graph.add_edge("analyze", "store_results")
    graph.add_edge("store_results", END)
    return graph.compile()


@dataclass(frozen=True)
class RunConfig:
    """Settings shared by every topic in a run."""

    lookback_days: int
    model: str
    embedding_model: str  # "" turns the relevance filter off
    max_abstract_share: float
    publishers: list[str]
    parallel_workers: int
    max_papers: int = PAPER_LIMIT
    balance_publishers: bool = False


def run_research(
    topic_key: str, query: str, config: RunConfig
) -> Iterator[tuple[str, ResearchState]]:
    """Run the workflow, yielding (node name, accumulated state) after each step."""
    state: ResearchState = {
        "topic_key": topic_key,
        "query": query,
        "lookback_days": config.lookback_days,
        "model": config.model,
        "embedding_model": config.embedding_model,
        "max_abstract_share": config.max_abstract_share,
        "publishers": config.publishers,
        "parallel_workers": config.parallel_workers,
        "max_papers": config.max_papers,
        "balance_publishers": config.balance_publishers,
        "usage": [],
    }
    for update in build_graph().stream(state, stream_mode="updates"):
        for node, changes in update.items():
            state.update(changes or {})
            yield node, state


def research_job(topic_key: str, query: str, config: RunConfig) -> Job:
    """A job for `runner.run_parallel` that researches one topic."""
    return lambda: run_research(topic_key, query, config)  # ty: ignore[invalid-explicit-return]
