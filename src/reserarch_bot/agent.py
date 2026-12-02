r"""Research agent: a LangGraph workflow that searches, reads and analyzes papers.

    search_papers -> read_full_texts -> analyze -> END
                 \-> END (no papers found)

The analysis step calls an OpenRouter model through LangChain
(`langchain-openrouter`) with structured output, so the result can be both
rendered as text and plotted (themes, methods and trend momentum).
"""

import os
import queue
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, TypedDict

from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from reserarch_bot.fulltext import fetch_full_texts
from reserarch_bot.openalex import Paper, fetch_recent_papers
from reserarch_bot.topics import TOPICS, Topic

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
PAPER_LIMIT = 15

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
        return _count_labels(self.themes, (p.themes for p in self.papers))

    def method_counts(self) -> Counter[str]:
        return _count_labels(self.methods, (p.methods for p in self.papers))


def _count_labels(vocabulary: list[str], per_paper: Any) -> Counter[str]:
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


def _build_prompt(topic: Topic, papers: list[Paper], full_texts: dict[str, str]) -> str:
    blocks = []
    for p in papers:
        if not p.is_open_access:
            access, body = "abstract-only", f"Abstract: {p.abstract[:MAX_ABSTRACT_CHARS]}"
        elif p.id in full_texts:
            access, body = "open-access-full-text", f"Full text (excerpt): {full_texts[p.id]}"
        else:
            access, body = "open-access-abstract", f"Abstract: {p.abstract[:MAX_ABSTRACT_CHARS]}"
        blocks.append(
            f'<paper id="{p.id}" access="{access}">\nTitle: {p.title}\n'
            f"Published: {p.published}\nVenue: {p.venue or 'n/a'} ({p.publisher})\n"
            f"{body}\n</paper>"
        )
    return f"""Topic: {topic.label}
Focus areas: {topic.focus}

These are the {len(papers)} most recent papers on this topic from \
{", ".join(sorted({p.publisher for p in papers}))}. Papers with access="abstract-only" are not open \
access: give them an empty summary, but still tag their themes and methods and \
use them for the overall summary, trends and assessment. When full text is \
given, summarize from it rather than repeating the abstract.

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
    papers: list[Paper]
    full_texts: dict[str, str]
    analysis: TopicAnalysis | None
    skipped_analysis: str  # Reason the AI step did not run


def has_api_key() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


def default_model() -> str:
    return os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)


def search_papers(state: ResearchState) -> ResearchState:
    papers = fetch_recent_papers(
        state["query"],
        state["lookback_days"],
        limit=PAPER_LIMIT,
        max_abstract_share=state["max_abstract_share"],
        publishers=state["publishers"],
    )
    return {"papers": papers}


def read_full_texts(state: ResearchState) -> ResearchState:
    return {"full_texts": fetch_full_texts(state["papers"], state["parallel_workers"])}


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
    structured = model.with_structured_output(TopicAnalysis)
    topic = TOPICS_BY_KEY[state["topic_key"]]
    analysis = structured.invoke(
        [
            ("system", SYSTEM_PROMPT),
            ("human", _build_prompt(topic, state["papers"], state.get("full_texts", {}))),
        ]
    )
    assert isinstance(analysis, TopicAnalysis)
    return {"analysis": analysis}


def _after_search(state: ResearchState) -> str:
    return "read_full_texts" if state.get("papers") else END


@lru_cache(maxsize=1)
def build_graph():
    graph = StateGraph(ResearchState)  # ty: ignore[invalid-argument-type]
    graph.add_node("search_papers", search_papers)
    graph.add_node("read_full_texts", read_full_texts)
    graph.add_node("analyze", analyze)
    graph.add_edge(START, "search_papers")
    graph.add_conditional_edges("search_papers", _after_search, ["read_full_texts", END])
    graph.add_edge("read_full_texts", "analyze")
    graph.add_edge("analyze", END)
    return graph.compile()


def run_research(
    topic_key: str,
    query: str,
    lookback_days: int,
    model: str,
    max_abstract_share: float,
    publishers: list[str],
    parallel_workers: int = 6,
) -> Iterator[tuple[str, ResearchState]]:
    """Run the workflow, yielding (node name, accumulated state) after each step."""
    state: ResearchState = {
        "topic_key": topic_key,
        "query": query,
        "lookback_days": lookback_days,
        "model": model,
        "max_abstract_share": max_abstract_share,
        "publishers": publishers,
        "parallel_workers": parallel_workers,
    }
    for update in build_graph().stream(state, stream_mode="updates"):
        for node, changes in update.items():
            state.update(changes or {})
            yield node, state


@dataclass(frozen=True)
class RunEvent:
    """Progress from `run_research_many`: kind is "step", "done" or "error"."""

    topic_key: str
    kind: str
    node: str = ""
    state: ResearchState | None = None
    error: str = ""


def run_research_many(
    jobs: dict[str, str],
    lookback_days: int,
    model: str,
    max_abstract_share: float,
    publishers: list[str],
    parallel_workers: int,
) -> Iterator[RunEvent]:
    """Run the workflow for several topics concurrently.

    `jobs` maps topic key -> query. Up to `parallel_workers` topics run at once
    (each also downloads PDFs with that many workers). Events are yielded as
    they happen, from the calling thread, so the caller can update its UI.
    """
    events: queue.Queue[RunEvent] = queue.Queue()

    def work(topic_key: str, query: str) -> None:
        state: ResearchState = {}
        try:
            for node, state in run_research(
                topic_key, query, lookback_days, model, max_abstract_share, publishers,
                parallel_workers,
            ):
                events.put(RunEvent(topic_key, "step", node, dict(state)))  # ty: ignore[invalid-argument-type]
            events.put(RunEvent(topic_key, "done", state=dict(state)))  # ty: ignore[invalid-argument-type]
        except Exception as exc:
            events.put(RunEvent(topic_key, "error", error=f"{type(exc).__name__}: {exc}"))

    with ThreadPoolExecutor(max_workers=max(1, parallel_workers)) as pool:
        for topic_key, query in jobs.items():
            pool.submit(work, topic_key, query)
        remaining = len(jobs)
        while remaining:
            event = events.get()
            if event.kind != "step":
                remaining -= 1
            yield event
