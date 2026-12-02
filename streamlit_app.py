"""Research bot: latest papers per topic, analyzed by a LangChain research agent.

Run with:  uv run streamlit run streamlit_app.py
"""

from dataclasses import dataclass
from typing import Literal

import streamlit as st
from dotenv import load_dotenv

from reserarch_bot import charts
from reserarch_bot.agent import (
    MODEL_OPTIONS,
    ResearchState,
    default_model,
    has_api_key,
    run_research_many,
)
from reserarch_bot.openalex import ALL_PUBLISHERS, MAX_ABSTRACT_ONLY_SHARE, Paper
from reserarch_bot.topics import TOPICS, Topic

load_dotenv()

st.set_page_config(page_title="Research bot", page_icon=":material/science:", layout="wide")

LOOKBACK_OPTIONS = {"3 months": 92, "6 months": 183, "12 months": 365}
BadgeColor = Literal["red", "orange", "green", "blue", "violet", "gray"]
PUBLISHER_COLORS: dict[str, BadgeColor] = {
    "IEEE": "blue",
    "Springer": "orange",
    "Copernicus": "green",
    "arXiv": "red",
}
STEP_LABELS = {
    "search_papers": "Searched the selected sources",
    "read_full_texts": "Downloaded open-access full texts",
    "analyze": "Wrote summaries, assessment and chart data",
}
NEXT_STEP_LABELS = {
    "search_papers": "reading full texts...",
    "read_full_texts": "analyzing with AI...",
}


def result_key(topic: Topic) -> str:
    return f"result_{topic.key}"


def escape_md(text: str) -> str:
    return text.replace("$", "\\$").replace("[", "\\[").replace("]", "\\]")


# --- Agent run -------------------------------------------------------------------


@dataclass(frozen=True)
class RunSettings:
    lookback_days: int
    model: str
    abstract_share: float
    publishers: list[str]
    parallel_workers: int


def run_agents(topics: list[Topic], settings: RunSettings) -> None:
    """Run the research workflow for `topics` concurrently with live progress.

    Worker threads only produce events; this (script) thread renders them, so
    each topic gets its own status box. Results go to session state.
    """
    by_key = {t.key: t for t in topics}
    statuses = {
        t.key: st.status(f"Research agent: {t.label} (searching...)", expanded=len(topics) == 1)
        for t in topics
    }
    jobs = {t.key: st.session_state.get(f"query_{t.key}", t.query) for t in topics}
    for event in run_research_many(
        jobs,
        settings.lookback_days,
        settings.model,
        settings.abstract_share,
        settings.publishers,
        settings.parallel_workers,
    ):
        topic, status = by_key[event.topic_key], statuses[event.topic_key]
        if event.kind == "step":
            with status:
                st.write(f":material/check: {STEP_LABELS.get(event.node, event.node)}")
            next_step = NEXT_STEP_LABELS.get(event.node)
            if next_step and (event.state or {}).get("papers"):
                status.update(label=f"Research agent: {topic.label} ({next_step})")
        elif event.kind == "done":
            st.session_state[result_key(topic)] = event.state
            status.update(
                label=f"Research agent finished: {topic.label}", state="complete", expanded=False
            )
        else:
            with status:
                st.error(event.error, title="The research agent stopped")
            status.update(label=f"Research agent failed: {topic.label}", state="error", expanded=True)


# --- Rendering -------------------------------------------------------------------


def render_paper(paper: Paper, summary: str | None, has_full_text: bool) -> None:
    with st.container(border=True):
        st.markdown(f"**[{escape_md(paper.title)}]({paper.url})**")
        details = [paper.authors, paper.venue, paper.published, f"cited by {paper.cited_by}"]
        st.caption(" · ".join(escape_md(d) for d in details if d))

        with st.container(horizontal=True, gap="small"):
            st.badge(paper.publisher, color=PUBLISHER_COLORS.get(paper.publisher, "gray"))
            if paper.is_open_access:
                st.badge("Open access", icon=":material/lock_open:", color="green")
                if has_full_text:
                    st.badge("Summary from full text", icon=":material/article:", color="violet")
            else:
                st.badge("Abstract only", icon=":material/lock:", color="gray")

        if paper.is_open_access and summary:
            st.markdown(f"**AI summary.** {escape_md(summary)}")
            with st.expander("Abstract"):
                st.markdown(escape_md(paper.abstract))
        else:
            st.markdown(f"**Abstract.** {escape_md(paper.abstract)}")

        if paper.pdf_url:
            st.link_button("Open PDF", paper.pdf_url, icon=":material/picture_as_pdf:")


def render_charts(topic: Topic, state: ResearchState) -> None:
    analysis = state.get("analysis")
    papers = state["papers"]
    st.subheader("Themes, methods and trends")
    grid = st.grid(2, border=True)
    if analysis:
        theme_counts = analysis.theme_counts()
        top_theme = theme_counts.most_common(1)[0][0] if theme_counts else "n/a"
        with grid.cell():
            st.markdown("**Most common research themes**")
            st.echarts_chart(
                charts.themes_radar(analysis),
                height=360,
                alt=f"Papers per research theme in {topic.label}, most common: {top_theme}",
            )
        with grid.cell():
            st.markdown("**Trend momentum**")
            top_trend = max(analysis.trends, key=lambda t: t.momentum).trend if analysis.trends else "n/a"
            st.echarts_chart(
                charts.trends_radar(analysis),
                height=360,
                alt=f"AI-rated momentum of emerging trends in {topic.label}, strongest: {top_trend}",
            )
        with grid.cell():
            st.markdown("**Most common methods**")
            option, height = charts.methods_bar(analysis)
            top_method = analysis.method_counts().most_common(1)
            st.echarts_chart(
                option,
                height=height,
                alt=f"Papers per method in {topic.label}, most used: "
                f"{top_method[0][0] if top_method else 'n/a'}",
            )
    with grid.cell():
        st.markdown("**Publications per month by publisher**")
        st.echarts_chart(
            charts.publications_by_month(papers),
            height=360,
            alt=f"Monthly count of the selected {topic.label} papers, stacked by publisher",
        )
    if analysis and analysis.trends:
        with st.expander("Why these trend scores?", icon=":material/info:"):
            for t in sorted(analysis.trends, key=lambda t: -t.momentum):
                st.markdown(f"- **{escape_md(t.trend)}** ({t.momentum}/10): {escape_md(t.rationale)}")


def render_result(topic: Topic, state: ResearchState) -> None:
    papers = state.get("papers") or []
    if not papers:
        st.info("The agent found no matching papers. Try a longer window or a broader query.")
        return

    full_texts = state.get("full_texts", {})
    analysis = state.get("analysis")
    open_count = sum(p.is_open_access for p in papers)

    with st.container(horizontal=True):
        st.metric("Papers", len(papers), border=True)
        st.metric("Open access", open_count, border=True)
        st.metric("Read in full text", len(full_texts), border=True)
        st.metric("Abstract only", len(papers) - open_count, border=True)

    st.subheader("Topic overview")
    if analysis:
        with st.container(border=True):
            st.markdown("#### :material/summarize: General summary")
            st.markdown(analysis.overall_summary)
            st.markdown("#### :material/fact_check: Assessment")
            st.markdown(analysis.assessment)
            st.caption(f"Generated by {state.get('model')} via OpenRouter and LangChain")
    else:
        st.warning(
            state.get("skipped_analysis", "No analysis available."),
            title="AI summary and assessment unavailable",
        )

    render_charts(topic, state)

    st.subheader("Latest papers")
    summaries = {p.id: p.summary for p in analysis.papers} if analysis else {}
    for paper in papers:
        render_paper(paper, summaries.get(paper.id), has_full_text=paper.id in full_texts)


def render_topic(topic: Topic, settings: RunSettings) -> None:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.text_input(
            "Search query (OpenAlex boolean syntax on titles and abstracts; no commas)",
            value=topic.query,
            key=f"query_{topic.key}",
        )
        run = st.button(
            "Run research agent",
            key=f"run_{topic.key}",
            type="primary",
            icon=":material/smart_toy:",
            disabled=not settings.publishers,
        )
    if run:
        run_agents([topic], settings)

    if state := st.session_state.get(result_key(topic)):
        render_result(topic, state)
    else:
        st.info(
            "Press **Run research agent** to search for the latest papers, read the "
            "open-access full texts and generate summaries, an assessment and charts.",
            icon=":material/smart_toy:",
        )


# --- Page ------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    lookback_label = st.segmented_control(
        "Publication window", list(LOOKBACK_OPTIONS), default="6 months", required=True
    )
    model_ids = list(dict.fromkeys([default_model(), *MODEL_OPTIONS]))
    model = st.selectbox(
        "Model",
        model_ids,
        format_func=lambda m: MODEL_OPTIONS.get(m, m),
        accept_new_options=True,
        help="Pick a model or type any OpenRouter model id.",
    )
    model = model or default_model()
    abstract_pct = st.slider(
        "Max share of abstract-only papers",
        min_value=0,
        max_value=100,
        value=round(MAX_ABSTRACT_ONLY_SHARE * 100),
        step=5,
        format="%d%%",
        help="Papers that aren't open access only fill free slots, up to this share of "
        "each topic's list. Applies to the next agent run.",
    )
    parallel_workers = st.slider(
        "Parallel workers",
        min_value=1,
        max_value=8,
        value=4,
        help="How many topics the agent researches at once, and how many PDFs each "
        "topic downloads at once. Lower it if OpenAlex reports rate limits.",
    )
    st.markdown("**Sources**")
    selected_publishers = [
        name
        for name in ALL_PUBLISHERS
        if st.checkbox(name, value=True, key=f"source_{name.lower()}")
    ]
    st.markdown("**Topics**")
    selected_topics = [
        topic
        for topic in TOPICS
        if st.checkbox(f"{topic.icon} {topic.label}", value=True, key=f"include_{topic.key}")
    ]
    run_all = st.button(
        "Run agent for selected topics",
        icon=":material/play_arrow:",
        width="stretch",
        disabled=not selected_topics or not selected_publishers,
    )
    if not selected_publishers:
        st.warning("Select at least one source to run the agent.", title="No sources")
    if not has_api_key():
        st.warning("Set OPENROUTER_API_KEY in .env to enable AI summaries.", title="No API key")
    st.caption(
        "Papers come from OpenAlex. Open-access papers come first; abstract-only papers "
        f"are capped at {abstract_pct}% of each list."
    )

settings = RunSettings(
    lookback_days=LOOKBACK_OPTIONS[lookback_label or "6 months"],
    model=model,
    abstract_share=abstract_pct / 100,
    publishers=selected_publishers,
    parallel_workers=parallel_workers,
)

st.title(":material/science: Research bot")

if run_all:
    run_agents(selected_topics, settings)

(research_tab,) = st.tabs([":material/library_books: Latest research"])
with research_tab:
    if not selected_topics:
        st.info("Select at least one topic in the sidebar.", icon=":material/checklist:")
    else:
        topic_tabs = st.tabs([f"{t.icon} {t.label}" for t in selected_topics])
        for topic, tab in zip(selected_topics, topic_tabs):
            with tab:
                render_topic(topic, settings)
