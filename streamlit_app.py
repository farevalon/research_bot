"""Research bot: latest papers, current and emerging technology, analyzed by LangChain agents.

Run with:  uv run streamlit run streamlit_app.py
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from research_bot import charts
from research_bot.agent import (
    MAX_PAPER_LIMIT,
    MODEL_OPTIONS,
    PAPER_LIMIT,
    RUNTIME_KEYS,
    ResearchState,
    RunConfig,
    default_model,
    has_api_key,
    research_job,
)
from research_bot.groups import ResearchGroup
from research_bot.sessions import list_sessions, load_session, save_session, session_payload
from research_bot.vectorstore import CachedPaper
from research_bot.embeddings import DEFAULT_EMBEDDING_MODEL, EMBEDDING_OPTIONS
from research_bot.openalex import ALL_PUBLISHERS, MAX_ABSTRACT_ONLY_SHARE, Paper
from research_bot.runner import Job, run_parallel
from research_bot.tech import (
    LENSES,
    MAX_SOURCES,
    TECH_TOPICS,
    TechConfig,
    TechLens,
    TechState,
    TechTopic,
    item_rows,
    tech_job,
)
from research_bot.topics import TOPICS, Topic

load_dotenv()

st.set_page_config(page_title="Research bot", page_icon=":material/science:", layout="wide")

WINDOW_MONTHS = [1, 2, 3, 6, 9, 12, 18, 24]
DEFAULT_WORKERS = 4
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
    "web_research": "Searched the web for current sources",
    "analyze": "Wrote summaries, assessment and chart data",
}
NEXT_STEP_LABELS = {
    "search_papers": "reading full texts...",
    "read_full_texts": "analyzing with AI...",
    "web_research": "analyzing with AI...",
}

st.session_state.setdefault("usage_log", [])


# --- Helpers ----------------------------------------------------------------------


def escape_md(text: str) -> str:
    return text.replace("$", "\\$").replace("[", "\\[").replace("]", "\\]")


def usage_totals(entries: list[dict]) -> dict[str, float]:
    return {
        "input": sum(e.get("input_tokens", 0) for e in entries),
        "output": sum(e.get("output_tokens", 0) for e in entries),
        "cost": sum(e.get("cost", 0.0) for e in entries),
        "requests": len(entries),
    }


def format_cost(cost: float) -> str:
    return f"${cost:,.4f}" if cost < 1 else f"${cost:,.2f}"


def run_caption(state: Mapping[str, Any], extra: str = "") -> None:
    totals = usage_totals(state.get("usage", []))
    parts = [f"Last run {state.get('ran_at', 'n/a')}", str(state.get("model", "")), extra]
    parts += [f"{totals['input'] + totals['output']:,.0f} tokens", format_cost(totals["cost"])]
    st.caption(" · ".join(p for p in parts if p))


# Settings live in widget keys, so the sidebar's global run button can read the
# values chosen in the Home/Settings sub-tabs (defaults apply before first render).


def research_result_key(topic: Topic) -> str:
    return f"result_{topic.key}"


def tech_result_key(topic: TechTopic, lens: TechLens) -> str:
    return f"{lens.prefix}_result_{topic.key}"


def selected_research_topics() -> list[Topic]:
    return [t for t in TOPICS if st.session_state.get(f"include_{t.key}", True)]


def selected_tech_topics(lens: TechLens) -> list[TechTopic]:
    return [t for t in TECH_TOPICS if st.session_state.get(f"{lens.prefix}_include_{t.key}", True)]


def _set_checkboxes(keys: list[str], value: bool) -> None:
    for key in keys:
        st.session_state[key] = value


def checkbox_group(title: str, options: list[tuple[str, str]], group_key: str) -> None:
    """Checkboxes (label, key), all checked by default, with select/deselect-all buttons."""
    keys = [key for _, key in options]
    for key in keys:
        st.session_state.setdefault(key, True)
    checked = sum(bool(st.session_state[key]) for key in keys)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{title}** ({checked}/{len(keys)})")
        st.space("stretch")
        st.button(
            "Select all",
            key=f"{group_key}_select_all",
            type="tertiary",
            icon=":material/select_check_box:",
            disabled=checked == len(keys),
            on_click=_set_checkboxes,
            args=(keys, True),
        )
        st.button(
            "Deselect all",
            key=f"{group_key}_deselect_all",
            type="tertiary",
            icon=":material/check_box_outline_blank:",
            disabled=checked == 0,
            on_click=_set_checkboxes,
            args=(keys, False),
        )
    for label, key in options:
        st.checkbox(label, key=key)


def parallel_workers() -> int:
    return st.session_state.get("parallel_workers", DEFAULT_WORKERS)


def research_config(lookback_months: int, model: str, embedding_model: str) -> RunConfig:
    return RunConfig(
        lookback_days=round(lookback_months * 30.44),
        model=model,
        embedding_model=embedding_model,
        max_abstract_share=st.session_state.get("abstract_pct", round(MAX_ABSTRACT_ONLY_SHARE * 100)) / 100,
        publishers=[p for p in ALL_PUBLISHERS if st.session_state.get(f"source_{p.lower()}", True)],
        parallel_workers=parallel_workers(),
        max_papers=st.session_state.get("max_papers", PAPER_LIMIT),
        balance_publishers=st.session_state.get("balance_publishers", False),
    )


def tech_config(model: str, lens: TechLens) -> TechConfig:
    return TechConfig(
        model=model,
        max_sources=st.session_state.get(f"{lens.prefix}_max_sources", MAX_SOURCES),
        lens=lens.key,
    )


# --- Running agents ----------------------------------------------------------------


@dataclass(frozen=True)
class AgentJob:
    key: str  # Session-state key for the result
    label: str
    job: Job


def research_jobs(topics: list[Topic], config: RunConfig) -> list[AgentJob]:
    return [
        AgentJob(
            research_result_key(t),
            t.label,
            research_job(t.key, st.session_state.get(f"query_{t.key}", t.query), config),
        )
        for t in topics
        if config.publishers
    ]


def tech_jobs(topics: list[TechTopic], model: str, lens: TechLens) -> list[AgentJob]:
    config = tech_config(model, lens)
    return [
        AgentJob(tech_result_key(t, lens), f"{t.label} ({lens.key})", tech_job(t.key, config))
        for t in topics
    ]


def all_tech_jobs(model: str) -> list[AgentJob]:
    return [job for lens in LENSES.values() for job in tech_jobs(selected_tech_topics(lens), model, lens)]


def run_agents(jobs: list[AgentJob]) -> None:
    """Run agent jobs concurrently with one live status box per job.

    Worker threads only produce events; this (script) thread renders them.
    Results and token/cost usage are stored in session state.
    """
    by_key = {j.key: j for j in jobs}
    statuses = {
        j.key: st.status(f"Agent: {j.label} (starting...)", expanded=len(jobs) == 1) for j in jobs
    }
    for event in run_parallel({j.key: j.job for j in jobs}, parallel_workers()):
        job, status = by_key[event.job_key], statuses[event.job_key]
        if event.kind == "step":
            with status:
                st.write(f":material/check: {STEP_LABELS.get(event.node, event.node)}")
            state = event.state or {}
            next_step = NEXT_STEP_LABELS.get(event.node)
            if next_step and (state.get("papers") or state.get("sources")):
                status.update(label=f"Agent: {job.label} ({next_step})")
        elif event.kind == "done":
            state = {k: v for k, v in (event.state or {}).items() if k not in RUNTIME_KEYS}
            state["ran_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            st.session_state[job.key] = state
            st.session_state.usage_log.extend(
                {**entry, "job": job.label} for entry in state.get("usage", [])
            )
            status.update(label=f"Agent finished: {job.label}", state="complete", expanded=False)
        else:
            with status:
                st.error(event.error, title="The agent stopped")
            status.update(label=f"Agent failed: {job.label}", state="error", expanded=True)


def count_bar_chart(title: str, option_and_height: tuple[dict, int], alt: str) -> None:
    st.markdown(f"**{title}**")
    option, height = option_and_height
    st.echarts_chart(option, height=max(height, 200), alt=alt)


def top_label(counts: Any) -> str:
    common = counts.most_common(1)
    return common[0][0] if common else "n/a"


# --- Latest research: topic sub-tabs (results only) -----------------------------


def render_paper(
    paper: Paper,
    summary: str | None,
    has_full_text: bool,
    cached: CachedPaper | None,
    groups: list[ResearchGroup],
) -> None:
    with st.container(border=True):
        st.markdown(f"**[{escape_md(paper.title)}]({paper.url})**")
        details = [paper.authors, paper.venue, paper.published, f"cited by {paper.cited_by}"]
        if paper.relevance is not None:
            details.append(f"relevance {paper.relevance:.2f}")
        st.caption(" · ".join(escape_md(d) for d in details if d))

        with st.container(horizontal=True, gap="small"):
            st.badge(paper.publisher, color=PUBLISHER_COLORS.get(paper.publisher, "gray"))
            if paper.is_open_access:
                st.badge("Open access", icon=":material/lock_open:", color="green")
                if has_full_text:
                    st.badge("Summary from full text", icon=":material/article:", color="violet")
            else:
                st.badge("Abstract only", icon=":material/lock:", color="gray")
            if cached and cached.is_duplicate:
                st.badge(
                    f"Near-duplicate of a stored paper ({cached.similarity:.2f})",
                    icon=":material/content_copy:",
                    color="orange",
                )
            elif cached:
                st.badge("Summary from memory", icon=":material/database:", color="blue")
            for group in groups:
                st.badge(group.id, icon=":material/groups:", color="violet")

        if groups:
            st.markdown(
                "**Research group.** "
                + "; ".join(
                    f"{g.id}: {escape_md(g.lead)}" + (f" ({escape_md(g.institution)})" if g.institution else "")
                    for g in groups
                )
            )
        if cached and cached.is_duplicate:
            st.caption(f"Same work as stored paper “{escape_md(cached.title)}”; its summary is reused.")
        if paper.is_open_access and summary:
            st.markdown(f"**AI summary.** {escape_md(summary)}")
            with st.expander("Abstract"):
                st.markdown(escape_md(paper.abstract))
        else:
            st.markdown(f"**Abstract.** {escape_md(paper.abstract)}")

        if paper.pdf_url:
            st.link_button("Open PDF", paper.pdf_url, icon=":material/picture_as_pdf:")


def render_research_charts(topic: Topic, state: ResearchState) -> None:
    analysis = state.get("analysis")
    papers = state["papers"]
    st.subheader("Themes, methods, use cases and trends")
    grid = st.grid(2, border=True)
    if analysis:
        with grid.cell():
            st.markdown("**Most common research themes**")
            st.echarts_chart(
                charts.themes_radar(analysis),
                height=360,
                alt=f"Papers per research theme in {topic.label}, most common: "
                f"{top_label(analysis.theme_counts())}",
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
            count_bar_chart(
                "Use cases (application domains)",
                charts.application_domains_bar(analysis.domain_counts()),
                f"Papers per application domain in {topic.label}, most common: "
                f"{top_label(analysis.domain_counts())}",
            )
        with grid.cell():
            count_bar_chart(
                "Most common methods",
                charts.methods_bar(analysis),
                f"Papers per method in {topic.label}, most used: {top_label(analysis.method_counts())}",
            )
        if topic.track_technologies and analysis.technologies:
            with grid.cell():
                count_bar_chart(
                    "Sensors and technology",
                    charts.technologies_bar(analysis.technology_counts()),
                    f"Papers per sensor or technology in {topic.label}, most used: "
                    f"{top_label(analysis.technology_counts())}",
                )
    with grid.cell():
        st.markdown("**Publications per month by publisher**")
        st.echarts_chart(
            charts.publications_by_month(papers),
            height=360,
            alt=f"Monthly count of the selected {topic.label} papers, stacked by publisher",
        )
    groups = state.get("groups") or []
    with grid.cell():
        if groups:
            count_bar_chart(
                "Recurring research groups",
                charts.research_groups_bar(groups),
                f"Papers per recurring research group in {topic.label}, most active: {groups[0].label}",
            )
        else:
            st.markdown("**Recurring research groups**")
            st.caption(
                "No recurring authors yet. Groups appear as the vector database collects "
                "papers across runs and topics."
            )
    if analysis and analysis.trends:
        with st.expander("Why these trend scores?", icon=":material/info:"):
            for t in sorted(analysis.trends, key=lambda t: -t.momentum):
                st.markdown(f"- **{escape_md(t.trend)}** ({t.momentum}/10): {escape_md(t.rationale)}")
    if groups:
        with st.expander(f"Research groups ({len(groups)})", icon=":material/groups:"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": g.id,
                            "Lead author": g.lead,
                            "Institution": g.institution,
                            "Recurring members": ", ".join(g.members),
                            "Papers here": len(g.paper_ids),
                            "Papers in memory": g.total_papers,
                        }
                        for g in groups
                    ]
                ),
                hide_index=True,
                alt=f"Recurring research groups in {topic.label} with lead author and paper counts",
            )


def render_research_result(topic: Topic, state: ResearchState) -> None:
    papers = state.get("papers") or []
    run_caption(state, f"embeddings: {state.get('embedding_model') or 'off'}")
    if not papers:
        st.info("The agent found no matching papers. Try a longer window or a broader query.")
        return

    full_texts = state.get("full_texts", {})
    analysis = state.get("analysis")
    open_count = sum(p.is_open_access for p in papers)

    cache = state.get("cache", {})
    with st.container(horizontal=True):
        st.metric("Papers", len(papers), border=True)
        st.metric("Open access", open_count, border=True)
        st.metric("Read in full text", len(full_texts), border=True)
        st.metric("Abstract only", len(papers) - open_count, border=True)
        st.metric(
            "From memory",
            len(cache),
            border=True,
            help="Papers (or near-duplicates) already summarized in earlier runs; their "
            f"stored summaries were reused. Vector database: {state.get('memory_size', 0)} papers.",
        )

    st.subheader("Topic overview")
    if analysis:
        with st.container(border=True):
            st.markdown("#### :material/summarize: General summary")
            st.markdown(analysis.overall_summary)
            st.markdown("#### :material/fact_check: Assessment")
            st.markdown(analysis.assessment)
            st.caption(f"Generated by {state.get('model')} via OpenRouter and LangChain")
    else:
        st.warning(state.get("skipped_analysis", "No analysis available."), title="AI analysis unavailable")

    render_research_charts(topic, state)

    st.subheader("Latest papers")
    summaries = {p.id: p.summary for p in analysis.papers} if analysis else {}
    groups_by_id = {g.id: g for g in state.get("groups") or []}
    paper_groups = state.get("paper_groups", {})
    for paper in papers:
        if paper.id in cache and not summaries.get(paper.id):
            summaries[paper.id] = cache[paper.id].summary
        render_paper(
            paper,
            summaries.get(paper.id),
            has_full_text=paper.id in full_texts,
            cached=cache.get(paper.id),
            groups=[groups_by_id[g] for g in paper_groups.get(paper.id, []) if g in groups_by_id],
        )


# --- Latest research: Home sub-tab (all parameters) -------------------------------


def render_research_overview() -> None:
    rows = []
    for topic in TOPICS:
        if not (state := st.session_state.get(research_result_key(topic))):
            continue
        papers = state.get("papers") or []
        totals = usage_totals(state.get("usage", []))
        rows.append(
            {
                "Topic": topic.label,
                "Last run": state.get("ran_at", ""),
                "Papers": len(papers),
                "Open access": sum(p.is_open_access for p in papers),
                "Full text": len(state.get("full_texts", {})),
                "AI analysis": "yes" if state.get("analysis") else "no",
                "Tokens": int(totals["input"] + totals["output"]),
                "Cost (USD)": totals["cost"],
            }
        )
    if rows:
        st.subheader("Overview of the last runs")
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            column_config={"Cost (USD)": st.column_config.NumberColumn(format="$%.4f")},
            alt="Paper counts, tokens and cost of the latest run for each research topic",
        )


def render_research_home(make_config: Callable[[], RunConfig]) -> None:
    st.markdown(
        "Choose sources, topics and limits, then run the research agent. Each topic's results "
        "appear in its own tab. Publication window and models are in the sidebar."
    )
    with st.container(horizontal=True):
        st.slider(
            "Papers per topic",
            min_value=3,
            max_value=MAX_PAPER_LIMIT,
            value=PAPER_LIMIT,
            key="max_papers",
            help="How many of the newest relevant papers the agent selects for each topic.",
        )
        st.slider(
            "Max share of abstract-only papers",
            min_value=0,
            max_value=100,
            value=round(MAX_ABSTRACT_ONLY_SHARE * 100),
            step=5,
            format="%d%%",
            key="abstract_pct",
            help="Share of each list reserved for papers that aren't open access (abstract only, e.g. "
            "most of IEEE Xplore) when the search finds any. Open-access papers fill the rest; "
            "0% keeps the list fully open access.",
        )
        st.slider(
            "Parallel workers",
            min_value=1,
            max_value=8,
            value=DEFAULT_WORKERS,
            key="parallel_workers",
            help="How many agents run at once (all tabs), and how many PDFs each research "
            "topic downloads at once. Lower it if OpenAlex reports rate limits.",
        )

    st.toggle(
        "Balance sources (editorials)",
        key="balance_publishers",
        help="Pick papers round-robin across the selected sources (newest first within each), "
        "so no single publisher dominates the list.",
    )

    sources_col, topics_col = st.columns(2, border=True)
    with sources_col:
        checkbox_group("Sources", [(name, f"source_{name.lower()}") for name in ALL_PUBLISHERS], "sources")
    with topics_col:
        checkbox_group(
            "Topics", [(f"{t.icon} {t.label}", f"include_{t.key}") for t in TOPICS], "topics"
        )

    with st.expander("Search queries", icon=":material/search:"):
        st.caption("OpenAlex boolean syntax (AND, OR, quotes) on titles and abstracts; no commas.")
        for topic in TOPICS:
            st.text_input(topic.label, value=topic.query, key=f"query_{topic.key}")

    config = make_config()
    selected = selected_research_topics()
    if not config.publishers:
        st.warning("Select at least one source.", title="No sources")
    if not selected:
        st.warning("Select at least one topic.", title="No topics")
    if st.button(
        f"Run research agent for {len(selected)} selected topic{'s' if len(selected) != 1 else ''}",
        type="primary",
        icon=":material/smart_toy:",
        disabled=not selected or not config.publishers,
        key="run_research",
    ):
        run_agents(research_jobs(selected, config))
    render_research_overview()


# --- Current technology ------------------------------------------------------------


def render_tech_result(topic: TechTopic, state: TechState, lens: TechLens) -> None:
    sources = state.get("sources") or []
    run_caption(state, f"{len(sources)} web sources")
    if not sources:
        st.info(state.get("skipped_analysis") or "The web search returned no sources.")
        return
    landscape = state.get("landscape")
    rows = item_rows(landscape) if landscape else []

    emerging = lens.key == "emerging"
    with st.container(horizontal=True):
        st.metric("Sources", len(sources), border=True)
        st.metric("Technologies", len(rows), border=True)
        if emerging:
            st.metric("Adopt now", sum(r.get("Adoption") == "Adopt now" for r in rows), border=True)
            st.metric("High potential (8+)", sum(r.get("Potential", 0) >= 8 for r in rows), border=True)
        else:
            st.metric("Hardware", sum(r["Category"] == "Hardware" for r in rows), border=True)
            st.metric("High momentum (8+)", sum(r["Momentum"] >= 8 for r in rows), border=True)

    if landscape:
        st.subheader("Overview")
        with st.container(border=True):
            st.markdown("#### :material/summarize: General summary")
            st.markdown(landscape.overall_summary)
            st.markdown(
                "#### :material/flag: Early-adoption playbook"
                if emerging
                else "#### :material/verified: Best practices"
            )
            st.markdown(landscape.best_practices)
            st.markdown("#### :material/fact_check: Assessment")
            st.markdown(landscape.assessment)

        st.subheader("Early-adopter radar" if emerging else "Technology landscape")
        grid = st.grid(2, border=True)
        with grid.cell():
            if emerging:
                st.markdown("**Opportunity map: maturity vs potential**")
                st.caption("Top left (high potential, still immature) is the early-adopter sweet spot.")
                st.echarts_chart(
                    charts.tech_scatter(rows, "Maturity", "Potential"),
                    height=380,
                    alt=f"Emerging {topic.label} technologies by maturity and potential impact",
                )
            else:
                st.markdown("**Maturity vs momentum**")
                st.echarts_chart(
                    charts.tech_maturity_momentum(rows),
                    height=380,
                    alt=f"{topic.label} technologies by maturity and adoption momentum",
                )
        with grid.cell():
            st.markdown("**Fastest-growing technologies**")
            fastest = max(rows, key=lambda r: r["Momentum"])["Name"] if rows else "n/a"
            st.echarts_chart(
                charts.tech_momentum_radar(rows),
                height=380,
                alt=f"Momentum of the top {topic.label} technologies, highest: {fastest}",
            )
        with grid.cell():
            count_bar_chart(
                "Use cases (application domains)",
                charts.application_domains_bar(landscape.domain_counts()),
                f"{topic.label} technologies per application domain, most common: "
                f"{top_label(landscape.domain_counts())}",
            )
        with grid.cell():
            count_bar_chart(
                "Technologies by category",
                charts.tech_categories_bar(rows),
                f"Number of {topic.label} technologies per category",
            )
        if emerging and rows:
            with grid.cell():
                count_bar_chart(
                    "Stage",
                    charts.tech_column_bar(rows, "Stage"),
                    f"Number of emerging {topic.label} technologies per development stage",
                )
            with grid.cell():
                count_bar_chart(
                    "When to adopt",
                    charts.tech_column_bar(rows, "Adoption"),
                    f"Number of emerging {topic.label} technologies per adoption window",
                )
        score = st.column_config.ProgressColumn(min_value=0, max_value=10, format="%d")
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            column_config={"Maturity": score, "Momentum": score, "Potential": score},
            alt=f"{lens.label}: {topic.label} software, frameworks, tools and hardware with scores",
        )
    else:
        st.warning(state.get("skipped_analysis", "No analysis available."), title="AI analysis unavailable")

    st.subheader("Sources")
    notes = {n.id: n.summary for n in landscape.sources} if landscape else {}
    for s in sources:
        with st.container(border=True):
            st.markdown(f"**{s['id']} · [{escape_md(s['title'])}]({s['url']})**")
            st.caption(s["domain"])
            if note := notes.get(s["id"]):
                st.markdown(escape_md(note))
    count_bar_chart(
        "Sources by website",
        charts.sources_by_domain_bar(sources),
        f"Number of cited {topic.label} sources per website",
    )


TECH_INTROS = {
    "current": "The technology agent searches the web for the current software, frameworks, "
    "tools and hardware and the best practices in each subtopic, citing up to 15 sources.",
    "emerging": "The scouting agent searches the web for emerging, experimental and startup "
    "technology in each subtopic (new products, early open-source projects, betas and research "
    "prototypes from the last 12-18 months). It rates their stage, potential and when to adopt "
    "them, for an early-adopter advantage, citing up to 15 sources.",
}


def render_tech_settings(model: str, lens: TechLens) -> None:
    st.markdown(TECH_INTROS[lens.key])
    with st.container(border=True):
        checkbox_group(
            "Subtopics",
            [(f"{t.icon} {t.label}", f"{lens.prefix}_include_{t.key}") for t in TECH_TOPICS],
            f"{lens.prefix}_subtopics",
        )
    st.slider(
        "Max web sources per subtopic",
        min_value=1,
        max_value=MAX_SOURCES,
        value=MAX_SOURCES,
        key=f"{lens.prefix}_max_sources",
        help="OpenRouter's web search is billed per result.",
    )
    selected = selected_tech_topics(lens)
    if not selected:
        st.warning("Select at least one subtopic.", title="No subtopics")
    agent_name = "scouting agent" if lens.key == "emerging" else "technology agent"
    if st.button(
        f"Run {agent_name} for {len(selected)} selected subtopic{'s' if len(selected) != 1 else ''}",
        type="primary",
        icon=":material/rocket_launch:" if lens.key == "emerging" else ":material/travel_explore:",
        disabled=not selected,
        key=f"run_{lens.prefix}",
    ):
        run_agents(tech_jobs(selected, model, lens))

    rows = []
    for topic in TECH_TOPICS:
        if state := st.session_state.get(tech_result_key(topic, lens)):
            totals = usage_totals(state.get("usage", []))
            landscape = state.get("landscape")
            rows.append(
                {
                    "Subtopic": topic.label,
                    "Last run": state.get("ran_at", ""),
                    "Sources": len(state.get("sources") or []),
                    "Technologies": len(landscape.items) if landscape else 0,
                    "Tokens": int(totals["input"] + totals["output"]),
                    "Cost (USD)": totals["cost"],
                }
            )
    if rows:
        st.subheader("Overview of the last runs")
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            column_config={"Cost (USD)": st.column_config.NumberColumn(format="$%.4f")},
            alt=f"{lens.label}: sources, technologies, tokens and cost of the latest run per subtopic",
        )


# --- Page ----------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    lookback_months = st.select_slider(
        "Publication window",
        options=WINDOW_MONTHS,
        value=1,
        format_func=lambda m: f"{m} month{'s' if m != 1 else ''}",
    )
    model_ids = list(dict.fromkeys([default_model(), *MODEL_OPTIONS]))
    model = st.selectbox(
        "Model",
        model_ids,
        format_func=lambda m: MODEL_OPTIONS.get(m, m),
        accept_new_options=True,
        help="Pick a model or type any OpenRouter model id.",
    ) or default_model()
    embedding_model = st.selectbox(
        "Embedding model",
        list(EMBEDDING_OPTIONS),
        index=list(EMBEDDING_OPTIONS).index(DEFAULT_EMBEDDING_MODEL),
        format_func=lambda m: EMBEDDING_OPTIONS.get(m, m),
        help="Ranks paper search results by similarity to the topic (keeping the most "
        "relevant half) and powers the vector database that reuses summaries of papers "
        "seen before. Off disables both.",
    ) or ""
    n_jobs = len(selected_research_topics()) + sum(len(selected_tech_topics(lens)) for lens in LENSES.values())
    run_everything = st.button(
        f"Run all agents ({n_jobs})",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
        disabled=not n_jobs,
        help="Runs the research agent for the selected topics and the current and emerging "
        "technology agents for their selected subtopics, in parallel, with the parameters set "
        "in each tab.",
    )
    with st.container(horizontal=True):
        if st.button("Save session", icon=":material/save:", width="stretch"):
            payload = session_payload(st.session_state)
            if any(k != "usage_log" for k in payload):
                path = save_session(payload)
                st.toast(f"Session saved as {path.name}", icon=":material/save:")
            else:
                st.toast("Nothing to save yet: run an agent first.", icon=":material/info:")
        with st.popover("Load", icon=":material/folder_open:", width="stretch"):
            saved = list_sessions()
            if not saved:
                st.caption("No saved sessions yet.")
            else:
                chosen = st.selectbox("Saved session", saved, format_func=lambda p: p.stem)
                if st.button("Load session", type="primary", icon=":material/restore:") and chosen:
                    for key, value in load_session(chosen).items():
                        st.session_state[key] = value
                    st.rerun()
    if not has_api_key():
        st.warning("Set OPENROUTER_API_KEY in .env to enable the AI agents.", title="No API key")
    st.divider()
    usage_slot = st.container()  # Filled at the end, after any agent run

st.title(":material/science: Research bot")

make_research_config = lambda: research_config(lookback_months, model, embedding_model)  # noqa: E731
if run_everything:
    run_agents(
        research_jobs(selected_research_topics(), make_research_config())
        + all_tech_jobs(model)
    )

research_tab, *tech_tabs = st.tabs(
    [":material/library_books: Latest research", *(f"{lens.icon} {lens.label}" for lens in LENSES.values())]
)
with research_tab:
    topics = selected_research_topics()
    sub_tabs = st.tabs([":material/home: Home", *(f"{t.icon} {t.label}" for t in topics)])
    with sub_tabs[0]:
        render_research_home(make_research_config)
    for topic, tab in zip(topics, sub_tabs[1:]):
        with tab:
            if state := st.session_state.get(research_result_key(topic)):
                render_research_result(topic, state)
            else:
                st.info("No results yet. Run the research agent from the **Home** tab.", icon=":material/home:")

for lens, lens_tab in zip(LENSES.values(), tech_tabs):
    with lens_tab:
        tech_topics = selected_tech_topics(lens)
        sub_tabs = st.tabs([":material/tune: Settings", *(f"{t.icon} {t.label}" for t in tech_topics)])
        with sub_tabs[0]:
            render_tech_settings(model, lens)
        for topic, tab in zip(tech_topics, sub_tabs[1:]):
            with tab:
                if state := st.session_state.get(tech_result_key(topic, lens)):
                    render_tech_result(topic, state, lens)
                else:
                    st.info("No results yet. Run the agent from the **Settings** tab.", icon=":material/tune:")

with usage_slot:
    totals = usage_totals(st.session_state.usage_log)
    st.markdown("**Usage this session**")
    with st.container(horizontal=True):
        st.metric(
            "Tokens",
            f"{totals['input'] + totals['output']:,.0f}",
            help=f"Input {totals['input']:,.0f} · output {totals['output']:,.0f}",
        )
        st.metric("Cost", format_cost(totals["cost"]), help="As reported by OpenRouter")
    st.caption(f"{totals['requests']:.0f} model requests (chat, web search and embeddings)")
