# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Streamlit app (`streamlit_app.py`) that, per research topic, runs a LangChain/LangGraph "research agent" on button press: it finds the latest papers via OpenAlex, reads open-access full texts, and has an OpenRouter model write per-paper summaries, a topic summary/assessment and structured data for charts (theme/trend radar charts, method bar chart). User-facing docs are in `README.md`; keep `README.md` and `CHANGELOG.md` (Keep a Changelog format) updated with user-visible changes.

Python 3.14 (not 3.15: `zstandard`, a transitive LangSmith dependency, has no 3.15 Windows wheel). `uv_build` backend, src layout. No test suite or linter configured.

The package is spelled `reserarch_bot` (sic) everywhere; keep it consistent.

## Commands

- `uv sync` — create/update `.venv` from `uv.lock`
- `uv run streamlit run streamlit_app.py` — run the app
- `uvx ty check streamlit_app.py src` — type-check
- `uv add <pkg>` — add a dependency

Secrets go in `.env` (see `.env.example`): `OPENROUTER_API_KEY` (required for AI summaries), optional `OPENROUTER_MODEL`, and `OPENALEX_API_KEY`. Without an OpenAlex key, all requests share a tiny per-IP daily budget and quickly hit HTTP 429, so avoid burning live requests in tests; for UI checks use `streamlit.testing.v1.AppTest` with a fake result in `st.session_state["result_<topic_key>"]` or a monkeypatched `reserarch_bot.agent.run_research`.

## Architecture (`src/reserarch_bot/`)

- `topics.py` — the topic list (label, icon, OpenAlex boolean query, LLM focus). Queries must not contain commas (OpenAlex filter separator).
- `openalex.py` — paper search. Sources are IEEE, Springer (Nature lineage), Copernicus (publisher lineage IDs in `PUBLISHERS`) and arXiv (source ID); callers pass the selected subset (`ALL_PUBLISHERS` labels). Up to three queries run concurrently per topic: open-access publishers, arXiv, closed publishers. Open-access papers are preferred; closed "abstract-only" papers only fill remaining slots, capped at a share of the list (`max_abstract_only`, default `MAX_ABSTRACT_ONLY_SHARE` = 30%). Max 15 papers. HTTP 429 is retried with backoff.
- `fulltext.py` — downloads OA PDFs in parallel and extracts the first pages with `pypdf` (best effort; HTML/paywall responses are skipped).
- `agent.py` — LangGraph `StateGraph`: `search_papers → read_full_texts → analyze` (ends early if no papers). `analyze` uses `ChatOpenRouter.with_structured_output(TopicAnalysis)`. The model defines a theme/method vocabulary and tags each paper from it; `theme_counts`/`method_counts` count in code and drop off-list labels. Abstract-only papers get an empty summary (the UI shows their abstract instead). `run_research` streams `(node, state)`; `run_research_many` runs several topics in a thread pool and yields `RunEvent`s through a queue. `MODEL_OPTIONS` feeds the model dropdown (`DEFAULT_MODEL` is GPT-6 Luna).
- `charts.py` — builds ECharts option dicts for `st.echarts_chart` (radar series use `series.data`; bar charts use a dataframe in `dataset.source`).

In the app, worker threads never call `st.*`: `run_agents` consumes `RunEvent`s in the script thread and updates one `st.status` per topic. Results live in `st.session_state["result_<topic_key>"]`; nothing runs until a "Run research agent" button is pressed (per topic, or for all checked topics from the sidebar). Sidebar settings are bundled in `RunSettings`.

## Repo tooling

- `setup_project.py` is the one-time bootstrap script that created this repo; not part of the app.
- `.claude/settings.json` enables the project-scoped `openrouter` and `langchain-skills` plugins.
- `.claude/skills/developing-with-streamlit` and `.agents/skills/developing-with-streamlit` are symlinks into `.venv/Lib/site-packages/streamlit/...`; they break if `.venv` is missing. Restore with `uv sync` then `uv run streamlit skills --yes`. Use this skill for any Streamlit work.
