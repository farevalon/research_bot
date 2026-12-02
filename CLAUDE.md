# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

`streamlit_app.py` is a Streamlit app with three tabs, each driven by LangGraph agents that call OpenRouter models:

- **Latest research**: per topic, the agent finds recent papers through OpenAlex and reads open-access full texts. It then writes per-paper summaries, a topic summary and assessment, and structured data for charts.
- **Current technology**: per subtopic, the agent runs web research through OpenRouter's web plugin and builds a landscape of tools and hardware with best practices.
- **Emerging technology**: the same subtopics and agent through the `emerging` lens. It scouts experimental and startup technology for early adoption.

User-facing docs are in `README.md`. Keep `README.md` and `CHANGELOG.md` (Keep a Changelog format) updated with user-visible changes. Each CHANGELOG release entry also records the Claude Code tokens used for its PR. To get the number, sum `message.usage` (input, output, cache creation, cache read) over unique message ids in the session transcript `.jsonl`. When one session produces several PRs, split the session by time (for example, from when the previous PR was opened) and count each stretch in exactly one PR. Note in the entry when work can't be separated. Also record the cost at API list prices for the session's model (Claude Opus 5.5: $4 input, $20 output, $5 5-minute and $8 1-hour cache writes, $0.20 cache reads per million tokens). `message.usage.cache_creation` splits writes into `ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens`.

Environment and layout:

- **Python 3.14**, not 3.15: `zstandard`, a transitive LangSmith dependency, has no 3.15 Windows wheel.
- **Packaging:** `uv_build` backend, src layout. The package is `research_bot` (project `research-bot`), but the repository folder is still named `reserarch_bot`.
- **No test suite or linter** is configured.

## Commands

- `uv sync` — create/update `.venv` from `uv.lock`
- `uv run streamlit run streamlit_app.py` — run the app
- `uvx ty check streamlit_app.py src` — type-check
- `uv add <pkg>` — add a dependency
- `docker compose up --build` — run the app in Docker (data in the `research-bot-data` volume)

Secrets go in `.env` (see `.env.example`):

- `OPENROUTER_API_KEY`: required for analysis, web research and embeddings.
- `OPENROUTER_MODEL`: optional.
- `OPENALEX_API_KEY`: optional. Without it, all requests share a tiny per-IP daily budget and quickly hit HTTP 429.

The `data/` directory (vector DB, saved sessions) is gitignored. `paths.DATA_DIR` locates it; the `RESEARCH_BOT_DATA_DIR` env var overrides it (Docker uses `/data`). The image installs the package non-editable, so never derive paths from `__file__` relative to the repo; use `DATA_DIR`.

## Testing without live calls

Avoid spending OpenRouter credit or OpenAlex budget in tests:

- **UI:** use `streamlit.testing.v1.AppTest`. Put a fake state in `st.session_state["result_<topic_key>"]` or `["tech_result_<key>"]` / `["emerging_result_<key>"]`, or monkeypatch `research_bot.agent.run_research` / `research_bot.tech.run_tech` with a generator yielding `(node, state)`.
- **Paper selection:** monkeypatch `openalex._query`.
- **Memory and groups:** use a fake `Embeddings` with a temporary Chroma dir.

Widget keys double as the settings store: helpers read them with `st.session_state.get(key, default)`, so the sidebar's run-all button can use values from the Home/Settings sub-tabs. Checkbox groups go through `checkbox_group` (select/deselect-all buttons). It seeds defaults with `st.session_state.setdefault` and creates the checkboxes without `value=`, because the buttons set the keys in an `on_click` callback, and passing `value=` as well would trigger Streamlit's warning about a widget value set two ways.

## Architecture (`src/research_bot/`)

- `topics.py` — the research topics: label, icon, OpenAlex boolean query, LLM focus, and `track_technologies` (adds the sensors and technology chart; on for IoT). Queries must not contain commas, because OpenAlex uses them to separate filters.
- `openalex.py` — paper search.
  - **Sources:** IEEE, Springer (Nature lineage) and Copernicus are publisher lineage IDs in `PUBLISHERS`; arXiv is a source ID. Callers pass the selected subset of `ALL_PUBLISHERS`.
  - **Queries:** up to five run concurrently per topic: one open-access query per publisher label (own candidate pool, so a big publisher can't crowd out IEEE Access), one closed query for all publishers, and arXiv. HTTP 429 is retried with backoff.
  - **Dedup:** open-access results are deduped first, so an OA copy beats its closed version.
  - **Ranking hook:** an optional `relevance_filter` (embedding ranking) runs before selection.
  - **Selection:** `max_abstract_share` of the list is reserved for closed "abstract-only" papers when there are any; open access fills the rest. If open access runs short, `max_abstract_only` still caps closed papers at that share. `balance_publishers` picks round-robin across publishers.
- `fulltext.py` — downloads OA PDFs in parallel and extracts the first pages with `pypdf`. Best effort: HTML/paywall responses are skipped.
- `embeddings.py` — `OpenRouterEmbeddings`, a LangChain `Embeddings` subclass calling OpenRouter `/embeddings`. It caches vectors and records usage (`drain_usage`). `rank_by_relevance` drops near-duplicates and keeps the most topic-relevant candidates.
- `vectorstore.py` — `PaperStore`: a persistent Chroma store in `data/vectordb`, one collection per embedding model.
  - `lookup` reuses stored summaries by id or near-duplicate (cosine ≥ 0.95).
  - `upsert` stores papers, summaries and authors; `author_history` feeds the research groups.
  - `topic_papers` returns a topic's stored papers (window, sources) rebuilt as `Paper`s. Entries stored before full metadata existed fall back to the document text for the abstract and to an OpenAlex URL for the link.
  - Chroma's client creation is not thread-safe, so always get the client through `_client()`. It creates one shared `PersistentClient` under a lock and replaces it if it breaks. Never create a `PersistentClient` elsewhere: parallel agents would crash again.
- `groups.py` — `identify_groups`: authors on ≥2 papers (this run plus history) are merged into co-authorship clusters with a union-find. The id is `RG-` plus a hash of the lead author.
- `agent.py` — the research graph: `search_papers → check_memory → read_full_texts → analyze → store_results`. It ends early if no papers are found.
  - **search_papers:** the relevance filter keeps at least `2 × max_papers` ranked candidates. If the search returns fewer than `max_papers`, `_fill_from_memory` adds stored papers of the topic within the window, honouring the abstract-only cap. It preloads their stored vectors, so neither they nor their summaries are generated again.
  - **analyze:** uses `ChatOpenRouter.with_structured_output(TopicAnalysis, include_raw=True)`; the raw message supplies tokens and cost. The model defines vocabularies (themes, methods, application domains, and technologies when the topic tracks them) and tags each paper from them. The `*_counts` methods count in code and drop off-list labels.
  - **Empty summaries:** abstract-only papers and cached papers get an empty summary. Cached summaries are filled back in afterwards.
  - **Helpers:** `embedder` and `store` live in the state only during a run (`RUNTIME_KEYS`) and are cleared before results are stored.
  - **Config:** `RunConfig` bundles the settings; `research_job` wraps a run as a `runner.Job`.
- `tech.py` — the technology graph `web_research → analyze`. `web_research` calls OpenRouter directly over HTTP with the `web` plugin, because `ChatOpenRouter` drops the `url_citation` annotations. Sources are numbered S1..Sn and cited by the `TechLandscape` structured output.
  - **Lenses:** `LENSES` holds `current` and `emerging`. A lens sets the search prompt, the analyst prompt and the output model: `TechLandscape`, or `EmergingLandscape` with `EmergingItem` (adds stage, organization, potential, adoption window and early-adopter advantage).
  - **App keys:** the app's session-state and widget keys use `lens.prefix`: `tech_*` for current and `emerging_*` for emerging, e.g. `emerging_result_<key>`, `emerging_include_<key>`, `emerging_max_sources`, `run_emerging`. To add a lens, add an entry to `LENSES` and its prefix to `sessions.RESULT_PREFIXES`.
- `runner.py` — `run_parallel(jobs, max_workers)` runs jobs in a thread pool and yields `RunEvent`s through a queue.
- `charts.py` — ECharts option dicts for `st.echarts_chart`. Radar series use `series.data`; bar charts use a dataframe in `dataset.source`, and count bars return `(option, height)`.
- `sessions.py` — pickles the `result_*`, `tech_result_*`, `emerging_result_*` and `usage_log` session keys to `data/sessions`. `load_session` refuses paths outside that folder.

**In the app:**

- Worker threads never call `st.*`: `run_agents` consumes `RunEvent`s in the script thread and updates one `st.status` per job.
- Results live in `st.session_state["result_<topic_key>"]`, `["tech_result_<key>"]` and `["emerging_result_<key>"]`, and each run's usage is appended to `usage_log`.
- Nothing runs until a run button is pressed: Home, Settings, or the sidebar's run-all button.

## Repo tooling

- `setup_project.py` is the one-time bootstrap script that created this repo; it is not part of the app.
- `.claude/settings.json` enables the project-scoped `openrouter` and `langchain-skills` plugins.
- `.claude/skills/developing-with-streamlit` and `.agents/skills/developing-with-streamlit` are symlinks into `.venv/Lib/site-packages/streamlit/...`, so they break if `.venv` is missing. Restore them with `uv sync`, then `uv run streamlit skills --yes`. Use this skill for any Streamlit work.
