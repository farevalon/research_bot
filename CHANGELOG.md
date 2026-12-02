# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-02

Built with Claude Code (Claude Opus 5.5). Tokens used for this pull request:
**22,680,695**.

| Token type | Count |
|---|---|
| Input | 198 |
| Output | 123,863 |
| Cache write | 230,419 |
| Cache read | 22,326,215 |

This release and the Current technology tab (0.3.0) were developed together
in one Claude Code session, so they can't be measured separately. All of
those tokens are counted here once, and 0.3.0 counts only the work done after
that. The figures exclude any OpenRouter or OpenAlex usage of the app itself.

### Added

- Home sub-tab in "Latest research" for all parameters, checkboxes and the
  run button. Topic sub-tabs only show results.
- Papers-per-topic slider (3-30).
- "Balance sources (editorials)" toggle: picks papers round-robin across the
  selected sources.
- Use case / application domain chart per topic.
- Sensors and technology chart for the "IoT and environment monitoring" topic.
- Vector database (Chroma, `data/vectordb`) with OpenRouter embeddings.
  - Ranks candidates by relevance.
  - Reuses stored summaries and flags near-duplicate papers, which saves tokens.
  - An embedding-model dropdown sits in the sidebar.
- Research groups.
  - Recurring authors are grouped into co-authorship groups with stable ids
    (`RG-xxxxxx`).
  - The groups appear on paper cards, in the AI summary, in a chart and in a
    table.
- Sidebar items:
  - "Run all agents" button.
  - Save session and load session (`data/sessions`).
  - Total tokens and cost.

### Changed

- The publication window is a slider from 1 to 24 months; the default is now
  1 month.
- The sidebar now holds only the publication window, model, embedding model,
  the run-all button, sessions, and tokens and cost.
- The package was renamed from `reserarch_bot` to `research_bot`, and the
  project from `reserarch-bot` to `research-bot`.

### Fixed

- Parallel agents no longer crash when they open the vector database at the
  same time ("Could not connect to tenant default_tenant", `KeyError` on the
  database path, "'RustBindingsAPI' object has no attribute 'bindings'"). The
  Chroma client is now created once under a lock and recreated if it breaks.
- An open-access copy of a paper is now preferred over its closed duplicate.

## [0.1.0] - 2026-12-02

Built with Claude Code (Claude Opus 5.5). Tokens used for this pull request
(PR #1): **12,643,490**.

| Token type | Count |
|---|---|
| Input | 180 |
| Output | 81,380 |
| Cache write | 188,025 |
| Cache read | 12,373,905 |

### Added

- Streamlit app with a "Latest research" tab and a sub-tab per topic: air
  quality, water quality, flood forecasting, mangrove monitoring, knowledge
  transfer, AR/VR/XR assistants, IoT and environment monitoring, and new trends.
- Research agent built with LangGraph (search papers → read full texts →
  analyze) using LangChain's `ChatOpenRouter` with structured output.
- Paper search through OpenAlex restricted to IEEE, Springer, Copernicus and
  arXiv, with up to 15 recent papers per topic and open-access papers first.
- Open-access PDF download and text extraction with `pypdf`, so summaries are
  based on full text when available.
- Per-paper AI summaries, a general topic summary and an assessment (state of
  the field, strengths, gaps, opportunities).
- Charts: radar charts for research themes and trend momentum, a methods bar
  chart and publications per month by publisher.
- Sidebar options: publication window, model dropdown (GPT-6 Luna by default,
  GPT-6 Luna Pro, Claude Sonnet 5.5, Mistral Large 4, Mistral Medium 3.5 or
  any OpenRouter id), slider for the maximum share of abstract-only papers,
  slider for parallel workers, source checkboxes and topic checkboxes.
- Parallel execution: selected topics run concurrently, each topic's OpenAlex
  queries run concurrently, and PDFs download in parallel; OpenAlex rate limits
  are retried with backoff.
- `.env.example` documenting `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` and
  `OPENALEX_API_KEY`.
- README, CHANGELOG and CLAUDE.md documentation.

### Changed

- Python requirement lowered from 3.15 to 3.14, because a LangChain dependency
  (`zstandard`) has no prebuilt Python 3.15 package for Windows.
