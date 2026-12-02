# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

Each release lists the Claude Code tokens and cost of its pull request. Cost
is at Claude Opus 5.5 API list prices per million tokens: $4 input, $20
output, $5 for 5-minute and $8 for 1-hour cache writes, and $0.20 cache reads.
It is what the same usage would cost through the Claude API, not necessarily
what a Claude subscription bills.

## [0.6.0] - 2026-12-02

Built with Claude Code (Claude Opus 5.5). Tokens used for this pull request:
**1,326,309**.

| Token type | Count |
|---|---|
| Input | 42 |
| Output | 9,602 |
| Cache write | 42,062 |
| Cache read | 1,274,603 |
| **Cost (USD)** | **$0.78** |

The figures exclude any OpenRouter or OpenAlex usage of the app itself. The
session also produced the IEEE pull request (0.5.0); this entry counts the
stretch from the start of the session to the IEEE question. Committing and
opening both pull requests came later and is not counted.

### Added

- Docker deployment: a `Dockerfile` (multi-stage uv build, non-root user,
  health check, listens on `$PORT` for cloud platforms) and a `compose.yaml`
  for running locally with the data in a named volume. See the README's
  Docker section for local and cloud use.
- `RESEARCH_BOT_DATA_DIR` environment variable to move the vector database
  and saved sessions out of the repository's `data/` folder (the image uses
  `/data`).

## [0.5.0] - 2026-12-02

Built with Claude Code (Claude Opus 5.5). Tokens used for this pull request:
**1,313,498**.

| Token type | Count |
|---|---|
| Input | 32 |
| Output | 13,630 |
| Cache write | 22,191 |
| Cache read | 1,277,645 |
| **Cost (USD)** | **$0.71** |

The figures exclude any OpenRouter or OpenAlex usage of the app itself. The
session also produced the Docker pull request (0.6.0); this entry counts the
stretch from the IEEE question to when the entry was written. Committing and
opening both pull requests came after and is not counted.

### Changed

- Paper search gives each publisher (IEEE, Springer, Copernicus) its own pool
  of open-access candidates. Before, Springer filled most of the shared pool
  and IEEE Access papers rarely made the list. A search now sends up to five
  OpenAlex requests per topic instead of three.
- **Max share of abstract-only papers** now reserves that share of each list
  for papers that aren't open access, such as most of IEEE Xplore. Before,
  they only filled slots that open access left free, so with enough
  open-access papers they never appeared.

## [0.4.0] - 2026-12-02

Built with Claude Code (Claude Opus 5.5). Tokens used for this pull request:
**6,713,126**.

| Token type | Count |
|---|---|
| Input | 58 |
| Output | 30,826 |
| Cache write | 93,892 |
| Cache read | 6,588,350 |
| **Cost (USD)** | **$2.69** |

The figures exclude any OpenRouter or OpenAlex usage of the app itself.

### Added

- **Select all** / **Deselect all** buttons for every group of checkboxes:
  - Sources and Topics in the Latest research Home sub-tab;
  - Subtopics in the Settings sub-tabs of Current technology and Emerging
    technology.
- Each group's title shows how many boxes are checked (e.g. "Topics (8/8)"),
  and a button is disabled when it would change nothing.
- Latest research fills each topic up to the papers-per-topic setting with
  papers from earlier searches. When a search returns fewer papers than the
  setting, the free slots are filled from the vector database with this
  topic's stored papers that are inside the publication window and from the
  selected sources (newest first, within the abstract-only cap).
  - Overlapping papers, found both now and earlier, are always shown.
  - Stored papers reuse their summaries and vectors, so they cost no new
    model, embedding or PDF calls.
  - Papers are now stored with their link, PDF link, venue, authors, citations
    and abstract, so their cards can be shown again.

### Fixed

- The relevance ranking kept only the most relevant half of the candidates,
  even when that left fewer papers than the papers-per-topic setting. It now
  keeps at least twice that number (or all candidates, if there are fewer).

## [0.3.0] - 2026-12-02

Built with Claude Code (Claude Opus 5.5). Tokens used for this pull request:
**8,022,499**.

| Token type | Count |
|---|---|
| Input | 96 |
| Output | 50,782 |
| Cache write | 87,869 |
| Cache read | 7,883,752 |
| **Cost (USD)** | **$3.30** |

This count covers the Emerging technology tab, splitting the work into two
pull requests, and reopening this one against `main`. The Current technology
tab was built together with 0.2.0, and its tokens are counted there. The
figures exclude any OpenRouter or OpenAlex usage of the app itself.

### Added

- "Current technology" tab. It has a sub-tab per subtopic: AI, data science,
  geodata, satellite data, industrial automation and IoT.
  - A LangGraph agent searches the web through OpenRouter's web plugin (up to
    15 sources per subtopic, set with a slider). It reports current software,
    frameworks, tools and hardware, with best practices and an assessment.
  - Charts: maturity vs. momentum, momentum radar, use cases, categories and
    sources by domain.
- "Emerging technology" tab, aimed at early adoption. It has the same subtopics
  and layout as "Current technology", with separate settings (checkboxes and a
  1-15 sources slider) and results.
  - A scouting agent looks for experimental, early-stage and startup technology
    from the last 12-18 months.
  - It rates each technology's stage, maturity, momentum, potential and when
    to adopt it, and says what an early adopter gains.
  - It writes an early-adoption playbook and an assessment of bets, watch list
    and risks.
  - Charts: an opportunity map (maturity vs. potential), stage, when to adopt,
    momentum, use cases, categories and sources by domain.
- Each technology tab has a Settings sub-tab with the subtopic checkboxes, the
  sources slider and its run button. Subtopic sub-tabs only show results.

### Changed

- "Run all agents" in the sidebar also runs the selected subtopics of both
  technology tabs.
- Saved sessions also keep the technology results.

## [0.2.0] - 2026-12-02

Built with Claude Code (Claude Opus 5.5). Tokens used for this pull request:
**22,680,695**.

| Token type | Count |
|---|---|
| Input | 198 |
| Output | 123,863 |
| Cache write | 230,419 |
| Cache read | 22,326,215 |
| **Cost (USD)** | **$8.79** |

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
| **Cost (USD)** | **$5.61** |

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
