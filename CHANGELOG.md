# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-02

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
