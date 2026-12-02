# Research bot

A Streamlit app that tracks the latest research on environmental-monitoring
topics. For each topic, a LangChain/LangGraph research agent:

1. searches recent papers from **IEEE, Springer, Copernicus and arXiv** (via
   [OpenAlex](https://openalex.org)),
2. downloads and reads the **open-access full texts** (PDF),
3. asks an LLM through [OpenRouter](https://openrouter.ai) for a summary of each
   paper, a general summary and an assessment of the topic, and data for charts.

## Topics

Air quality · Water quality · Flood forecasting · Mangrove monitoring ·
Knowledge transfer · AR/VR/XR assistants · IoT and environment monitoring ·
New trends

Each topic has its own sub-tab with an editable search query (OpenAlex boolean
syntax on titles and abstracts) and a **Run research agent** button.

## What you get per topic

- Up to **15 recent papers**. Open-access papers come first and get an AI
  summary, written from the full text when the PDF can be downloaded.
  Papers that aren't open access show their abstract only and are capped at a
  configurable share of the list (30% by default).
- A **general summary** and an **assessment** (state of the field, strengths,
  gaps and limitations, opportunities).
- **Charts**: radar charts of the most common research themes and of AI-rated
  trend momentum, a bar chart of the most common methods, and publications per
  month by publisher.

## Sidebar options

| Option | What it does |
|---|---|
| Publication window | 3, 6 or 12 months |
| Model | GPT-6 Luna (default), GPT-6 Luna Pro, Claude Sonnet 5.5, Mistral Large 4, Mistral Medium 3.5, or any OpenRouter model id you type |
| Max share of abstract-only papers | 0-100% cap on papers that aren't open access |
| Parallel workers | 1-8 topics researched at once (also the number of concurrent PDF downloads per topic) |
| Sources | IEEE, Springer, Copernicus, arXiv checkboxes |
| Topics | Checkboxes for the topics to show and run |
| Run agent for selected topics | Runs all selected topics in parallel |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
cp .env.example .env   # then fill in the keys
uv run streamlit run streamlit_app.py
```

`.env` settings:

| Variable | Required | Notes |
|---|---|---|
| `OPENROUTER_API_KEY` | Yes, for AI summaries | Without it, papers are still listed with abstracts |
| `OPENROUTER_MODEL` | No | Default model id (default `openai/gpt-6-luna`) |
| `OPENALEX_API_KEY` | Recommended | Free at <https://openalex.org/settings/api>. Without it, requests share a small daily budget per IP address |

## Project layout

```
streamlit_app.py            Streamlit UI (tabs, sidebar, charts, paper cards)
src/reserarch_bot/
  topics.py                 Topics and their default search queries
  openalex.py               Paper search, source filters, open-access cap
  fulltext.py               Open-access PDF download and text extraction
  agent.py                  LangGraph research workflow and LLM analysis
  charts.py                 ECharts options for the topic charts
```

## Contributors

- fernando ([farevalon](https://github.com/farevalon)) — author and maintainer
- [Claude Code](https://claude.com/claude-code) (Anthropic) — AI pair programmer

See [CHANGELOG.md](CHANGELOG.md) for the release history.
