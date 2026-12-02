# Research bot

A Streamlit app with three tabs of LangChain/LangGraph agents that use models on
[OpenRouter](https://openrouter.ai):

- **Latest research**: for each environmental-monitoring topic, a research
  agent finds recent papers from **IEEE, Springer, Copernicus and arXiv** (via
  [OpenAlex](https://openalex.org)). It reads the **open-access full texts**
  and writes a summary per paper, a general summary and an assessment of the
  topic, and data for charts.
- **Current technology**: for each technology area, an agent searches the web
  (up to 15 sources). It reports the current software, frameworks, tools and
  hardware, along with best practices.
- **Emerging technology**: for the same technology areas, a scouting agent
  searches the web (up to 15 sources) for experimental, early-stage and startup
  technology worth adopting early, for an early-adopter advantage.

Nothing runs until you press a run button. Results stay in the browser session,
and you can save them to disk.

## Latest research tab

Topics: Air quality · Water quality · Flood forecasting · Mangrove monitoring ·
Knowledge transfer · AR/VR/XR assistants · IoT and environment monitoring ·
New trends

The **Home** sub-tab holds the research settings and a **Run agent for
selected topics** button:

| Setting | What it does |
|---|---|
| Papers per topic | 3-30 papers (default 15) |
| Max share of abstract-only papers | 0-100% of each list reserved for papers that aren't open access, such as most of IEEE Xplore (default 30%). Open-access papers fill the rest; 0% keeps the list fully open access |
| Parallel workers | 1-8 agents at once, in all tabs. Also sets how many PDFs each topic downloads at once |
| Balance sources (editorials) | Picks papers round-robin across the selected sources, so one publisher can't dominate the list |
| Sources | IEEE, Springer, Copernicus and arXiv checkboxes, with **Select all** / **Deselect all** |
| Topics | Checkboxes for the topics to show and run, with **Select all** / **Deselect all** |
| Search queries | An editable OpenAlex boolean query per topic, matched on titles and abstracts |

Each topic sub-tab only shows results:

- **Paper cards.**
  - Each card has badges for publisher, open access, full text read, near
    duplicate and "from memory", plus the paper's research groups.
  - Each card has an AI summary, written from the full text when the PDF can be
    downloaded. Papers that aren't open access show their abstract instead.
- **A general summary and an assessment**: state of the field, strengths, gaps
  and opportunities.
- **Charts:**
  - Research themes (radar).
  - Trend momentum (radar).
  - Use cases / application domains.
  - Methods.
  - Publications per month by publisher.
  - Recurring research groups.
  - **Sensors and technology**, only for *IoT and environment monitoring*.
- **Research groups.** Authors who appear on two or more papers, in this run or
  in earlier runs stored in the vector database, form co-authorship groups. Each
  group gets a stable id (e.g. `RG-1A2B3C`) and is listed in a table.

## Current technology tab

Subtopics: AI · Data science · Geodata · Satellite data · Industrial
automation · IoT

The **Settings** sub-tab has subtopic checkboxes (with **Select all** /
**Deselect all**), a sources slider (1-15 web
sources per subtopic) and a **Run agent for selected subtopics** button.

Each subtopic sub-tab shows:

- An overview, best practices and an assessment.
- A table of software, frameworks, tools and hardware, with maturity and
  momentum scores.
- The cited sources.
- Charts:
  - Maturity vs. momentum.
  - Momentum (radar).
  - Use cases.
  - Categories.
  - Sources by domain.

## Emerging technology tab

This tab has the same subtopics and the same layout as Current technology: a
**Settings** sub-tab with checkboxes, a sources slider (1-15) and a **Run
scouting agent for selected subtopics** button, plus one sub-tab per
subtopic. The two tabs keep separate settings and results.

The scouting agent looks for technology that is gaining traction but isn't
mainstream yet:

- startup products;
- new open-source projects with fast-growing communities;
- public betas and previews;
- research prototypes moving toward real use.

The aim is an early-adopter advantage, the way people who started using AI
coding agents such as Claude Code 1-2 years ago are now ahead. Each subtopic
sub-tab shows:

- An overview, an **early-adoption playbook** and an assessment (early-adopter
  bets, watch list, risks such as hype or a startup disappearing, and
  recommendations).
- A table with each technology's organization, stage, maturity, momentum,
  **potential**, **when to adopt** (adopt now, pilot within a year, or watch
  for 1-2 years) and **early-adopter advantage**.
- The cited sources.
- Charts:
  - Opportunity map: maturity vs. potential. High potential with low maturity
    is the early-adopter sweet spot.
  - Momentum (radar).
  - Use cases.
  - Categories.
  - Stage.
  - When to adopt.
  - Sources by domain.

## Sidebar

| Option | What it does |
|---|---|
| Publication window | 1, 2, 3, 6, 9, 12, 18 or 24 months (default 1 month) |
| Model | GPT-6 Luna (default), GPT-6 Luna Pro, Claude Sonnet 5.5, Mistral Large 4, Mistral Medium 3.5, or any OpenRouter model id you type |
| Embedding model | Model for relevance ranking and the vector database, or Off |
| Run all agents | Runs every selected research topic and current and emerging technology subtopic at once |
| Save session / Load | Saves all results to `data/sessions/` and loads them back |
| Tokens and cost | Total tokens and OpenRouter cost of the runs in this session |

## Vector database (memory)

When an embedding model is selected, papers and their summaries are stored in a
local [Chroma](https://www.trychroma.com) database in `data/vectordb`. On later
runs, the agent:

- reuses the stored summary of a paper it has already read, instead of
  rereading it;
- flags near-duplicates (for example, a preprint and its journal version);
- ranks candidates by relevance to the topic;
- **fills the list from earlier searches**: when a search returns fewer papers
  than *Papers per topic*, it adds this topic's stored papers that are inside
  the publication window and from the selected sources. Papers found both now
  and earlier always appear.

Papers from memory show a "from memory" badge and cost no new model,
embedding or PDF calls.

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
| `OPENROUTER_API_KEY` | Yes, for AI summaries, web research and embeddings | Without it, papers are still listed with abstracts |
| `OPENROUTER_MODEL` | No | Default model id (default `openai/gpt-6-luna`) |
| `OPENALEX_API_KEY` | Recommended | Free at <https://openalex.org/settings/api>. Without it, requests share a small daily budget per IP address |
| `RESEARCH_BOT_DATA_DIR` | No | Folder for the vector database and saved sessions (default `data/` in the repo). Read from the process environment, not from `.env` |

## Docker

The image runs the same app and works locally or on any container platform.
API keys are passed in at run time and never baked into the image.

**Locally** with Docker Compose (reads `.env` if present, keeps data in the
`research-bot-data` volume):

```bash
docker compose up --build        # http://localhost:8501
HOST_PORT=8080 docker compose up # use another host port
```

**Plain Docker:**

```bash
docker build -t research-bot .
docker run --rm -p 8501:8501 --env-file .env -v research-bot-data:/data research-bot
```

**In the cloud** (Google Cloud Run, Azure Container Apps, AWS App Runner,
Render, Fly.io, ...): push the image to a registry and deploy it.

- Set `OPENROUTER_API_KEY` (and optionally `OPENALEX_API_KEY`,
  `OPENROUTER_MODEL`) as secrets or environment variables of the service.
- The container listens on `$PORT` (default 8501), which these platforms set.
- The vector database and saved sessions live in `/data`. Mount a persistent
  volume there to keep the paper memory across restarts; without one, it
  starts empty after each redeploy.
- The app has no login. Put it behind the platform's authentication (e.g.
  Cloud Run IAM, an identity-aware proxy) before exposing it publicly, since
  every visitor spends your OpenRouter credit.
- The image has a health check on `/_stcore/health`.

Example for Cloud Run:

```bash
gcloud run deploy research-bot --source . --port 8501 \
  --set-secrets OPENROUTER_API_KEY=openrouter-key:latest --no-allow-unauthenticated
```

## Project layout

```
streamlit_app.py            Streamlit UI (tabs, sidebar, charts, cards)
src/research_bot/
  topics.py                 Research topics and their default search queries
  openalex.py               Paper search, source filters, open-access cap, balancing
  fulltext.py               Open-access PDF download and text extraction
  embeddings.py             OpenRouter embeddings and relevance ranking
  vectorstore.py            Chroma paper memory (reuse, near-duplicates, authors)
  groups.py                 Research groups from recurring authors
  agent.py                  LangGraph research workflow and LLM analysis
  tech.py                   LangGraph technology workflow (web search + analysis), current and emerging lenses
  runner.py                 Runs agents in parallel and streams their progress
  charts.py                 ECharts options for all charts
  sessions.py               Save and load sessions
  paths.py                  Data folder (RESEARCH_BOT_DATA_DIR override)
Dockerfile, compose.yaml    Container image and local Compose setup
```

## Contributors

- fernando ([farevalon](https://github.com/farevalon)) — author and maintainer
- [Claude Code](https://claude.com/claude-code) (Anthropic) — AI pair programmer

See [CHANGELOG.md](CHANGELOG.md) for the release history.
