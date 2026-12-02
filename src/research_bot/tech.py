r"""Technology agents per subtopic, through one of two lenses:

- current: popular tools, hardware and best practices (state of practice);
- emerging: experimental, early-stage and startup technology worth adopting
  early, for an early-adopter advantage.

LangGraph workflow:

    web_research -> analyze -> END
                \-> END (no sources found)

`web_research` calls OpenRouter with its web-search plugin directly over HTTP:
`ChatOpenRouter` drops the plugin's `url_citation` annotations, which are the
verifiable sources. `analyze` then uses `ChatOpenRouter` with structured output
to turn the cited briefing into a landscape of tools plus best practices.
"""

import os
from collections import Counter
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Any, Literal, TypedDict
from urllib.parse import urlparse

import requests
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from research_bot.agent import count_labels
from research_bot.runner import Job

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_SOURCES = 15


@dataclass(frozen=True)
class TechTopic:
    key: str
    label: str
    icon: str
    focus: str


TECH_TOPICS: list[TechTopic] = [
    TechTopic(
        "ai",
        "AI",
        ":material/psychology:",
        "LLMs and foundation models, ML/DL frameworks, agent frameworks, MLOps and "
        "model serving, AI accelerators (GPUs, NPUs, edge AI chips)",
    ),
    TechTopic(
        "data_science",
        "Data science",
        ":material/analytics:",
        "Python/R data stack, dataframe engines, notebooks, visualization and dashboards, "
        "workflow orchestration, data platforms and lakehouses",
    ),
    TechTopic(
        "geodata",
        "Geodata",
        ":material/map:",
        "GIS desktop and server software, spatial databases, geospatial Python/R libraries, "
        "web mapping, cloud-native formats (COG, GeoParquet, STAC, Zarr)",
    ),
    TechTopic(
        "satellite_data",
        "Satellite data",
        ":material/satellite_alt:",
        "Earth observation missions and data access (Copernicus/Sentinel, Landsat, "
        "commercial constellations), processing platforms (Google Earth Engine, openEO, "
        "Copernicus Data Space), SAR and optical toolboxes, EO foundation models",
    ),
    TechTopic(
        "industrial_automation",
        "Industrial automation",
        ":material/precision_manufacturing:",
        "PLCs and controllers, SCADA, OPC UA and industrial protocols, industrial edge "
        "computing, digital twins, robotics, IIoT platforms",
    ),
    TechTopic(
        "iot",
        "IoT",
        ":material/sensors:",
        "microcontrollers and boards, environmental sensors, LPWAN (LoRaWAN, NB-IoT), MQTT "
        "and IoT protocols, IoT cloud platforms, edge AI on devices, power and enclosures",
    ),
]
TECH_TOPICS_BY_KEY = {t.key: t for t in TECH_TOPICS}

Category = Literal[
    "Software", "Framework/Library", "Tool", "Hardware", "Platform/Service", "Standard/Protocol"
]


# --- Structured output ---------------------------------------------------------


class TechItem(BaseModel):
    name: str = Field(description="Product, project or standard name.")
    category: Category
    description: str = Field(description="One sentence: what it is and why it matters now.")
    maturity: int = Field(description="0 (experimental) to 10 (industry standard).")
    momentum: int = Field(description="0 (declining) to 10 (rapidly gaining adoption).")
    source_ids: list[str] = Field(description="Ids (e.g. 'S3') of sources mentioning it.")
    application_domains: list[str] = Field(
        description="1-3 labels copied exactly from `application_domains`."
    )


class SourceNote(BaseModel):
    id: str = Field(description="Source id, e.g. 'S1'.")
    summary: str = Field(description="One sentence on what this source contributes.")


class TechLandscape(BaseModel):
    items: list[TechItem] = Field(
        description="8-15 of the most relevant current software, frameworks, tools, "
        "hardware, platforms and standards."
    )
    application_domains: list[str] = Field(
        description="4-8 short labels (max 4 words) for the use cases / application "
        "domains these technologies serve, e.g. 'Environmental monitoring', "
        "'Precision agriculture', 'Smart cities', 'Manufacturing', 'Disaster response'."
    )
    best_practices: str = Field(
        description="Markdown bullet list of 6-10 current best practices, each citing "
        "source ids in brackets, e.g. [S2]."
    )
    overall_summary: str = Field(
        description="Markdown overview (1-2 short paragraphs) of the current landscape."
    )
    assessment: str = Field(
        description="Markdown with bolded headings **Mainstream choices**, **Emerging**, "
        "**Risks and lock-in**, **Recommendations** (for an environmental-monitoring "
        "research group), each with bullet points."
    )
    sources: list[SourceNote] = Field(description="One note per source id provided.")

    def domain_counts(self) -> Counter[str]:
        return count_labels(self.application_domains, (i.application_domains for i in self.items))


Stage = Literal[
    "Research prototype", "Early open source", "Beta / preview", "Startup product", "Early production"
]
AdoptionWindow = Literal["Adopt now", "Pilot within a year", "Watch (1-2 years)"]


class EmergingItem(TechItem):
    maturity: int = Field(description="0 (lab prototype) to 10 (proven in production).")
    momentum: int = Field(
        description="0 (stalling) to 10 (fast-growing: users, stars, funding, releases)."
    )
    stage: Stage
    organization: str = Field(description="Startup, lab, company or community behind it.")
    potential: int = Field(
        description="0 (niche) to 10 (could reshape environmental monitoring work if it matures)."
    )
    adoption_window: AdoptionWindow
    early_adopter_advantage: str = Field(
        description="One sentence: what an early adopter gains by starting now (skills, data, "
        "influence on the product, head start), like early users of AI coding agents gained."
    )


class EmergingLandscape(TechLandscape):
    items: list[EmergingItem] = Field(  # ty: ignore[incompatible-attribute-override]
        description="8-15 emerging, experimental or startup technologies (not mainstream "
        "tools): new products, early open-source projects, betas and research prototypes."
    )
    best_practices: str = Field(
        description="Markdown bullet list: an early-adoption playbook of 6-10 practices "
        "(piloting, sandboxing, exit plans, measuring value), each citing source ids, e.g. [S2]."
    )
    overall_summary: str = Field(
        description="Markdown overview (1-2 short paragraphs) of what is emerging and why now."
    )
    assessment: str = Field(
        description="Markdown with bolded headings **Early-adopter bets**, **Watch list**, "
        "**Risks (hype, vendor survival, lock-in)** and **Recommendations** (for an "
        "environmental-monitoring research group), each with bullet points."
    )


# --- Lenses ------------------------------------------------------------------------

AUDIENCE = (
    "The audience is an environmental-monitoring research group (air and water quality, "
    "floods, mangroves, IoT sensing)."
)


@dataclass(frozen=True)
class TechLens:
    key: str
    label: str  # Tab label
    icon: str
    prefix: str  # Prefix of the app's session-state and widget keys
    search_prompt: str  # Format fields: today, label, focus
    analyst_prompt: str
    landscape: type[TechLandscape]


LENSES: dict[str, TechLens] = {
    "current": TechLens(
        key="current",
        label="Current technology",
        icon=":material/memory:",
        prefix="tech",
        search_prompt=(
            "Today is {today}. Research the current state of practice for **{label}**: the "
            "most popular and the emerging software, frameworks, tools and hardware, and the "
            "established best practices. Cover: {focus}. " + AUDIENCE + " Prefer recent, "
            "authoritative sources (official docs, release notes, surveys, benchmarks, vendor "
            "pages) and write a detailed briefing that cites them."
        ),
        analyst_prompt="You are a technology analyst. Use only the briefing and sources given; "
        "cite source ids; do not invent products, versions or numbers.",
        landscape=TechLandscape,
    ),
    "emerging": TechLens(
        key="emerging",
        label="Emerging technology",
        icon=":material/rocket_launch:",
        prefix="emerging",
        search_prompt=(
            "Today is {today}. Scout **emerging, experimental and startup technology** in "
            "**{label}** that is worth adopting early. Look for things launched or gaining "
            "traction in the last 12-18 months: startup products (seed to Series B, "
            "accelerator batches), new open-source projects with fast-growing communities, "
            "public betas and previews, and research prototypes moving toward real use. Cover: "
            "{focus}. Skip mainstream, established tools. The goal is an early-adopter "
            "advantage, the way people who started using AI coding agents such as Claude Code "
            "1-2 years ago are now far ahead. " + AUDIENCE + " For each technology, find who "
            "builds it, its stage, traction signals and what early users report. Prefer recent "
            "sources (launch posts, funding news, GitHub, preprints, technical blogs) and write "
            "a detailed briefing that cites them."
        ),
        analyst_prompt="You are a technology scout advising early adopters. Use only the "
        "briefing and sources given; cite source ids; do not invent products, companies, "
        "funding or numbers. Be candid about hype and the risk that a startup disappears.",
        landscape=EmergingLandscape,
    ),
}


# --- Graph -------------------------------------------------------------------------


@dataclass(frozen=True)
class TechConfig:
    model: str
    max_sources: int
    lens: str = "current"  # Key of LENSES


class TechState(TypedDict, total=False):
    topic_key: str
    lens: str  # Key of LENSES (missing in results saved before lenses: "current")
    model: str
    max_sources: int
    briefing: str
    sources: list[dict[str, str]]  # id, title, url, domain, snippet
    landscape: TechLandscape | None
    skipped_analysis: str
    usage: list[dict]
    ran_at: str


def web_research(state: TechState) -> TechState:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return {"sources": [], "skipped_analysis": "OPENROUTER_API_KEY is not set."}
    topic = TECH_TOPICS_BY_KEY[state["topic_key"]]
    prompt = LENSES[state.get("lens", "current")].search_prompt.format(
        today=f"{date.today():%B %d, %Y}", label=topic.label, focus=topic.focus
    )
    response = requests.post(
        OPENROUTER_CHAT_URL,
        headers={"Authorization": f"Bearer {key}", "X-Title": "Research bot"},
        json={
            "model": state["model"],
            "messages": [{"role": "user", "content": prompt}],
            "plugins": [{"id": "web", "max_results": state["max_sources"]}],
        },
        timeout=180,
    )
    if response.status_code != 200:
        raise RuntimeError(f"OpenRouter web search returned {response.status_code}: {response.text[:300]}")
    body = response.json()
    message = body["choices"][0]["message"]

    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    for note in message.get("annotations") or []:
        cite = note.get("url_citation") or {}
        url = cite.get("url", "")
        if note.get("type") != "url_citation" or not url or url in seen:
            continue
        seen.add(url)
        sources.append(
            {
                "id": f"S{len(sources) + 1}",
                "title": cite.get("title") or url,
                "url": url,
                "domain": urlparse(url).netloc.removeprefix("www."),
                "snippet": (cite.get("content") or "")[:600],
            }
        )
        if len(sources) >= state["max_sources"]:
            break

    usage_info = body.get("usage") or {}
    usage = [
        *state.get("usage", []),
        {
            "kind": "web search",
            "model": body.get("model", state["model"]),
            "input_tokens": usage_info.get("prompt_tokens", 0),
            "output_tokens": usage_info.get("completion_tokens", 0),
            "cost": float(usage_info.get("cost") or 0.0),
        },
    ]
    return {"briefing": message.get("content") or "", "sources": sources, "usage": usage}


def analyze(state: TechState) -> TechState:
    topic = TECH_TOPICS_BY_KEY[state["topic_key"]]
    lens = LENSES[state.get("lens", "current")]
    source_list = "\n".join(
        f"[{s['id']}] {s['title']} ({s['url']})\n{s['snippet']}" for s in state["sources"]
    )
    model = ChatOpenRouter(
        model=state["model"], temperature=0.2, max_tokens=8_000, app_title="Research bot", max_retries=2
    )
    result = model.with_structured_output(lens.landscape, include_raw=True).invoke(
        [
            ("system", lens.analyst_prompt),
            (
                "human",
                f"Subtopic: {topic.label}\nScope: {topic.focus}\n\nBriefing:\n{state['briefing']}"
                f"\n\nSources:\n{source_list}",
            ),
        ]
    )
    assert isinstance(result, dict)
    usage = [*state.get("usage", [])]
    if (raw := result.get("raw")) is not None:
        tokens = getattr(raw, "usage_metadata", None) or {}
        usage.append(
            {
                "kind": "chat",
                "model": raw.response_metadata.get("model_name", state["model"]),
                "input_tokens": tokens.get("input_tokens", 0),
                "output_tokens": tokens.get("output_tokens", 0),
                "cost": float(raw.response_metadata.get("cost") or 0.0),
            }
        )
    landscape = result.get("parsed")
    if not isinstance(landscape, TechLandscape):
        return {
            "landscape": None,
            "skipped_analysis": f"Could not parse the model's analysis: "
            f"{result.get('parsing_error') or 'no structured output'}. Try again or another model.",
            "usage": usage,
        }
    return {"landscape": landscape, "usage": usage}


def _after_research(state: TechState) -> str:
    return "analyze" if state.get("sources") else END


@lru_cache(maxsize=1)
def build_tech_graph():
    graph = StateGraph(TechState)  # ty: ignore[invalid-argument-type]
    graph.add_node("web_research", web_research)
    graph.add_node("analyze", analyze)
    graph.add_edge(START, "web_research")
    graph.add_conditional_edges("web_research", _after_research, ["analyze", END])
    graph.add_edge("analyze", END)
    return graph.compile()


def run_tech(topic_key: str, config: TechConfig):
    state: TechState = {
        "topic_key": topic_key,
        "lens": config.lens,
        "model": config.model,
        "max_sources": min(MAX_SOURCES, max(1, config.max_sources)),
        "usage": [],
    }
    for update in build_tech_graph().stream(state, stream_mode="updates"):
        for node, changes in update.items():
            state.update(changes or {})
            yield node, state


def tech_job(topic_key: str, config: TechConfig) -> Job:
    """A job for `runner.run_parallel` that surveys one technology subtopic."""
    return lambda: run_tech(topic_key, config)


def _score(value: int) -> int:
    return max(0, min(10, value))


def item_rows(landscape: TechLandscape) -> list[dict[str, Any]]:
    rows = []
    for i in landscape.items:
        row: dict[str, Any] = {"Name": i.name, "Category": i.category}
        if isinstance(i, EmergingItem):
            row |= {"Organization": i.organization, "Stage": i.stage, "Adoption": i.adoption_window}
        row |= {"Maturity": _score(i.maturity), "Momentum": _score(i.momentum)}
        if isinstance(i, EmergingItem):
            row["Potential"] = _score(i.potential)
        row |= {"Sources": ", ".join(i.source_ids), "Description": i.description}
        if isinstance(i, EmergingItem):
            row["Early-adopter advantage"] = i.early_adopter_advantage
        rows.append(row)
    return rows
