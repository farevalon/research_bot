"""Research topics tracked by the app and their default OpenAlex queries.

Queries use OpenAlex boolean syntax (AND / OR / NOT, quoted phrases) and are
matched against titles and abstracts. Avoid commas: OpenAlex uses them to
separate filters.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    key: str
    label: str
    icon: str
    query: str
    focus: str  # Extra guidance for the LLM's topic assessment
    # Also tag the sensors and technologies each paper uses (extra chart)
    track_technologies: bool = False


TOPICS: list[Topic] = [
    Topic(
        key="air_quality",
        label="Air quality",
        icon=":material/air:",
        query='"air quality" AND (monitoring OR forecasting OR sensors OR "machine learning")',
        focus="monitoring networks, low-cost sensors, forecasting models and health impacts",
    ),
    Topic(
        key="water_quality",
        label="Water quality",
        icon=":material/water_drop:",
        query='"water quality" AND (monitoring OR prediction OR "remote sensing" OR sensors)',
        focus="in-situ and remote sensing monitoring, prediction models and pollution sources",
    ),
    Topic(
        key="flood_forecasting",
        label="Flood forecasting",
        icon=":material/flood:",
        query='"flood forecasting" OR "flood prediction" OR "flood early warning" OR "flood nowcasting"',
        focus="hydrological and data-driven models, early warning systems and operational use",
    ),
    Topic(
        key="mangrove_monitoring",
        label="Mangrove monitoring",
        icon=":material/forest:",
        query='mangrove AND (monitoring OR mapping OR "remote sensing" OR "blue carbon")',
        focus="remote sensing, mapping methods, blue carbon and conservation outcomes",
    ),
    Topic(
        key="knowledge_transfer",
        label="Knowledge transfer",
        icon=":material/school:",
        query='"knowledge transfer" AND (environmental OR climate OR "science-policy" OR stakeholders OR "capacity building")',
        focus="science-to-practice transfer, stakeholder engagement and capacity building",
    ),
    Topic(
        key="xr_assistants",
        label="AR/VR/XR assistants",
        icon=":material/view_in_ar:",
        query='("augmented reality" OR "virtual reality" OR "mixed reality" OR "extended reality") AND (assistant OR "virtual agent" OR "conversational agent" OR "AI assistant")',
        focus="intelligent assistants in immersive environments, use cases, user studies and enabling AI",
    ),
    Topic(
        key="iot_environment_monitoring",
        label="IoT and environment monitoring",
        icon=":material/sensors:",
        query='("internet of things" OR IoT OR "wireless sensor network" OR "edge computing") AND ("environmental monitoring" OR "environment monitoring" OR "smart environment")',
        focus="sensor networks and devices, connectivity (LoRaWAN, NB-IoT), edge/cloud processing, data quality and calibration, energy autonomy and real deployments",
        track_technologies=True,
    ),
    Topic(
        key="new_trends",
        label="New trends",
        icon=":material/trending_up:",
        query='("environmental monitoring" OR "remote sensing" OR "earth observation") AND ("foundation model" OR "large language model" OR "digital twin" OR "generative AI" OR "AI agent")',
        focus=(
            "emerging methods and paradigms (foundation models, LLMs, digital twins, agents) "
            "and how they could affect air quality, water quality, flood forecasting, "
            "mangrove monitoring, knowledge transfer, XR assistants and IoT-based "
            "environment monitoring"
        ),
    ),
]
