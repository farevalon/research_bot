"""ECharts options for the topic analysis charts (rendered with st.echarts_chart)."""

from collections import Counter
from collections.abc import Mapping

import pandas as pd

from research_bot.agent import TopicAnalysis
from research_bot.openalex import Paper


def _radar(name: str, values: Mapping[str, float], max_value: float) -> dict:
    """Radar (spider web) chart. Radar series don't read `dataset`, so use series.data."""
    return {
        "tooltip": {},
        "radar": {
            "indicator": [{"name": label, "max": max_value} for label in values],
            "radius": "62%",
            "axisName": {"overflow": "break", "width": 90},
        },
        "series": [
            {
                "type": "radar",
                "name": name,
                "areaStyle": {"opacity": 0.25},
                "data": [{"name": name, "value": list(values.values())}],
            }
        ],
    }


def themes_radar(analysis: TopicAnalysis) -> dict:
    counts = analysis.theme_counts()
    return _radar("Papers per theme", dict(counts), max([1, *counts.values()]))


def trends_radar(analysis: TopicAnalysis) -> dict:
    momentum = {t.trend: max(0, min(10, t.momentum)) for t in analysis.trends}
    return _radar("Trend momentum (0-10)", momentum, 10)


def methods_bar(analysis: TopicAnalysis) -> tuple[dict, int]:
    counts: Counter[str] = analysis.method_counts()
    df = pd.DataFrame(
        sorted(counts.items(), key=lambda kv: kv[1]), columns=["method", "papers"]
    )
    option = {
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": df},
        "grid": {"containLabel": True, "left": 8, "right": 24},
        "xAxis": {"type": "value", "minInterval": 1, "name": "Papers"},
        "yAxis": {"type": "category"},
        "series": [{"type": "bar", "encode": {"y": "method", "x": "papers"}}],
    }
    return option, 60 + 30 * len(df)


def publications_by_month(papers: list[Paper]) -> dict:
    df = pd.DataFrame({"month": [p.published[:7] for p in papers], "publisher": [p.publisher for p in papers]})
    wide = (
        df.groupby(["month", "publisher"]).size().unstack(fill_value=0).sort_index().reset_index()
    )
    return {
        "legend": {},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": wide},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "minInterval": 1, "name": "Papers"},
        "series": [
            {"type": "bar", "stack": "total", "name": col, "encode": {"x": "month", "y": col}}
            for col in wide.columns[1:]
        ],
    }


# --- Technology tab -----------------------------------------------------------


def tech_maturity_momentum(rows: list[dict]) -> dict:
    """Scatter of maturity vs momentum, one labeled point per item."""
    return tech_scatter(rows, "Maturity", "Momentum")


def tech_scatter(rows: list[dict], x: str, y: str) -> dict:
    """Scatter of two 0-10 scores, one labeled point per item."""
    df = pd.DataFrame(rows)[[x, y, "Name", "Category"]]
    return {
        "tooltip": {},
        "dataset": {"source": df},
        "grid": {"containLabel": True, "right": 24, "top": 24},
        "xAxis": {"type": "value", "name": x, "min": 0, "max": 10},
        "yAxis": {"type": "value", "name": y, "min": 0, "max": 10},
        "series": [
            {
                "type": "scatter",
                "symbolSize": 14,
                "encode": {"x": x, "y": y, "tooltip": ["Name", "Category", x, y]},
                "label": {"show": True, "formatter": "{@Name}", "position": "right", "fontSize": 11},
                "labelLayout": {"hideOverlap": True},
            }
        ],
    }


def tech_momentum_radar(rows: list[dict], top: int = 8) -> dict:
    best = sorted(rows, key=lambda r: -r["Momentum"])[:top]
    return _radar("Momentum (0-10)", {r["Name"]: r["Momentum"] for r in best}, 10)


def _count_bar(counts: Counter[str], label: str) -> tuple[dict, int]:
    df = pd.DataFrame(sorted(counts.items(), key=lambda kv: kv[1]), columns=[label, "count"])
    option = {
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": df},
        "grid": {"containLabel": True, "left": 8, "right": 24},
        "xAxis": {"type": "value", "minInterval": 1},
        "yAxis": {"type": "category"},
        "series": [{"type": "bar", "encode": {"y": label, "x": "count"}}],
    }
    return option, 60 + 30 * len(df)


def tech_categories_bar(rows: list[dict]) -> tuple[dict, int]:
    return _count_bar(Counter(r["Category"] for r in rows), "category")


def tech_column_bar(rows: list[dict], column: str) -> tuple[dict, int]:
    """Number of items per value of a column (e.g. Stage, Adoption)."""
    return _count_bar(Counter(r[column] for r in rows), column.lower())


def sources_by_domain_bar(sources: list[dict[str, str]]) -> tuple[dict, int]:
    return _count_bar(Counter(s["domain"] for s in sources), "domain")


# --- Shared ---------------------------------------------------------------------


def application_domains_bar(counts: Counter[str]) -> tuple[dict, int]:
    """Horizontal bar of items (papers or tools) per use case / application domain."""
    return _count_bar(counts, "application domain")


def technologies_bar(counts: Counter[str]) -> tuple[dict, int]:
    """Horizontal bar of papers per sensor / technology."""
    return _count_bar(counts, "sensor / technology")


def research_groups_bar(groups: list) -> tuple[dict, int]:
    """Papers of this run per recurring research group (top 12)."""
    top = groups[:12]
    return _count_bar(Counter({g.label: len(g.paper_ids) for g in top}), "research group")
