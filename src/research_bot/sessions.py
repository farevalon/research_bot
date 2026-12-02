"""Save and restore app sessions (agent results and usage) as local files."""

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

from research_bot.paths import DATA_DIR

SESSIONS_DIR = DATA_DIR / "sessions"
RESULT_PREFIXES = ("result_", "tech_result_", "emerging_result_")
EXTRA_KEYS = ("usage_log",)


def session_payload(state: Any) -> dict[str, Any]:
    """The part of Streamlit session state worth saving."""
    return {
        key: state[key]
        for key in list(state.keys())
        if isinstance(key, str) and (key.startswith(RESULT_PREFIXES) or key in EXTRA_KEYS)
    }


def save_session(payload: dict[str, Any]) -> Path:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = SESSIONS_DIR / f"session-{datetime.now():%Y%m%d-%H%M%S}.pkl"
    with path.open("wb") as fh:
        pickle.dump(payload, fh)
    return path


def list_sessions() -> list[Path]:
    if not SESSIONS_DIR.exists():
        return []
    return sorted(SESSIONS_DIR.glob("session-*.pkl"), reverse=True)


def load_session(path: Path) -> dict[str, Any]:
    # Only load files this app wrote into its own data folder (pickle runs code).
    if path.resolve().parent != SESSIONS_DIR.resolve():
        raise ValueError("Sessions can only be loaded from the app's data/sessions folder.")
    with path.open("rb") as fh:
        return pickle.load(fh)
