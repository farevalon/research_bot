"""Where the app keeps its local data (vector database, saved sessions)."""

import os
from pathlib import Path

# RESEARCH_BOT_DATA_DIR overrides the default <repo>/data, e.g. a mounted
# volume in Docker.
DATA_DIR = Path(
    os.getenv("RESEARCH_BOT_DATA_DIR") or Path(__file__).resolve().parents[2] / "data"
).resolve()
