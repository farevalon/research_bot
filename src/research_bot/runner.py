"""Run several agent workflows concurrently and stream their progress."""

import queue
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

# A job yields (node name, accumulated state) after each workflow step.
Job = Callable[[], Iterator[tuple[str, dict[str, Any]]]]


@dataclass(frozen=True)
class RunEvent:
    """Progress for one job: kind is "step", "done" or "error"."""

    job_key: str
    kind: str
    node: str = ""
    state: dict[str, Any] | None = None
    error: str = ""


def run_parallel(jobs: dict[str, Job], max_workers: int) -> Iterator[RunEvent]:
    """Run `jobs` in a thread pool; yield their events in the calling thread.

    Worker threads only put events on a queue, so the caller (e.g. a Streamlit
    script) can safely render progress as events arrive.
    """
    events: queue.Queue[RunEvent] = queue.Queue()

    def work(key: str, job: Job) -> None:
        state: dict[str, Any] = {}
        try:
            for node, state in job():
                events.put(RunEvent(key, "step", node, dict(state)))
            events.put(RunEvent(key, "done", state=dict(state)))
        except Exception as exc:
            events.put(RunEvent(key, "error", error=f"{type(exc).__name__}: {exc}"))

    if not jobs:
        return
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for key, job in jobs.items():
            pool.submit(work, key, job)
        remaining = len(jobs)
        while remaining:
            event = events.get()
            if event.kind != "step":
                remaining -= 1
            yield event
