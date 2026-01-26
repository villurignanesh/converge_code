from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TraceWriter:
    """Writes structured JSONL traces of agent execution.

    Notes:
    - Does not log secrets unless you explicitly pass them in payloads.
    - One file per run, one JSON object per event (JSONL).
    """

    trace_dir: Path
    run_id: str | None = None

    def __post_init__(self) -> None:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        if not self.run_id:
            self.run_id = time.strftime("%Y%m%d-%H%M%S")
        self.path = self.trace_dir / f"trace_{self.run_id}.jsonl"

    def write(self, event: str, payload: dict[str, Any]) -> None:
        record = {"ts": time.time(), "event": event, **payload}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


__all__ = ["TraceWriter"]

