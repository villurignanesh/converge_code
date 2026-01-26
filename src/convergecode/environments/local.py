from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LocalEnvironmentConfig:
    cwd: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout: int = 30


class LocalEnvironment:
    """Executes bash commands directly on the local machine (stateless; one subprocess per action)."""

    def __init__(self, **kwargs: Any) -> None:
        self.config = LocalEnvironmentConfig(**kwargs)

    def execute(self, command: str, *, cwd: str | None = None, timeout: int | None = None) -> dict[str, Any]:
        resolved_cwd = Path(cwd) if cwd else (self.config.cwd or Path.cwd())
        result = subprocess.run(
            command,
            shell=True,
            text=True,
            cwd=str(resolved_cwd),
            env=os.environ | self.config.env,
            timeout=timeout or self.config.timeout,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return {"output": result.stdout, "returncode": result.returncode}
