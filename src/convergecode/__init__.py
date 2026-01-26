"""Minimal code-generation agent core.

This repo is pared down to generate Python code from project descriptions.
"""

from __future__ import annotations

from typing import Any, Protocol

__version__ = "0.1.0"


class Model(Protocol):
    cost: float
    n_calls: int

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict[str, str]: ...


class Environment(Protocol):
    def execute(self, command: str, *, cwd: str | None = None, timeout: int | None = None) -> dict[str, Any]: ...


__all__ = ["__version__", "Model", "Environment"]
