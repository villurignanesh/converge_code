from __future__ import annotations

from dataclasses import asdict
from typing import List

from .va import Stats


def write_executed_actions(path: str, executed: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for op in executed:
            f.write(op + "\n")


def format_stats(stats: Stats) -> str:
    return (
        f"books={stats.books_found} "
        f"puzzles={stats.puzzles_solved} "
        f"points={stats.points} "
        f"steps={stats.steps}"
    )
