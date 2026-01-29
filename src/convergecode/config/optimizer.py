from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerConfig:
    sa_candidates_per_iter: int = 3
    greedy_candidates_per_iter: int = 0
    sa_temperature: float = 2.5
    sa_alpha: float = 0.85
    sa_min_temperature: float = 0.01


__all__ = ["OptimizerConfig"]
