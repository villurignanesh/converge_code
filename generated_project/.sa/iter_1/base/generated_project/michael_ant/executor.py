from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

from .brain import Action, expand_rp
from .va import VirtualAntADT


@dataclass
class RunResult:
    steps_performed: int
    books_collected: int
    puzzles_solved: int
    points: int


class ActionExecutor:
    def __init__(self, ant: VirtualAntADT, max_steps: int):
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.ant = ant
        self.max_steps = max_steps
        self.performed: List[str] = []
        self.steps = 0

    def _do(self, name: str) -> None:
        fn = getattr(self.ant, name, None)
        if fn is None or not callable(fn):
            raise ValueError(f"Unknown action: {name}")
        fn()

    def run(self, program: List[Action]) -> RunResult:
        flat = expand_rp(program)
        for act in flat:
            if self.steps >= self.max_steps:
                break
            self._do(act.name)
            self.performed.append(act.raw or act.name)
            self.steps += 1

        return RunResult(
            steps_performed=self.steps,
            books_collected=self.ant.books_collected,
            puzzles_solved=self.ant.puzzles_solved,
            points=self.ant.points,
        )
