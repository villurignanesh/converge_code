from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .brain import Instruction
from .va import VirtualAnt


@dataclass
class RunResult:
    performed_actions: List[str]
    steps: int
    books: int
    puzzles: int
    points: int


def run_program(
    ant: VirtualAnt,
    program: Sequence[Instruction],
    max_steps: int,
    out_path: Optional[str] = None,
) -> RunResult:
    performed: List[str] = []

    for ins in program:
        if ant.stats.steps >= max_steps:
            break

        ant.execute(ins.op)
        ant.stats.steps += 1
        performed.append(ins.raw)

    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as f:
            for line in performed:
                f.write(line + "\n")

    return RunResult(
        performed_actions=performed,
        steps=ant.stats.steps,
        books=ant.stats.books_collected,
        puzzles=ant.stats.puzzles_solved,
        points=ant.stats.points,
    )
