from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .brain import Action, load_brain
from .maze import load_first_maze
from .va import Stats, VirtualAntADT


@dataclass(frozen=True)
class RunResult:
    books: int
    points: int
    steps: int


def _execute_action(ant: VirtualAntADT, action: Action, log: list[str]) -> None:
    op = action.op
    if op == "RP":
        # handled in main loop
        raise RuntimeError("RP must be handled by the interpreter")

    if not hasattr(ant, op):
        raise ValueError(f"Unknown action: {op}")

    getattr(ant, op)()
    log.append(op)


def run(*, maze_file: Path, brain_file: Path, output_file: Path) -> RunResult:
    maze = load_first_maze(maze_file)
    actions = load_brain(brain_file)
    ant = VirtualAntADT(maze)

    log: list[str] = []

    i = 0
    while i < len(actions) and ant.stats.steps < ant.max_steps:
        act = actions[i]
        if act.op != "RP":
            _execute_action(ant, act, log)
            i += 1
            continue

        n, t = act.args
        if n <= 0 or t <= 0:
            log.append(f"RP {n} {t}")
            i += 1
            continue

        block_start = i + 1
        block_end = min(len(actions), block_start + n)
        block = actions[block_start:block_end]

        # Reject nested RP explicitly for consistency
        if any(a.op == "RP" for a in block):
            raise ValueError("Nested RP is not supported")

        log.append(f"RP {n} {t}")

        for _ in range(t):
            for b in block:
                if ant.stats.steps >= ant.max_steps:
                    break
                _execute_action(ant, b, log)
            if ant.stats.steps >= ant.max_steps:
                break

        i = block_end

    output_file.write_text("\n".join(log) + ("\n" if log else ""), encoding="utf-8")
    s: Stats = ant.stats
    return RunResult(books=s.books, points=s.points, steps=s.steps)
