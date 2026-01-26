from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, TextIO

from .brain import Command, expand_rp
from .maze import load_first_maze
from .va import VirtualAnt
from .stack import StackEmptyError, StackFullError


@dataclass
class RunResult:
    steps: int
    books_found: int
    puzzles_solved: int
    points: int


SUPPORTED_OPS = {
    "MARK",
    "MOVE_F",
    "MOVE_B",
    "MOVE_L",
    "MOVE_R",
    "CWL",
    "CWR",
    "CWF",
    "CWB",
    "PUSH",
    "POP",
    "PEEK",
    "CLEAR",
    "BJPI",
    "CJPI",
    "BACKTRACK",
    "RP",  # only pre-expansion
}


def run(
    maze_path: str,
    brain_commands: Sequence[Command],
    *,
    max_size: int,
    max_steps: int,
    out: Optional[TextIO] = None,
) -> RunResult:
    maze = load_first_maze(maze_path)
    ant = VirtualAnt(maze, max_stack_size=max_size)

    expanded = expand_rp(brain_commands)

    steps = 0
    for cmd in expanded:
        if steps >= max_steps:
            break

        op = cmd.op
        if op not in SUPPORTED_OPS or op == "RP":
            raise ValueError(f"Unsupported op in expanded stream: {op}")

        if out is not None:
            out.write(op + "\n")

        # Each executed command counts as 1 step.
        steps += 1

        try:
            getattr(ant, op)()
        except StackFullError:
            # deterministic: ignore PUSH when full
            pass
        except StackEmptyError:
            # deterministic: ignore POP/PEEK when empty
            ant.last_retrieved = None

    s = ant.stats()
    return RunResult(
        steps=steps,
        books_found=s["books_found"],
        puzzles_solved=s["puzzles_solved"],
        points=s["points"],
    )
