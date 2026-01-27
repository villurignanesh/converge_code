from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .brain import Brain, Token
from .constants import MAX_NUMBER_OF_STEPS, MAX_SIZE
from .maze import Maze
from .stack import Stack
from .va import VirtualAnt


@dataclass
class RunResult:
    books: int
    points: int
    steps: int


def run(
    maze_file: str,
    brain_file: str,
    output_file: str = "performed_actions.txt",
    *,
    max_size: int = MAX_SIZE,
    max_steps: int = MAX_NUMBER_OF_STEPS,
) -> RunResult:
    maze = Maze.from_file(maze_file)
    brain = Brain.from_file(brain_file)
    tokens = brain.expanded()

    ant = VirtualAnt(maze=maze, memory=Stack(max_size=max_size), max_steps=max_steps)

    performed: List[str] = []

    i = 0
    while ant.steps < max_steps and i < len(tokens):
        op, args = tokens[i]
        i += 1

        # RP should not appear after expansion, but tolerate it.
        if op == "RP":
            continue

        # Execute action if exists
        fn = getattr(ant, op, None)
        if fn is None:
            # unknown action: count as a step but record it
            performed.append(f"UNKNOWN {op} {' '.join(map(str, args))}".strip())
            ant.steps += 1
            continue

        # call with args if any (currently none of the required actions take args)
        try:
            fn(*args)
        except TypeError:
            fn()

        performed.append(op if not args else f"{op} {' '.join(map(str, args))}")
        ant.steps += 1

    with open(output_file, "w", encoding="utf-8") as f:
        for a in performed:
            f.write(a + "\n")
        f.write(f"# FINAL books={ant.books} points={ant.points} steps={ant.steps}\n")

    return RunResult(books=ant.books, points=ant.points, steps=ant.steps)
