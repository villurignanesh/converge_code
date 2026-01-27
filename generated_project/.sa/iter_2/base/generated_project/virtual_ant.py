from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from michael_ant.brain import Action, parse_brain
from michael_ant.maze import Maze, load_first_maze
from michael_ant.stack import MemoryStack
from michael_ant.va import VirtualAnt


DEFAULT_MAX_SIZE = 64
DEFAULT_MAX_NUMBER_OF_STEPS = 10_000


@dataclass
class RunResult:
    books: int
    points: int
    steps: int


def _expand_rp(actions: List[Action]) -> List[Action]:
    """Expand RP n t with correct nesting.

    Semantics: RP n t repeats the next n actions for t times.
    The repeated block is taken from the *expanded* stream (so nesting works).
    """

    out: List[Action] = []
    i = 0
    while i < len(actions):
        a = actions[i]
        if a.name != "RP":
            out.append(a)
            i += 1
            continue
        n, t = a.args
        n = max(0, int(n))
        t = max(0, int(t))
        # Expand the following n actions first (recursively) to support nesting.
        block_raw = actions[i + 1 : i + 1 + n]
        block = _expand_rp(block_raw) if block_raw else []
        for _ in range(t):
            out.extend(block)
        i = i + 1 + n
    return out


def run(
    maze_file: str,
    brain_file: str,
    output_file: str,
    *,
    max_size: int = DEFAULT_MAX_SIZE,
    max_number_of_steps: int = DEFAULT_MAX_NUMBER_OF_STEPS,
) -> RunResult:
    maze: Maze = load_first_maze(maze_file)
    brain = parse_brain(brain_file)
    actions = _expand_rp(brain)

    ant = VirtualAnt(maze=maze, memory=MemoryStack(max_size=max_size))

    performed: List[str] = []

    def do(name: str) -> None:
        # Execute if exists; unknown actions are ignored but still logged.
        fn = getattr(ant, name, None)
        if callable(fn):
            fn()

    steps = 0
    for a in actions:
        if steps >= max_number_of_steps:
            break
        performed.append(a.name if a.name != "RP" else f"RP {a.args[0]} {a.args[1]}")
        do(a.name)
        steps += 1

    with open(output_file, "w", encoding="utf-8") as f:
        for line in performed:
            f.write(line + "\n")

    return RunResult(books=ant.books, points=ant.points, steps=steps)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Michael: The Curious Ant")
    p.add_argument("maze_file")
    p.add_argument("brain_file")
    p.add_argument("output_file")
    p.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE)
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_NUMBER_OF_STEPS)
    args = p.parse_args(argv)

    res = run(
        args.maze_file,
        args.brain_file,
        args.output_file,
        max_size=args.max_size,
        max_number_of_steps=args.max_steps,
    )
    print(f"books={res.books} points={res.points} steps={res.steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
