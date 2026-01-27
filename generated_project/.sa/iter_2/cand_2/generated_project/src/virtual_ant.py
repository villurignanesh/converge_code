from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from michael_ant.brain import Action, parse_brain
from michael_ant.maze import load_first_maze
from michael_ant.stack import MemoryStack
from michael_ant.va import VirtualAnt


DEFAULT_MAX_SIZE = 64
DEFAULT_MAX_NUMBER_OF_STEPS = 10_000


def _expand_rp(actions: List[Action]) -> List[Action]:
    """Expands RP n t into a flat list.

    Semantics: RP n t repeats the next n actions for t times.
    RP itself is not included in the output.

    Nesting: supported by expanding from left to right; if the repeated block contains RP,
    it will be expanded as part of the repeated content.
    """
    out: List[Action] = []
    i = 0
    while i < len(actions):
        a = actions[i]
        if a.op != "RP":
            out.append(a)
            i += 1
            continue
        n = int(a.n or 0)
        t = int(a.t or 0)
        block = actions[i + 1 : i + 1 + max(n, 0)]
        # Expand the block itself (to support nested RP inside the block)
        expanded_block = _expand_rp(block) if block else []
        for _ in range(max(t, 0)):
            out.extend(expanded_block)
        i = i + 1 + max(n, 0)
    return out


@dataclass
class RunResult:
    books: int
    points: int
    steps: int
    performed_actions: List[str]


def run(
    maze_file: str,
    brain_file: str,
    output_file: str,
    *,
    max_size: int = DEFAULT_MAX_SIZE,
    max_number_of_steps: int = DEFAULT_MAX_NUMBER_OF_STEPS,
) -> RunResult:
    maze = load_first_maze(maze_file)
    actions = parse_brain(brain_file)
    flat = _expand_rp(actions)

    ant = VirtualAnt(maze=maze, memory=MemoryStack(max_size=max_size), max_steps=max_number_of_steps)

    performed: List[str] = []
    steps = 0
    for a in flat:
        if steps >= max_number_of_steps:
            break
        ant.execute(a.op)
        performed.append(a.op)
        steps += 1

    with open(output_file, "w", encoding="utf-8") as f:
        for op in performed:
            f.write(op + "\n")

    return RunResult(books=ant.books, points=ant.points, steps=steps, performed_actions=performed)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser()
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
