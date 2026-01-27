from __future__ import annotations

import argparse
from typing import List

from .brain import Instruction, parse_brain_file
from .maze import load_first_maze
from .va import VirtualAnt


DEFAULT_MAX_SIZE = 64
DEFAULT_MAX_NUMBER_OF_STEPS = 10_000


def expand_rp(program: List[Instruction]) -> List[Instruction]:
    """Expand RP n t by repeating the next n instructions t times.

    RP itself is not included in the expanded stream.
    Nested RP is supported by expanding in a single left-to-right pass.
    """
    out: List[Instruction] = []
    i = 0
    while i < len(program):
        ins = program[i]
        if ins.op != "RP":
            out.append(ins)
            i += 1
            continue
        n, t = ins.args
        block = program[i + 1 : i + 1 + n]
        for _ in range(t):
            out.extend(block)
        i = i + 1 + n
    return out


def run(maze_path: str, brain_path: str, out_path: str, max_size: int, max_steps: int) -> int:
    maze = load_first_maze(maze_path)
    program = parse_brain_file(brain_path)
    program = expand_rp(program)

    ant = VirtualAnt(maze=maze, max_stack_size=max_size, max_steps=max_steps)

    with open(out_path, "w", encoding="utf-8") as out:
        for ins in program:
            if ant.stats.steps >= ant.max_steps:
                break
            # Execute
            getattr(ant, ins.op)()
            out.write(ins.op + "\n")

        out.write("---\n")
        out.write(f"books={ant.stats.books}\n")
        out.write(f"points={ant.stats.points}\n")
        out.write(f"steps={ant.stats.steps}\n")

    print(f"books={ant.stats.books} points={ant.stats.points} steps={ant.stats.steps}")
    return 0


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Michael: The Curious Ant")
    p.add_argument("maze_file", help="Path to maze file (first maze is loaded)")
    p.add_argument("brain_file", help="Path to brain/action file")
    p.add_argument("--out", default="actions_output.txt", help="Output file for executed actions")
    p.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE, help="MAX_SIZE for memory stack")
    p.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_NUMBER_OF_STEPS,
        help="MAX_NUMBER_OF_STEPS limit",
    )
    args = p.parse_args(argv)
    return run(args.maze_file, args.brain_file, args.out, args.max_size, args.max_steps)


if __name__ == "__main__":
    raise SystemExit(main())
