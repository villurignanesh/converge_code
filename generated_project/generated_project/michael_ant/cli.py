from __future__ import annotations

import argparse

from .brain import parse_brain_file
from .runner import run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="michael_ant")
    p.add_argument("maze_file")
    p.add_argument("brain_file")
    p.add_argument("--out", default="executed_actions.txt")
    p.add_argument("--max-size", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=2000)

    args = p.parse_args(argv)

    cmds = parse_brain_file(args.brain_file)

    with open(args.out, "w", encoding="utf-8") as f:
        result = run(
            args.maze_file,
            cmds,
            max_size=args.max_size,
            max_steps=args.max_steps,
            out=f,
        )

    print("Final stats:")
    print(f"  books_found:   {result.books_found}")
    print(f"  puzzles_solved:{result.puzzles_solved}")
    print(f"  points:       {result.points}")
    print(f"  steps:        {result.steps}")
    print(f"Executed actions written to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
