from __future__ import annotations

import argparse
from pathlib import Path

from .brain import interpret, parse_brain
from .maze import load_first_maze
from .va import VirtualAnt


DEFAULT_MAX_SIZE = 64
DEFAULT_MAX_STEPS = 5000


def main() -> int:
    ap = argparse.ArgumentParser(description="Michael: The Curious Ant")
    ap.add_argument("maze_file", help="Path to maze file (first maze is loaded)")
    ap.add_argument("brain_file", help="Path to brain/action file")
    ap.add_argument("-o", "--output", default="actions_out.txt", help="Output action log file")
    ap.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE, help="MAX_SIZE for memory stack")
    ap.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="MAX_NUMBER_OF_STEPS hard limit",
    )
    args = ap.parse_args()

    maze = load_first_maze(args.maze_file)
    va = VirtualAnt(maze=maze, max_size=args.max_size, max_steps=args.max_steps)

    tokens = parse_brain(args.brain_file)
    log = interpret(va, tokens)

    out_path = Path(args.output)
    out_path.write_text("\n".join(log) + ("\n" if log else ""), encoding="utf-8")

    st = va.stats()
    print("Final stats:")
    print(f"  Books found:      {st['books_found']}")
    print(f"  Books available:  {st['books_available']}")
    print(f"  Puzzles solved:   {st['puzzles_solved']}")
    print(f"  Total points:     {st['points']}")
    print(f"  Steps performed:  {st['steps']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
