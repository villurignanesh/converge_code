from __future__ import annotations

import argparse

from michael_ant import MAX_NUMBER_OF_STEPS, MAX_SIZE, run


def main() -> None:
    p = argparse.ArgumentParser(description="Michael: The Curious Ant")
    p.add_argument("maze_file")
    p.add_argument("brain_file")
    p.add_argument("output_file", nargs="?", default="performed_actions.txt")
    p.add_argument("--max-size", type=int, default=MAX_SIZE)
    p.add_argument("--max-steps", type=int, default=MAX_NUMBER_OF_STEPS)
    args = p.parse_args()

    res = run(
        args.maze_file,
        args.brain_file,
        args.output_file,
        max_size=args.max_size,
        max_steps=args.max_steps,
    )
    print(f"books={res.books} points={res.points} steps={res.steps}")


if __name__ == "__main__":
    main()
