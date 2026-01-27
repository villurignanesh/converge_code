from __future__ import annotations

import argparse

from .brain import parse_brain_file
from .executor import ActionExecutor
from .maze import load_first_maze
from .va import VirtualAntADT


DEFAULT_MAX_SIZE = 128
DEFAULT_MAX_STEPS = 10000


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Michael: The Curious Ant")
    p.add_argument("maze_file", help="Path to maze file (first maze is loaded)")
    p.add_argument("brain_file", help="Path to brain/action file")
    p.add_argument("-o", "--output", default="performed_actions.txt", help="Output file for performed actions")
    p.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE, help="MAX_SIZE (stack capacity)")
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="MAX_NUMBER_OF_STEPS")

    args = p.parse_args(argv)

    maze = load_first_maze(args.maze_file)
    program = parse_brain_file(args.brain_file)

    ant = VirtualAntADT(maze=maze, max_stack_size=args.max_size)
    ex = ActionExecutor(ant=ant, max_steps=args.max_steps)
    result = ex.run(program)

    with open(args.output, "w", encoding="utf-8") as f:
        for line in ex.performed:
            f.write(line + "\n")

    print("Final stats:")
    print(f"  Books collected: {result.books_collected}")
    print(f"  Puzzles solved:  {result.puzzles_solved}")
    print(f"  Points:          {result.points}")
    print(f"  Steps performed: {result.steps_performed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
