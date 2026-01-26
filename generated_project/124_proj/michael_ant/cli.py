from __future__ import annotations

import argparse

from . import config
from .brain import expand_rp, parse_brain_file
from .maze import load_first_maze
from .runner import run_program
from .stack_adt import Stack
from .va import VirtualAnt


def main() -> None:
    ap = argparse.ArgumentParser(description="Michael: The Curious Ant")
    ap.add_argument("maze_file", help="Path to maze file (first maze is loaded)")
    ap.add_argument("brain_file", help="Path to brain/action file")
    ap.add_argument("--out", default="performed_actions.txt", help="Output file for performed actions")
    ap.add_argument("--max-size", type=int, default=config.MAX_SIZE, help="MAX_SIZE for memory stack")
    ap.add_argument(
        "--max-steps",
        type=int,
        default=config.MAX_NUMBER_OF_STEPS,
        help="MAX_NUMBER_OF_STEPS",
    )
    args = ap.parse_args()

    maze = load_first_maze(args.maze_file)
    program = parse_brain_file(args.brain_file)
    program = expand_rp(program)

    memory = Stack(max_size=args.max_size)
    ant = VirtualAnt(maze=maze, memory=memory)

    result = run_program(ant, program, max_steps=args.max_steps, out_path=args.out)

    print("Final stats")
    print(f"  Books found:   {result.books}")
    print(f"  Puzzles solved:{result.puzzles}")
    print(f"  Points:        {result.points}")
    print(f"  Steps:         {result.steps}")


if __name__ == "__main__":
    main()
