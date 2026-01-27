from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from virtual_ant.brain import execute_actions, expand_rp, parse_brain_file
from virtual_ant.maze import load_first_maze
from virtual_ant.va import VirtualAnt


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="virtual_ant",
        description="Michael: The Curious Ant - executes a brain action file in a maze",
    )
    p.add_argument("maze_file")
    p.add_argument("brain_file")
    p.add_argument("output_file", nargs="?", default="actions_output.txt")
    args = p.parse_args(argv)

    maze = load_first_maze(args.maze_file)
    ant = VirtualAnt(maze=maze)

    actions = parse_brain_file(args.brain_file)
    expanded = expand_rp(actions)
    log = execute_actions(ant, expanded)

    out_path = Path(args.output_file)
    out_path.write_text("\n".join(log) + ("\n" if log else ""), encoding="utf-8")

    stats = ant.snapshot_stats()
    print(f"books: {stats['books']}")
    print(f"points: {stats['points']}")
    print(f"steps: {stats['steps']}")
    return 0
