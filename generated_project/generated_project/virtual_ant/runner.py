from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .brain import Action, parse_brain_file
from .maze import load_first_maze
from .stack_adt import Stack
from .va import VirtualAnt


def _expand_rp(actions: List[Action]) -> List[Action]:
    """Expands RP n t into a flat list.

    Semantics: RP n t repeats the next n actions for t times.
    If n or t is 0 => no repeated actions.
    If RP appears near end and fewer than n actions remain, repeats what exists.

    Nested RP is supported because expansion is done iteratively on the resulting list.
    """
    out: List[Action] = []
    i = 0
    while i < len(actions):
        a = actions[i]
        if a.op != "RP":
            out.append(a)
            i += 1
            continue
        n, t = a.args
        n = max(0, n)
        t = max(0, t)
        block = actions[i + 1 : i + 1 + n]
        for _ in range(t):
            out.extend(block)
        i = i + 1 + n
    # If there are still RP in output (from nested blocks), expand again until stable.
    if any(a.op == "RP" for a in out):
        return _expand_rp(out)
    return out


def run(
    maze_path: str,
    brain_path: str,
    output_path: str,
    max_steps: int,
    max_size: int,
) -> Dict[str, int]:
    maze = load_first_maze(maze_path)
    actions = parse_brain_file(brain_path)
    flat = _expand_rp(actions)

    ant = VirtualAnt(
        maze=maze,
        memory=Stack(max_size=max_size),
        max_steps=max_steps,
        x=maze.entry[0],
        y=maze.entry[1],
    )

    executed: List[str] = []
    for a in flat:
        if ant.steps >= ant.max_steps:
            break
        ant.execute(a.op)
        executed.append(a.op if a.op != "RP" else f"RP {a.args[0]} {a.args[1]}")

    with open(output_path, "w", encoding="utf-8") as f:
        for op in executed:
            f.write(op + "\n")

    return {"books": ant.books, "points": ant.points, "steps": ant.steps}
