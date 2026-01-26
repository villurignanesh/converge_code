from __future__ import annotations

from .brain import load_actions
from .constants import MAX_SIZE
from .interpreter import BrainInterpreter
from .maze import load_first_maze
from .stack_adt import Stack
from .va_adt import VirtualAnt


def run(maze_file: str, brain_file: str, output_file: str = "actions_output.txt") -> dict:
    maze = load_first_maze(maze_file)
    memory = Stack(MAX_SIZE)
    ant = VirtualAnt(maze=maze, memory=memory)

    actions = load_actions(brain_file)
    interp = BrainInterpreter(ant)
    result = interp.execute(actions)

    with open(output_file, "w", encoding="utf-8") as f:
        for a in result.executed:
            f.write(a + "\n")

    return {
        "books": ant.books,
        "points": ant.points,
        "steps": result.steps,
    }
