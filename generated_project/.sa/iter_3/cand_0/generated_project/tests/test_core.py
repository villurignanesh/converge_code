from __future__ import annotations

from pathlib import Path

from virtual_ant.brain import BrainProgram
from virtual_ant.maze import Maze
from virtual_ant.va import VirtualAnt


def test_stack_and_backtrack_no_crash():
    maze = Maze(grid=[list("E  "), list("###"), list("   ")])
    ant = VirtualAnt(maze=maze, max_steps=100, stack_size=2)

    ant.POP()        # empty
    ant.BACKTRACK()  # no last retrieved
    ant.PEEK()       # empty
    ant.BACKTRACK()  # still no-op

    ant.PUSH()
    ant.PEEK()
    ant.BACKTRACK()

    assert ant.steps > 0


def test_cw_and_jumps():
    maze = Maze(grid=[list("E   #")])
    ant = VirtualAnt(maze=maze, max_steps=100, stack_size=10)

    d = ant.CWR()
    assert d == 3
    ant.CJPI()
    assert (ant.x, ant.y) == (0, 1)

    d = ant.CWR()
    assert d == 2
    ant.BJPI()
    assert (ant.x, ant.y) == (0, 3)


def test_puzzle_requires_book():
    maze = Maze(grid=[list("E1B")])
    ant = VirtualAnt(maze=maze, max_steps=100, stack_size=10)

    ant.MOVE_R()  # onto puzzle '1' without book
    assert ant.points == 0

    ant.MOVE_R()  # onto book
    assert ant.books == 1

    ant.MOVE_L()  # back onto puzzle
    assert ant.points == 1
    assert ant.books == 0


def test_rp_repeats_next_n():
    maze = Maze(grid=[list("E   ")])
    ant = VirtualAnt(maze=maze, max_steps=100, stack_size=10)

    program = BrainProgram([
        # repeat next 2 actions (MOVE_R, MOVE_R) for 2 times => 4 moves
        # then MOVE_L
        # total net: +3
        # (RP is control-only in this python version)
        __import__("virtual_ant.brain").brain.Instruction("RP", (2, 2)),
        __import__("virtual_ant.brain").brain.Instruction("MOVE_R"),
        __import__("virtual_ant.brain").brain.Instruction("MOVE_R"),
        __import__("virtual_ant.brain").brain.Instruction("MOVE_L"),
    ])

    program.execute(ant)
    assert (ant.x, ant.y) == (0, 3)


def test_maze_loader_first_block(tmp_path: Path):
    p = tmp_path / "mazes.txt"
    p.write_text("\n\nE#\n #\n\nSECOND\n", encoding="utf-8")
    m = Maze.from_file_first_maze(p)
    assert m.h == 2
    assert m.w == 2
