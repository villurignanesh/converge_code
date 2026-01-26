from __future__ import annotations

from pathlib import Path

from virtual_ant.brain import expand_rp, parse_brain_file
from virtual_ant.maze import load_first_maze
from virtual_ant.va import VirtualAnt


def test_expand_rp_simple():
    from virtual_ant.brain import Action

    actions = [Action("RP", (2, 3)), Action("MOVE_R"), Action("MOVE_L"), Action("MARK")]
    exp = expand_rp(actions)
    assert [a.name for a in exp] == [
        "MOVE_R",
        "MOVE_L",
        "MOVE_R",
        "MOVE_L",
        "MOVE_R",
        "MOVE_L",
        "MARK",
    ]


def test_maze_first_loaded(tmp_path: Path):
    maze_text = """#####\n#E  #\n#####\n\n#####\n#  E#\n#####\n"""
    mf = tmp_path / "mazes.txt"
    mf.write_text(maze_text)
    m = load_first_maze(str(mf))
    assert m.entry == (1, 1)


def test_cw_and_bjpi_no_crash(tmp_path: Path):
    maze_text = """#####\n#E  #\n#####\n"""
    mf = tmp_path / "m.txt"
    mf.write_text(maze_text)
    maze = load_first_maze(str(mf))
    ant = VirtualAnt(maze=maze, max_steps=50)

    ant.CWR()
    assert ant.itch.direction == "R"
    assert ant.itch.distance == 2
    ant.BJPI()
    assert (ant.x, ant.y) == (1, 3)

    ant.CWR()  # wall adjacent => 0
    assert ant.itch.distance == 0
    ant.BJPI()  # no move, itch cleared
    assert (ant.x, ant.y) == (1, 3)
    assert ant.itch.direction is None


def test_backtrack_no_prior_retrieval_noop(tmp_path: Path):
    maze_text = """#####\n#E  #\n#####\n"""
    mf = tmp_path / "m.txt"
    mf.write_text(maze_text)
    maze = load_first_maze(str(mf))
    ant = VirtualAnt(maze=maze, max_steps=10)
    ant.MOVE_R()
    ant.BACKTRACK()
    assert (ant.x, ant.y) == (1, 2)


def test_book_then_puzzle(tmp_path: Path):
    # B then puzzle '3'
    maze_text = """#######\n#E B3 #\n#######\n"""
    mf = tmp_path / "m.txt"
    mf.write_text(maze_text)
    maze = load_first_maze(str(mf))
    ant = VirtualAnt(maze=maze, max_steps=20)

    ant.MOVE_R()  # space
    ant.MOVE_R()  # book
    assert ant.books == 1
    ant.MOVE_R()  # puzzle 3, consumes book
    assert ant.books == 0
    assert ant.points == 3
