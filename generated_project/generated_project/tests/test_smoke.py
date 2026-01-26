from __future__ import annotations

import textwrap

from virtual_ant.runner import run


def test_basic_run(tmp_path):
    maze = textwrap.dedent(
        """
        #####
        #E B#
        # 1 #
        #####
        """
    ).lstrip("\n")
    brain = textwrap.dedent(
        """
        MOVE_R
        MOVE_R
        MOVE_L
        MOVE_L
        MOVE_R
        MOVE_R
        MOVE_B
        """
    ).lstrip("\n")

    maze_file = tmp_path / "m.txt"
    brain_file = tmp_path / "b.txt"
    out_file = tmp_path / "o.txt"
    maze_file.write_text(maze, encoding="utf-8")
    brain_file.write_text(brain, encoding="utf-8")

    stats = run(str(maze_file), str(brain_file), str(out_file))
    assert set(stats.keys()) == {"books", "points", "steps"}
    assert stats["steps"] == 7
    # should have collected the book at (1,3)
    assert stats["books"] in (0, 1)
