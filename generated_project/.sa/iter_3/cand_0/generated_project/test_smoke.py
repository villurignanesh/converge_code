import os
from virtual_ant import run


def test_run_smoke(tmp_path):
    maze = tmp_path / "maze.txt"
    brain = tmp_path / "brain.txt"
    out = tmp_path / "out.txt"

    # Simple maze with entry, a book, and a puzzle worth 5.
    maze.write_text(
        """
#####
#E B#
# 5 #
#####

#####
#E  #
#####
""".lstrip(),
        encoding="utf-8",
    )

    # Move right to book, then down to puzzle.
    brain.write_text(
        """
MOVE_R
MOVE_R
MOVE_D  # unknown token ignored
MOVE_F
""".lstrip(),
        encoding="utf-8",
    )

    stats = run(str(maze), str(brain), str(out), max_steps=100, max_size=10)
    assert out.exists()
    assert stats["books"] == 1
    assert stats["points"] == 5
    assert stats["steps"] <= 100
