from __future__ import annotations

from pathlib import Path

from virtual_ant import run


def test_run_creates_output_and_stats(tmp_path: Path):
    maze = tmp_path / "maze.txt"
    brain = tmp_path / "brain.txt"
    out = tmp_path / "out.txt"

    # Simple maze with entry, a book, and a puzzle digit.
    maze.write_text(
        """
#####
#E B#
#  3#
#####

#####
#E  #
#  P#
#####
""".strip()
        + "\n",
        encoding="utf-8",
    )

    # Move right twice to book, then down to puzzle.
    brain.write_text(
        """
MOVE_R
MOVE_R
MOVE_B
MOVE_B
""".strip()
        + "\n",
        encoding="utf-8",
    )

    stats = run(str(maze), str(brain), str(out), max_steps=100, max_size=10)
    assert out.exists()
    assert "MOVE_R" in out.read_text(encoding="utf-8")
    assert set(stats.keys()) == {"books", "points", "steps"}
    assert stats["steps"] <= 100


def test_rp_n0_or_t0_no_crash(tmp_path: Path):
    maze = tmp_path / "maze.txt"
    brain = tmp_path / "brain.txt"
    out = tmp_path / "out.txt"

    maze.write_text(
        """
###
#E#
###
""".strip()
        + "\n",
        encoding="utf-8",
    )

    brain.write_text(
        """
RP 0 10
RP 2 0
MOVE_F
MOVE_F
""".strip()
        + "\n",
        encoding="utf-8",
    )

    stats = run(str(maze), str(brain), str(out), max_steps=10, max_size=2)
    assert stats["steps"] <= 10


def test_bjpi_cjpi_without_itch_no_crash(tmp_path: Path):
    maze = tmp_path / "maze.txt"
    brain = tmp_path / "brain.txt"
    out = tmp_path / "out.txt"

    maze.write_text(
        """
#####
#E  #
#####
""".strip()
        + "\n",
        encoding="utf-8",
    )

    brain.write_text(
        """
BJPI
CJPI
""".strip()
        + "\n",
        encoding="utf-8",
    )

    stats = run(str(maze), str(brain), str(out), max_steps=10, max_size=2)
    assert stats["steps"] == 2


def test_backtrack_without_retrieval_no_crash(tmp_path: Path):
    maze = tmp_path / "maze.txt"
    brain = tmp_path / "brain.txt"
    out = tmp_path / "out.txt"

    maze.write_text(
        """
#####
#E  #
#####
""".strip()
        + "\n",
        encoding="utf-8",
    )

    brain.write_text(
        """
BACKTRACK
""".strip()
        + "\n",
        encoding="utf-8",
    )

    stats = run(str(maze), str(brain), str(out), max_steps=10, max_size=2)
    assert stats["steps"] == 1
