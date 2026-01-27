import os
from pathlib import Path

from virtual_ant import run


def test_run_smoke(tmp_path: Path):
    maze = tmp_path / "maze.txt"
    brain = tmp_path / "brain.txt"
    out = tmp_path / "out.txt"

    # Simple maze with entry, one book, one puzzle worth 5.
    # E at (0,0). Move right to book, then down to puzzle.
    maze.write_text(
        "E B\n"
        " 5#\n",
        encoding="utf-8",
    )

    brain.write_text(
        "MOVE_R\n"  # collect book
        "MOVE_F\n"  # go to puzzle and solve (consumes book)
        "MARK\n"
        "CWR\n"
        "BJPI\n"  # should be no-op due to wall/# or edge
        "RP 2 2\n"
        "MOVE_L\n"
        "MOVE_R\n",
        encoding="utf-8",
    )

    stats = run(str(maze), str(brain), str(out), max_steps=100, max_size=10)

    assert out.exists()
    content = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(content) > 0

    assert set(stats.keys()) == {"books", "points", "steps"}
    assert stats["points"] == 5
    assert stats["steps"] <= 100
