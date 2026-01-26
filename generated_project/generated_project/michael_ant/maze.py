from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from .stack import Position


@dataclass
class Maze:
    grid: List[List[str]]
    entry: Position

    @property
    def height(self) -> int:
        return len(self.grid)

    @property
    def width(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.height and 0 <= y < self.width

    def tile(self, x: int, y: int) -> str:
        return self.grid[x][y]

    def is_wall(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return True
        return self.tile(x, y) == "#"


def _split_mazes(lines: Sequence[str]) -> List[List[str]]:
    mazes: List[List[str]] = []
    current: List[str] = []
    for raw in lines:
        line = raw.rstrip("\n")
        if line.strip() == "":
            if current:
                mazes.append(current)
                current = []
            continue
        current.append(line)
    if current:
        mazes.append(current)
    return mazes


def load_first_maze(path: str) -> Maze:
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    mazes = _split_mazes(lines)
    if not mazes:
        raise ValueError("maze file contains no mazes")

    raw = mazes[0]
    width = max(len(r) for r in raw)
    grid: List[List[str]] = []
    entry: Optional[Position] = None

    for i, r in enumerate(raw):
        # pad with spaces to rectangular
        row = list(r.ljust(width, " "))
        for j, ch in enumerate(row):
            if ch == "E":
                entry = Position(i, j)
        grid.append(row)

    if entry is None:
        raise ValueError("first maze has no entry 'E'")

    return Maze(grid=grid, entry=entry)
