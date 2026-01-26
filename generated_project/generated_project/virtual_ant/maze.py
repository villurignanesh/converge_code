from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from virtual_ant.constants import (
    BOOK,
    DEFAULT_PUZZLE_POINTS,
    ENTRY,
    PUZZLE_GENERIC,
    WALL,
)


@dataclass
class Maze:
    grid: List[List[str]]
    entry: Tuple[int, int]

    @property
    def rows(self) -> int:
        return len(self.grid)

    @property
    def cols(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.rows and 0 <= y < self.cols

    def is_wall(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return True
        return self.grid[x][y] == WALL

    def cell(self, x: int, y: int) -> str:
        return self.grid[x][y]

    def set_cell(self, x: int, y: int, ch: str) -> None:
        self.grid[x][y] = ch

    def puzzle_points(self, x: int, y: int) -> int:
        ch = self.cell(x, y)
        if ch.isdigit():
            return int(ch)
        if ch == PUZZLE_GENERIC:
            return DEFAULT_PUZZLE_POINTS
        return 0

    def is_book(self, x: int, y: int) -> bool:
        return self.cell(x, y) == BOOK

    def is_puzzle(self, x: int, y: int) -> bool:
        ch = self.cell(x, y)
        return ch == PUZZLE_GENERIC or ch.isdigit()


def _split_mazes(text: str) -> List[List[str]]:
    """Split file into mazes.

    Supports either:
      - blank-line separated mazes
      - or a single maze
    """
    lines = text.splitlines()
    mazes: List[List[str]] = []
    cur: List[str] = []
    for ln in lines:
        if ln.strip() == "":
            if cur:
                mazes.append(cur)
                cur = []
            continue
        cur.append(ln.rstrip("\n"))
    if cur:
        mazes.append(cur)
    return mazes


def load_first_maze(path: str) -> Maze:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    mazes = _split_mazes(text)
    if not mazes:
        raise ValueError("Maze file is empty")

    raw = mazes[0]
    width = max(len(r) for r in raw)
    grid = [list(r.ljust(width)) for r in raw]

    entry: Optional[Tuple[int, int]] = None
    for i in range(len(grid)):
        for j in range(len(grid[i])):
            if grid[i][j] == ENTRY:
                entry = (i, j)
                break
        if entry is not None:
            break

    if entry is None:
        # Fallback: first non-wall cell
        for i in range(len(grid)):
            for j in range(len(grid[i])):
                if grid[i][j] != WALL:
                    entry = (i, j)
                    break
            if entry is not None:
                break

    if entry is None:
        raise ValueError("No entry and no open cell found in maze")

    return Maze(grid=grid, entry=entry)
