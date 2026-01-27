from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Maze:
    grid: List[List[str]]

    @property
    def height(self) -> int:
        return len(self.grid)

    @property
    def width(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.height and 0 <= y < self.width

    def cell(self, x: int, y: int) -> str:
        return self.grid[x][y]

    def set_cell(self, x: int, y: int, ch: str) -> None:
        self.grid[x][y] = ch

    def is_wall(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return True
        return self.cell(x, y) == "#"

    def find_entry(self) -> Tuple[int, int]:
        # Prefer explicit entry marker 'E'
        for i in range(self.height):
            for j in range(self.width):
                if self.grid[i][j] == "E":
                    return (i, j)
        # Otherwise, first non-wall on border
        for j in range(self.width):
            if self.grid and self.grid[0][j] != "#":
                return (0, j)
            if self.grid and self.grid[self.height - 1][j] != "#":
                return (self.height - 1, j)
        for i in range(self.height):
            if self.grid[i][0] != "#":
                return (i, 0)
            if self.grid[i][self.width - 1] != "#":
                return (i, self.width - 1)
        raise ValueError("No entry found in maze")


def load_first_maze(path: str) -> Maze:
    """Load the first maze from a file.

    Supported formats:
    - A single maze as ASCII grid.
    - Multiple mazes separated by one or more blank lines; loads the first block.

    Characters:
      '#': wall
      'E': entry (optional)
      'B': book
      digits '0'-'9': puzzle worth that many points
      other chars treated as open space
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]

    # Take first non-empty block
    block: List[str] = []
    in_block = False
    for ln in lines:
        if ln.strip() == "":
            if in_block:
                break
            continue
        in_block = True
        block.append(ln)

    if not block:
        raise ValueError("Maze file is empty or contains no maze")

    width = max(len(r) for r in block)
    grid: List[List[str]] = []
    for r in block:
        row = list(r.ljust(width))
        # Treat missing/space as open
        grid.append([c if c != "" else " " for c in row])

    return Maze(grid=grid)
