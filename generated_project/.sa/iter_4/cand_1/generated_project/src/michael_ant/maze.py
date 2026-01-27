from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


Position = Tuple[int, int]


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

    def find_entry(self) -> Optional[Position]:
        """Entry is the first 'E' found; if none, first open '.' on border."""
        for i in range(self.height):
            for j in range(self.width):
                if self.grid[i][j] == "E":
                    return (i, j)
        # fallback: any '.' on border
        for j in range(self.width):
            if self.grid and self.grid[0][j] == ".":
                return (0, j)
            if self.grid and self.grid[self.height - 1][j] == ".":
                return (self.height - 1, j)
        for i in range(self.height):
            if self.grid[i][0] == ".":
                return (i, 0)
            if self.grid[i][self.width - 1] == ".":
                return (i, self.width - 1)
        return None


def _parse_mazes(text: str) -> List[Maze]:
    """Parses one or more mazes separated by blank lines.

    Supported characters:
      # wall
      . corridor
      E entry
      B book
      P puzzle (worth 1 point by default)
      0-9 puzzle with that many points
    """
    lines = [ln.rstrip("\n") for ln in text.splitlines()]
    mazes: List[List[str]] = []
    cur: List[str] = []
    for ln in lines:
        if ln.strip() == "":
            if cur:
                mazes.append(cur)
                cur = []
            continue
        cur.append(ln)
    if cur:
        mazes.append(cur)

    out: List[Maze] = []
    for m in mazes:
        width = max(len(r) for r in m)
        grid = [list(r.ljust(width, "#")) for r in m]
        out.append(Maze(grid=grid))
    return out


def load_first_maze(path: str) -> Maze:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    mazes = _parse_mazes(text)
    if not mazes:
        raise ValueError("No maze found in file")
    return mazes[0]
