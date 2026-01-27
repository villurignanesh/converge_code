from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


Position = Tuple[int, int]


@dataclass
class Maze:
    """Grid maze.

    Supported cell types (minimal, test-friendly):
      - '#': wall
      - ' ' or '.': empty corridor
      - 'E': entry (single)
      - 'B': book
      - digits '1'..'9': puzzle worth that many points

    Pheromone marks are tracked separately from the base grid.
    """

    grid: List[List[str]]

    def __post_init__(self) -> None:
        if not self.grid or not self.grid[0]:
            raise ValueError("Maze grid cannot be empty")
        w = len(self.grid[0])
        for r in self.grid:
            if len(r) != w:
                raise ValueError("Maze grid must be rectangular")
        self.height = len(self.grid)
        self.width = w
        self._pheromone = [[False for _ in range(self.width)] for _ in range(self.height)]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.height and 0 <= y < self.width

    def is_wall(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return True
        return self.grid[x][y] == "#"

    def cell(self, x: int, y: int) -> str:
        if not self.in_bounds(x, y):
            return "#"
        return self.grid[x][y]

    def set_cell(self, x: int, y: int, ch: str) -> None:
        if not self.in_bounds(x, y):
            return
        self.grid[x][y] = ch

    def mark_pheromone(self, x: int, y: int) -> None:
        if self.in_bounds(x, y) and not self.is_wall(x, y):
            self._pheromone[x][y] = True

    def has_pheromone(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return False
        return self._pheromone[x][y]

    def find_entry(self) -> Position:
        entry: Optional[Position] = None
        for i in range(self.height):
            for j in range(self.width):
                if self.grid[i][j] == "E":
                    if entry is not None:
                        raise ValueError("Maze must have a single entry")
                    entry = (i, j)
        if entry is None:
            raise ValueError("Maze must have an entry 'E'")
        return entry


def _split_mazes(text: str) -> List[List[str]]:
    # Mazes separated by one or more blank lines.
    blocks: List[List[str]] = []
    cur: List[str] = []
    for line in text.splitlines():
        if line.strip() == "":
            if cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append(line.rstrip("\n"))
    if cur:
        blocks.append(cur)
    return blocks


def load_first_maze(path: str) -> Maze:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    blocks = _split_mazes(text)
    if not blocks:
        raise ValueError("No maze found in file")
    lines = blocks[0]
    width = max(len(l) for l in lines)
    grid = [list(l.ljust(width)) for l in lines]
    return Maze(grid=grid)
