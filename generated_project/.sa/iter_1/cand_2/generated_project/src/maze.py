from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


Position = Tuple[int, int]


WALL = "#"
ENTRY = "E"
BOOK = "B"
PHEROMONE = "."


def is_puzzle(ch: str) -> bool:
    return len(ch) == 1 and ch.isdigit() and ch != "0"


@dataclass
class Maze:
    grid: List[List[str]]
    entry: Position

    @property
    def rows(self) -> int:
        return len(self.grid)

    @property
    def cols(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.rows and 0 <= y < self.cols

    def cell(self, x: int, y: int) -> str:
        return self.grid[x][y]

    def set_cell(self, x: int, y: int, ch: str) -> None:
        self.grid[x][y] = ch

    def is_wall(self, x: int, y: int) -> bool:
        return (not self.in_bounds(x, y)) or self.cell(x, y) == WALL


def load_first_maze(path: str) -> Maze:
    """Loads the first maze from a file.

    Maze format: blocks of non-empty lines separated by one or more blank lines.
    All lines in a block must have the same length.
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]

    # Extract first non-empty block
    block: List[str] = []
    started = False
    for ln in lines:
        if ln.strip("\r") == "":
            if started:
                break
            continue
        started = True
        block.append(ln)

    if not block:
        raise ValueError("Maze file contains no maze")

    width = len(block[0])
    if any(len(r) != width for r in block):
        raise ValueError("Maze rows must have equal length")

    grid = [list(r) for r in block]

    entry: Optional[Position] = None
    for i in range(len(grid)):
        for j in range(len(grid[0])):
            if grid[i][j] == ENTRY:
                entry = (i, j)
                break
        if entry is not None:
            break

    if entry is None:
        raise ValueError("Maze has no entry 'E'")

    return Maze(grid=grid, entry=entry)
