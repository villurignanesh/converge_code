from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


# Maze cell conventions (kept permissive to support unknown instructor formats)
WALL_CHARS = {"#", "X"}
ENTRY_CHARS = {"E"}
BOOK_CHARS = {"B"}
PHEROMONE_CHAR = "*"  # internal mark

# Puzzle formats supported:
#  - 'P' => puzzle worth default points
#  - digits '1'..'9' => puzzle worth that many points
#  - 'p' treated as 'P'
PUZZLE_CHARS = {"P", "p"}


@dataclass
class Maze:
    grid: List[List[str]]
    entry: Tuple[int, int]

    @property
    def h(self) -> int:
        return self.rows

    @property
    def w(self) -> int:
        return self.cols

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
        if not self.in_bounds(x, y):
            return True
        return self.cell(x, y) in WALL_CHARS

    def has_pheromone(self, x: int, y: int) -> bool:
        return self.in_bounds(x, y) and self.cell(x, y) == PHEROMONE_CHAR

    def is_free_for_check(self, x: int, y: int) -> bool:
        """For CW* checks: a location is 'free' if not a wall and not pheromone."""
        if self.is_wall(x, y):
            return False
        if self.has_pheromone(x, y):
            return False
        return True

    def take_book_if_present(self, x: int, y: int) -> bool:
        if self.in_bounds(x, y) and self.cell(x, y) in BOOK_CHARS:
            self.set_cell(x, y, " ")
            return True
        return False

    def puzzle_points_if_present(self, x: int, y: int) -> Optional[int]:
        if not self.in_bounds(x, y):
            return None
        ch = self.cell(x, y)
        if ch in PUZZLE_CHARS:
            return 10
        if ch.isdigit():
            return int(ch)
        return None

    def clear_puzzle_if_present(self, x: int, y: int) -> None:
        if not self.in_bounds(x, y):
            return
        ch = self.cell(x, y)
        if ch in PUZZLE_CHARS or ch.isdigit():
            self.set_cell(x, y, " ")

    @classmethod
    def from_file_first_maze(cls, path: str) -> "Maze":
        return load_first_maze(path)


def _split_mazes(text: str) -> List[List[str]]:
    """Split file into mazes. Supports blank-line separation."""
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
    return mazes


def load_first_maze(path: str) -> Maze:
    """Loads the first maze from a maze file (blank-line separated)."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    mazes = _split_mazes(text)
    if not mazes:
        raise ValueError("Maze file contains no mazes")

    raw = mazes[0]
    width = max(len(r) for r in raw)
    grid = [list(r.ljust(width)) for r in raw]

    entry: Optional[Tuple[int, int]] = None
    for i in range(len(grid)):
        for j in range(len(grid[0])):
            if grid[i][j] in ENTRY_CHARS:
                entry = (i, j)
                break
        if entry is not None:
            break

    if entry is None:
        # Fallback: first non-wall cell on perimeter
        perim: List[Tuple[int, int]] = []
        if grid:
            r, c = len(grid), len(grid[0])
            for j in range(c):
                perim.append((0, j))
                perim.append((r - 1, j))
            for i in range(r):
                perim.append((i, 0))
                perim.append((i, c - 1))
        for (x, y) in perim:
            if not (grid[x][y] in WALL_CHARS):
                entry = (x, y)
                break

    if entry is None:
        raise ValueError("Could not determine maze entry")

    return Maze(grid=grid, entry=entry)
