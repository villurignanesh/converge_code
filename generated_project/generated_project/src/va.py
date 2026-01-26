from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .maze import BOOK, PHEROMONE, is_puzzle
from .maze import Maze
from .stack_adt import Stack


Position = Tuple[int, int]


DIRS: Dict[str, Tuple[int, int]] = {
    "F": (1, 0),
    "B": (-1, 0),
    "L": (0, -1),
    "R": (0, 1),
}


@dataclass
class ItchState:
    direction: Optional[str] = None  # one of L/R/F/B
    distance: int = 0

    def clear(self) -> None:
        self.direction = None
        self.distance = 0


class VirtualAnt:
    """VA ADT implementing all ant actions and tracking stats."""

    def __init__(
        self,
        maze: Maze,
        max_size: int,
        max_steps: int,
    ):
        self.maze = maze
        self.x, self.y = maze.entry
        self.memory = Stack(max_size=max_size)
        self.max_steps = max_steps

        self.steps = 0
        self.books_found = 0
        self.books_available = 0
        self.puzzles_solved = 0
        self.points = 0

        self.itch = ItchState()
        self._retrieved_position: Optional[Position] = None  # from POP/PEEK

        # If entry cell contains something else in other mazes, handle it.
        self._collect_if_present()

    # ---------- helpers ----------
    def _count_step(self) -> bool:
        """Returns True if action may proceed, False if step limit reached."""
        if self.steps >= self.max_steps:
            return False
        self.steps += 1
        return True

    def _collect_if_present(self) -> None:
        ch = self.maze.cell(self.x, self.y)
        if ch == BOOK:
            self.books_found += 1
            self.books_available += 1
            self.maze.set_cell(self.x, self.y, " ")
        elif is_puzzle(ch):
            # Solve only if have a book
            if self.books_available > 0:
                self.books_available -= 1
                self.puzzles_solved += 1
                self.points += int(ch)
                self.maze.set_cell(self.x, self.y, " ")

    def _try_move(self, dx: int, dy: int) -> None:
        nx, ny = self.x + dx, self.y + dy
        if self.maze.is_wall(nx, ny):
            return
        self.x, self.y = nx, ny
        self._collect_if_present()

    def _scan(self, dx: int, dy: int) -> int:
        """Scan until wall; count consecutive pheromone-free cells.

        Stops early if pheromone encountered.
        """
        cnt = 0
        cx, cy = self.x, self.y
        while True:
            cx += dx
            cy += dy
            if self.maze.is_wall(cx, cy):
                break
            if self.maze.cell(cx, cy) == PHEROMONE:
                break
            cnt += 1
        return cnt

    # ---------- actions ----------
    def MARK(self) -> None:
        if not self._count_step():
            return
        # Do not overwrite walls; entry treated as corridor.
        if not self.maze.is_wall(self.x, self.y):
            # If on book/puzzle, those would have been collected; safe to mark.
            self.maze.set_cell(self.x, self.y, PHEROMONE)

    def MOVE_F(self) -> None:
        if not self._count_step():
            return
        self._try_move(*DIRS["F"])

    def MOVE_B(self) -> None:
        if not self._count_step():
            return
        self._try_move(*DIRS["B"])

    def MOVE_L(self) -> None:
        if not self._count_step():
            return
        self._try_move(*DIRS["L"])

    def MOVE_R(self) -> None:
        if not self._count_step():
            return
        self._try_move(*DIRS["R"])

    def CWL(self) -> None:
        if not self._count_step():
            return
        d = self._scan(*DIRS["L"])
        self.itch.direction = "L"
        self.itch.distance = d

    def CWR(self) -> None:
        if not self._count_step():
            return
        d = self._scan(*DIRS["R"])
        self.itch.direction = "R"
        self.itch.distance = d

    def CWF(self) -> None:
        if not self._count_step():
            return
        d = self._scan(*DIRS["F"])
        self.itch.direction = "F"
        self.itch.distance = d

    def CWB(self) -> None:
        if not self._count_step():
            return
        d = self._scan(*DIRS["B"])
        self.itch.direction = "B"
        self.itch.distance = d

    def PUSH(self) -> None:
        if not self._count_step():
            return
        self.memory.push((self.x, self.y))

    def POP(self) -> None:
        if not self._count_step():
            return
        self._retrieved_position = self.memory.pop()

    def PEEK(self) -> None:
        if not self._count_step():
            return
        self._retrieved_position = self.memory.peek()

    def CLEAR(self) -> None:
        if not self._count_step():
            return
        self.memory.clear()
        self._retrieved_position = None

    def BJPI(self) -> None:
        if not self._count_step():
            return
        if self.itch.direction is None:
            return
        dx, dy = DIRS[self.itch.direction]
        jump = max(0, int(self.itch.distance))
        for _ in range(jump):
            nx, ny = self.x + dx, self.y + dy
            if self.maze.is_wall(nx, ny):
                break
            if self.maze.cell(nx, ny) == PHEROMONE:
                break
            self.x, self.y = nx, ny
            self._collect_if_present()
        self.itch.clear()

    def CJPI(self) -> None:
        if not self._count_step():
            return
        if self.itch.direction is None:
            return
        dx, dy = DIRS[self.itch.direction]
        nx, ny = self.x + dx, self.y + dy
        if not self.maze.is_wall(nx, ny) and self.maze.cell(nx, ny) != PHEROMONE:
            self.x, self.y = nx, ny
            self._collect_if_present()
        self.itch.clear()

    def BACKTRACK(self) -> None:
        if not self._count_step():
            return
        if self._retrieved_position is None:
            return
        tx, ty = self._retrieved_position
        if self.maze.is_wall(tx, ty):
            return
        self.x, self.y = tx, ty
        self._collect_if_present()

    # ---------- reporting ----------
    def stats(self) -> dict:
        return {
            "books_found": self.books_found,
            "books_available": self.books_available,
            "puzzles_solved": self.puzzles_solved,
            "points": self.points,
            "steps": self.steps,
            "position": (self.x, self.y),
        }
