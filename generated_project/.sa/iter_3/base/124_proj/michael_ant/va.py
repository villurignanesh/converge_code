from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .maze import Maze
from .stack_adt import Position, StackADT


DIRS: Dict[str, Tuple[int, int]] = {
    "F": (1, 0),
    "B": (-1, 0),
    "L": (0, -1),
    "R": (0, 1),
}


@dataclass
class ItchState:
    direction: Optional[str] = None  # one of 'F','B','L','R'
    free_count: int = 0

    def clear(self) -> None:
        self.direction = None
        self.free_count = 0


@dataclass
class Stats:
    books: int = 0
    points: int = 0
    steps: int = 0


class VirtualAnt:
    """VA ADT implementing Michael's actions."""

    def __init__(self, maze: Maze, max_stack_size: int, max_steps: int):
        self.maze = maze
        self.max_steps = max_steps
        self.memory = StackADT(max_stack_size)
        self.x, self.y = maze.find_entry()

        self.pheromone = set()  # set of (x,y)
        self.itch = ItchState()
        self.last_retrieved: Optional[Position] = None
        self.stats = Stats()

    def _count_step(self) -> bool:
        if self.stats.steps >= self.max_steps:
            return False
        self.stats.steps += 1
        return True

    def _try_move(self, dx: int, dy: int) -> None:
        nx, ny = self.x + dx, self.y + dy
        if self.maze.is_wall(nx, ny):
            return
        self.x, self.y = nx, ny
        self._on_enter_cell()

    def _on_enter_cell(self) -> None:
        ch = self.maze.cell(self.x, self.y)
        if ch == "B":
            self.stats.books += 1
            self.maze.set_cell(self.x, self.y, " ")
        elif ch.isdigit():
            # puzzle: requires a book
            if self.stats.books > 0:
                self.stats.books -= 1
                self.stats.points += int(ch)
                self.maze.set_cell(self.x, self.y, " ")

    # Actions
    def MARK(self) -> None:
        if not self._count_step():
            return
        self.pheromone.add((self.x, self.y))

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

    def _cw(self, d: str) -> None:
        if not self._count_step():
            return
        dx, dy = DIRS[d]
        cnt = 0
        cx, cy = self.x, self.y
        while True:
            nx, ny = cx + dx, cy + dy
            if self.maze.is_wall(nx, ny):
                break
            if (nx, ny) in self.pheromone:
                break
            cnt += 1
            cx, cy = nx, ny
        if cnt > 0:
            self.itch.direction = d
            self.itch.free_count = cnt
        else:
            # no itch
            self.itch.clear()

    def CWL(self) -> None:
        self._cw("L")

    def CWR(self) -> None:
        self._cw("R")

    def CWF(self) -> None:
        self._cw("F")

    def CWB(self) -> None:
        self._cw("B")

    def PUSH(self) -> None:
        if not self._count_step():
            return
        self.memory.push((self.x, self.y))

    def POP(self) -> None:
        if not self._count_step():
            return
        self.last_retrieved = self.memory.pop()

    def PEEK(self) -> None:
        if not self._count_step():
            return
        self.last_retrieved = self.memory.peek()

    def CLEAR(self) -> None:
        if not self._count_step():
            return
        self.memory.clear()
        self.last_retrieved = None

    def BJPI(self) -> None:
        if not self._count_step():
            return
        if not self.itch.direction:
            return
        dx, dy = DIRS[self.itch.direction]
        jump = self.itch.free_count
        # jump across open cells; stop early if wall encountered (shouldn't per CW)
        for _ in range(jump):
            nx, ny = self.x + dx, self.y + dy
            if self.maze.is_wall(nx, ny):
                break
            self.x, self.y = nx, ny
            self._on_enter_cell()
        self.itch.clear()

    def CJPI(self) -> None:
        if not self._count_step():
            return
        if not self.itch.direction:
            return
        dx, dy = DIRS[self.itch.direction]
        self._try_move(dx, dy)
        self.itch.clear()

    def BACKTRACK(self) -> None:
        if not self._count_step():
            return
        if self.last_retrieved is None:
            return
        tx, ty = self.last_retrieved
        if self.maze.is_wall(tx, ty):
            return
        self.x, self.y = tx, ty
        self._on_enter_cell()
