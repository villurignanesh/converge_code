from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from virtual_ant.constants import MAX_NUMBER_OF_STEPS, MAX_SIZE
from virtual_ant.maze import Maze
from virtual_ant.stack_adt import Position, StackADT


@dataclass
class ItchState:
    direction: Optional[str] = None  # one of: 'L','R','F','B'
    distance: int = 0

    def clear(self) -> None:
        self.direction = None
        self.distance = 0


@dataclass
class VirtualAnt:
    """VA ADT implementing all actions."""

    maze: Maze
    max_steps: int = MAX_NUMBER_OF_STEPS
    memory: StackADT[Position] = field(default_factory=lambda: StackADT(MAX_SIZE))

    x: int = 0
    y: int = 0

    pheromone: set[Position] = field(default_factory=set)

    # stats
    steps: int = 0
    books: int = 0
    points: int = 0

    # internal state
    itch: ItchState = field(default_factory=ItchState)
    last_retrieved: Optional[Position] = None

    def __post_init__(self) -> None:
        self.x, self.y = self.maze.entry
        # entry is traversable; do not auto-collect

    # --- helpers ---
    def _count_step(self) -> bool:
        if self.steps >= self.max_steps:
            return False
        self.steps += 1
        return True

    def _try_move(self, dx: int, dy: int) -> None:
        nx, ny = self.x + dx, self.y + dy
        if self.maze.is_wall(nx, ny):
            return
        self.x, self.y = nx, ny
        self._on_enter_cell()

    def _on_enter_cell(self) -> None:
        # Collect book
        if self.maze.is_book(self.x, self.y):
            self.books += 1
            self.maze.set_cell(self.x, self.y, " ")

        # Solve puzzle if possible
        if self.maze.is_puzzle(self.x, self.y):
            if self.books > 0:
                self.books -= 1
                self.points += self.maze.puzzle_points(self.x, self.y)
                self.maze.set_cell(self.x, self.y, " ")

    def _scan_free_until_wall(self, dx: int, dy: int) -> int:
        """Count consecutive cells in direction that are not wall and not pheromone."""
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
        return cnt

    def _itch_set(self, direction: str, distance: int) -> None:
        self.itch.direction = direction
        self.itch.distance = distance

    def _jump(self, distance: int) -> None:
        if self.itch.direction is None:
            return
        d = self.itch.direction
        dx, dy = {
            "F": (1, 0),
            "B": (-1, 0),
            "L": (0, -1),
            "R": (0, 1),
        }[d]
        # jump step-by-step but without counting extra steps (jump is one action)
        for _ in range(max(0, distance)):
            nx, ny = self.x + dx, self.y + dy
            if self.maze.is_wall(nx, ny):
                break
            if (nx, ny) in self.pheromone:
                break
            self.x, self.y = nx, ny
            self._on_enter_cell()
        self.itch.clear()

    # --- actions (each consumes 1 step if under cap) ---
    def MARK(self) -> None:
        if not self._count_step():
            return
        self.pheromone.add((self.x, self.y))

    def MOVE_F(self) -> None:
        if not self._count_step():
            return
        self._try_move(1, 0)

    def MOVE_B(self) -> None:
        if not self._count_step():
            return
        self._try_move(-1, 0)

    def MOVE_L(self) -> None:
        if not self._count_step():
            return
        self._try_move(0, -1)

    def MOVE_R(self) -> None:
        if not self._count_step():
            return
        self._try_move(0, 1)

    def CWL(self) -> None:
        if not self._count_step():
            return
        dist = self._scan_free_until_wall(0, -1)
        self._itch_set("L", dist)

    def CWR(self) -> None:
        if not self._count_step():
            return
        dist = self._scan_free_until_wall(0, 1)
        self._itch_set("R", dist)

    def CWF(self) -> None:
        if not self._count_step():
            return
        dist = self._scan_free_until_wall(1, 0)
        self._itch_set("F", dist)

    def CWB(self) -> None:
        if not self._count_step():
            return
        dist = self._scan_free_until_wall(-1, 0)
        self._itch_set("B", dist)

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

    def BJPI(self) -> None:
        if not self._count_step():
            return
        # If distance is 0, no movement but itch cleared
        self._jump(self.itch.distance)

    def CJPI(self) -> None:
        if not self._count_step():
            return
        if self.itch.direction is None:
            return
        self._jump(1)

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

    def snapshot_stats(self) -> Dict[str, int]:
        return {"books": self.books, "points": self.points, "steps": self.steps}
