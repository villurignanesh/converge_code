from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .maze import Maze, PHEROMONE_CHAR
from .stack_adt import Stack


DIRS = {
    "F": (1, 0),
    "B": (-1, 0),
    "L": (0, -1),
    "R": (0, 1),
}


@dataclass(init=False)
class VirtualAnt:
    maze: Maze
    memory: Stack[Tuple[int, int]]
    max_steps: int
    x: int
    y: int
    steps: int
    books: int
    points: int
    last_itch_dir: Optional[str]
    last_itch_dist: int
    last_retrieved_pos: Optional[Tuple[int, int]]

    def __init__(
        self,
        *,
        maze: Maze,
        max_steps: int,
        stack_size: int,
        memory: Stack[Tuple[int, int]] | None = None,
    ) -> None:
        self.maze = maze
        self.max_steps = max_steps
        self.memory = memory or Stack(max_size=stack_size)
        self.x, self.y = maze.entry
        self.steps = 0
        self.books = 0
        self.points = 0
        self.last_itch_dir = None
        self.last_itch_dist = 0
        self.last_retrieved_pos = None

    @property
    def pos(self) -> Tuple[int, int]:
        return (self.x, self.y)

    @pos.setter
    def pos(self, value: Tuple[int, int]) -> None:
        self.x, self.y = int(value[0]), int(value[1])

    def _count_step(self) -> bool:
        """Returns True if action can proceed, False if step limit reached."""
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
        if self.maze.take_book_if_present(self.x, self.y):
            self.books += 1
        pts = self.maze.puzzle_points_if_present(self.x, self.y)
        if pts is not None and self.books > 0:
            self.books -= 1
            self.points += pts
            self.maze.clear_puzzle_if_present(self.x, self.y)

    # Actions
    def MARK(self) -> None:
        if not self._count_step():
            return
        # Do not overwrite walls
        if not self.maze.is_wall(self.x, self.y):
            self.maze.set_cell(self.x, self.y, PHEROMONE_CHAR)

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

    def _cw(self, d: str) -> int:
        dx, dy = DIRS[d]
        dist = 0
        cx, cy = self.x + dx, self.y + dy
        while not self.maze.is_wall(cx, cy):
            if not self.maze.is_free_for_check(cx, cy):
                break
            dist += 1
            cx += dx
            cy += dy
        self.last_itch_dir = d
        self.last_itch_dist = dist
        return dist

    def CWL(self) -> None:
        if not self._count_step():
            return
        self._cw("L")

    def CWR(self) -> None:
        if not self._count_step():
            return
        self._cw("R")

    def CWF(self) -> None:
        if not self._count_step():
            return
        self._cw("F")

    def CWB(self) -> None:
        if not self._count_step():
            return
        self._cw("B")

    def PUSH(self) -> None:
        if not self._count_step():
            return
        self.memory.push((self.x, self.y))

    def POP(self) -> None:
        if not self._count_step():
            return
        self.last_retrieved_pos = self.memory.pop()

    def PEEK(self) -> None:
        if not self._count_step():
            return
        self.last_retrieved_pos = self.memory.peek()

    def CLEAR(self) -> None:
        if not self._count_step():
            return
        self.memory.clear()

    def BJPI(self) -> None:
        if not self._count_step():
            return
        if self.last_itch_dir is None:
            return
        d = self.last_itch_dir
        dist = self.last_itch_dist
        if dist <= 0:
            # clears itch anyway
            self.last_itch_dir = None
            self.last_itch_dist = 0
            return
        dx, dy = DIRS[d]
        for _ in range(dist):
            nx, ny = self.x + dx, self.y + dy
            if self.maze.is_wall(nx, ny):
                break
            if not self.maze.is_free_for_check(nx, ny):
                break
            self.x, self.y = nx, ny
            if self.maze.take_book_if_present(self.x, self.y):
                self.books += 1
            pts = self.maze.puzzle_points_if_present(self.x, self.y)
            if pts is not None and self.books > 0:
                self.books -= 1
                self.points += pts
                self.maze.clear_puzzle_if_present(self.x, self.y)
        self.last_itch_dir = None
        self.last_itch_dist = 0

    def CJPI(self) -> None:
        if not self._count_step():
            return
        if self.last_itch_dir is None:
            return
        d = self.last_itch_dir
        dx, dy = DIRS[d]
        # jump exactly 1 if possible and free
        nx, ny = self.x + dx, self.y + dy
        if not self.maze.is_wall(nx, ny) and self.maze.is_free_for_check(nx, ny):
            self.x, self.y = nx, ny
            if self.maze.take_book_if_present(self.x, self.y):
                self.books += 1
            pts = self.maze.puzzle_points_if_present(self.x, self.y)
            if pts is not None and self.books > 0:
                self.books -= 1
                self.points += pts
                self.maze.clear_puzzle_if_present(self.x, self.y)
        self.last_itch_dir = None
        self.last_itch_dist = 0

    def BACKTRACK(self) -> None:
        if not self._count_step():
            return
        if self.last_retrieved_pos is None:
            return
        tx, ty = self.last_retrieved_pos
        if self.maze.is_wall(tx, ty):
            return
        self.x, self.y = tx, ty
        if self.maze.take_book_if_present(self.x, self.y):
            self.books += 1
        pts = self.maze.puzzle_points_if_present(self.x, self.y)
        if pts is not None and self.books > 0:
            self.books -= 1
            self.points += pts
            self.maze.clear_puzzle_if_present(self.x, self.y)

    def execute(self, op: str) -> None:
        fn = getattr(self, op, None)
        if fn is None:
            # Unknown op: count as a step but do nothing (controlled behavior)
            self._count_step()
            return
        fn()
