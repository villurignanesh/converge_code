from __future__ import annotations

from dataclasses import dataclass

from .maze import Maze
from .stack_adt import Position, Stack


@dataclass
class ItchState:
    direction: str | None = None  # 'L','R','F','B'
    distance: int = 0

    def clear(self) -> None:
        self.direction = None
        self.distance = 0


class VirtualAnt:
    """VA ADT implementing all actions.

    Notes:
    - The ant internally tracks coordinates, but the program does not display them.
    - Pheromone marks are tracked separately from maze symbols.
    """

    def __init__(self, maze: Maze, memory: Stack):
        self.maze = maze
        self.mem = memory
        self.pos = maze.entry

        self.pheromone: set[tuple[int, int]] = set()
        self.itch = ItchState()

        self._last_retrieved: Position | None = None  # from POP/PEEK

        self.books = 0
        self.points = 0

    # --- helpers ---
    def _delta(self, dir_code: str) -> tuple[int, int]:
        return {
            "F": (1, 0),
            "B": (-1, 0),
            "L": (0, -1),
            "R": (0, 1),
        }[dir_code]

    def _step_to(self, new_pos: Position) -> None:
        if self.maze.is_open(new_pos):
            self.pos = new_pos
            self._on_enter_cell()

    def _on_enter_cell(self) -> None:
        ch = self.maze.cell(self.pos)
        if ch == "B":
            self.books += 1
            self.maze.set_cell(self.pos, " ")
        elif ch.isdigit() or ch == "P":
            pts = 1 if ch == "P" else int(ch)
            if self.books > 0:
                self.books -= 1
                self.points += pts
                self.maze.set_cell(self.pos, " ")

    def _scan_free_until_wall(self, dir_code: str) -> int:
        dx, dy = self._delta(dir_code)
        x, y = self.pos.x, self.pos.y
        count = 0
        while True:
            x += dx
            y += dy
            p = Position(x, y)
            if self.maze.is_wall(p):
                break
            if (x, y) in self.pheromone:
                break
            count += 1
        return count

    def _jump(self, dir_code: str, dist: int) -> None:
        if dist <= 0:
            return
        dx, dy = self._delta(dir_code)
        x, y = self.pos.x, self.pos.y
        # Jump is constrained by walls; stop before wall.
        for _ in range(dist):
            np = Position(x + dx, y + dy)
            if self.maze.is_wall(np):
                break
            x, y = np.x, np.y
        self.pos = Position(x, y)
        self._on_enter_cell()

    # --- actions ---
    def MARK(self) -> None:
        self.pheromone.add((self.pos.x, self.pos.y))

    def MOVE_F(self) -> None:
        self._step_to(Position(self.pos.x + 1, self.pos.y))

    def MOVE_B(self) -> None:
        self._step_to(Position(self.pos.x - 1, self.pos.y))

    def MOVE_L(self) -> None:
        self._step_to(Position(self.pos.x, self.pos.y - 1))

    def MOVE_R(self) -> None:
        self._step_to(Position(self.pos.x, self.pos.y + 1))

    def CWL(self) -> int:
        d = self._scan_free_until_wall("L")
        self.itch.direction = "L" if d > 0 else None
        self.itch.distance = d
        return d

    def CWR(self) -> int:
        d = self._scan_free_until_wall("R")
        self.itch.direction = "R" if d > 0 else None
        self.itch.distance = d
        return d

    def CWF(self) -> int:
        d = self._scan_free_until_wall("F")
        self.itch.direction = "F" if d > 0 else None
        self.itch.distance = d
        return d

    def CWB(self) -> int:
        d = self._scan_free_until_wall("B")
        self.itch.direction = "B" if d > 0 else None
        self.itch.distance = d
        return d

    def PUSH(self) -> None:
        self.mem.push(Position(self.pos.x, self.pos.y))

    def POP(self) -> None:
        p = self.mem.pop()
        if p is not None:
            self._last_retrieved = p

    def PEEK(self) -> None:
        p = self.mem.peek()
        if p is not None:
            self._last_retrieved = p

    def CLEAR(self) -> None:
        self.mem.clear()

    def BJPI(self) -> None:
        # Jump by itch.distance in itch.direction; if no itch or distance=0 => no-op.
        if self.itch.direction is None:
            return
        dist = self.itch.distance
        dir_code = self.itch.direction
        self._jump(dir_code, dist)
        self.itch.clear()

    def CJPI(self) -> None:
        if self.itch.direction is None:
            return
        dir_code = self.itch.direction
        self._jump(dir_code, 1)
        self.itch.clear()

    def BACKTRACK(self) -> None:
        if self._last_retrieved is None:
            return
        # Teleport-style backtrack (counts as an action step, but not multiple moves).
        if self.maze.is_open(self._last_retrieved):
            self.pos = self._last_retrieved
            self._on_enter_cell()
