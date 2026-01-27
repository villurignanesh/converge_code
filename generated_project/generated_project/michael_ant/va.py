from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .maze import Maze
from .stack import MemoryStack


Position = Tuple[int, int]


_DIRS: Dict[str, Position] = {
    "F": (1, 0),
    "B": (-1, 0),
    "L": (0, -1),
    "R": (0, 1),
}


@dataclass
class VirtualAnt:
    """VA ADT implementing all required actions."""

    maze: Maze
    memory: MemoryStack

    def __post_init__(self) -> None:
        self.x, self.y = self.maze.find_entry()
        self.steps = 0
        self.books = 0
        self.points = 0
        self._last_itch_dir: Optional[str] = None
        self._last_itch_x: int = 0
        self._retrieved_pos: Optional[Position] = None

    # --- Helpers ---
    def _try_move(self, dx: int, dy: int) -> bool:
        nx, ny = self.x + dx, self.y + dy
        if self.maze.is_wall(nx, ny):
            return False
        self.x, self.y = nx, ny
        self._on_enter_cell()
        return True

    def _on_enter_cell(self) -> None:
        ch = self.maze.cell(self.x, self.y)
        if ch == "B":
            self.books += 1
            self.maze.set_cell(self.x, self.y, " ")
        elif ch.isdigit():
            # puzzle: can solve only if have a book
            if self.books > 0:
                self.books -= 1
                self.points += int(ch)
                self.maze.set_cell(self.x, self.y, " ")

    def _cw(self, dir_key: str) -> int:
        dx, dy = _DIRS[dir_key]
        count = 0
        cx, cy = self.x, self.y
        while True:
            nx, ny = cx + dx, cy + dy
            if self.maze.is_wall(nx, ny):
                break
            if self.maze.has_pheromone(nx, ny):
                break
            count += 1
            cx, cy = nx, ny
        if count > 0:
            self._last_itch_dir = dir_key
            self._last_itch_x = count
        else:
            # no itch
            self._last_itch_dir = None
            self._last_itch_x = 0
        return count

    def _jump(self, dist: int) -> bool:
        if not self._last_itch_dir or dist <= 0:
            # still clears itch per spec after jump attempt
            self._last_itch_dir = None
            self._last_itch_x = 0
            return False
        dx, dy = _DIRS[self._last_itch_dir]
        moved = False
        for _ in range(dist):
            if not self._try_move(dx, dy):
                break
            moved = True
        # stop corresponding itch
        self._last_itch_dir = None
        self._last_itch_x = 0
        return moved

    # --- Actions ---
    def MARK(self) -> None:
        self.maze.mark_pheromone(self.x, self.y)

    def MOVE_F(self) -> None:
        self._try_move(*_DIRS["F"])

    def MOVE_B(self) -> None:
        self._try_move(*_DIRS["B"])

    def MOVE_L(self) -> None:
        self._try_move(*_DIRS["L"])

    def MOVE_R(self) -> None:
        self._try_move(*_DIRS["R"])

    def CWL(self) -> int:
        return self._cw("L")

    def CWR(self) -> int:
        return self._cw("R")

    def CWF(self) -> int:
        return self._cw("F")

    def CWB(self) -> int:
        return self._cw("B")

    def PUSH(self) -> bool:
        return self.memory.push((self.x, self.y))

    def POP(self) -> Optional[Position]:
        pos = self.memory.pop()
        self._retrieved_pos = pos
        return pos

    def PEEK(self) -> Optional[Position]:
        pos = self.memory.peek()
        self._retrieved_pos = pos
        return pos

    def CLEAR(self) -> None:
        self.memory.clear()

    def BJPI(self) -> None:
        # jump x positions along last itch direction
        dist = self._last_itch_x
        if dist <= 0:
            # still clears itch
            self._last_itch_dir = None
            self._last_itch_x = 0
            return
        self._jump(dist)

    def CJPI(self) -> None:
        # jump 1 position along last itch direction
        self._jump(1)

    def BACKTRACK(self) -> None:
        if self._retrieved_pos is None:
            return
        tx, ty = self._retrieved_pos
        if self.maze.is_wall(tx, ty):
            return
        self.x, self.y = tx, ty
        self._on_enter_cell()
