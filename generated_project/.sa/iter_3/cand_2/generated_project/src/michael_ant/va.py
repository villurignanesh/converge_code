from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .maze import Maze
from .stack import MemoryStack


Position = Tuple[int, int]


DIRS: Dict[str, Position] = {
    "F": (1, 0),
    "B": (-1, 0),
    "L": (0, -1),
    "R": (0, 1),
}


@dataclass
class VirtualAnt:
    maze: Maze
    memory: MemoryStack
    max_steps: int

    # runtime state
    x: int = 0
    y: int = 0
    steps: int = 0
    books: int = 0
    points: int = 0

    # pheromone marks
    pheromone: set = None

    # itch state
    last_itch_dir: Optional[str] = None  # one of L/R/F/B
    last_itch_x: int = 0

    # backtrack target
    last_retrieved: Optional[Position] = None

    def __post_init__(self) -> None:
        if self.pheromone is None:
            self.pheromone = set()
        entry = self.maze.find_entry()
        if entry is None:
            raise ValueError("Maze has no entry")
        self.x, self.y = entry
        # entry cell is traversable

    # --- helpers ---
    def _is_traversable(self, x: int, y: int) -> bool:
        if self.maze.is_wall(x, y):
            return False
        return True

    def _try_move(self, dx: int, dy: int) -> bool:
        nx, ny = self.x + dx, self.y + dy
        if not self._is_traversable(nx, ny):
            return False
        self.x, self.y = nx, ny
        self._on_enter_cell()
        return True

    def _on_enter_cell(self) -> None:
        ch = self.maze.cell(self.x, self.y)
        if ch == "B":
            self.books += 1
            self.maze.set_cell(self.x, self.y, ".")
        elif ch == "P":
            if self.books > 0:
                self.books -= 1
                self.points += 1
                self.maze.set_cell(self.x, self.y, ".")
        elif ch.isdigit():
            if self.books > 0:
                self.books -= 1
                self.points += int(ch)
                self.maze.set_cell(self.x, self.y, ".")

    def _cw_count(self, dx: int, dy: int) -> int:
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

    def _jump(self, dx: int, dy: int, dist: int) -> None:
        if dist <= 0:
            return
        # jump step-by-step but does not count as multiple "steps"; it's one action.
        for _ in range(dist):
            nx, ny = self.x + dx, self.y + dy
            if not self._is_traversable(nx, ny):
                break
            if (nx, ny) in self.pheromone:
                break
            self.x, self.y = nx, ny
            self._on_enter_cell()

    # --- actions (ADT interface) ---
    def MARK(self) -> None:
        self.pheromone.add((self.x, self.y))

    def MOVE_F(self) -> None:
        self._try_move(*DIRS["F"])

    def MOVE_B(self) -> None:
        self._try_move(*DIRS["B"])

    def MOVE_L(self) -> None:
        self._try_move(*DIRS["L"])

    def MOVE_R(self) -> None:
        self._try_move(*DIRS["R"])

    def CWL(self) -> int:
        self.last_itch_dir = "L"
        self.last_itch_x = self._cw_count(*DIRS["L"])
        return self.last_itch_x

    def CWR(self) -> int:
        self.last_itch_dir = "R"
        self.last_itch_x = self._cw_count(*DIRS["R"])
        return self.last_itch_x

    def CWF(self) -> int:
        self.last_itch_dir = "F"
        self.last_itch_x = self._cw_count(*DIRS["F"])
        return self.last_itch_x

    def CWB(self) -> int:
        self.last_itch_dir = "B"
        self.last_itch_x = self._cw_count(*DIRS["B"])
        return self.last_itch_x

    def PUSH(self) -> bool:
        return self.memory.push((self.x, self.y))

    def POP(self) -> Optional[Position]:
        self.last_retrieved = self.memory.pop()
        return self.last_retrieved

    def PEEK(self) -> Optional[Position]:
        self.last_retrieved = self.memory.peek()
        return self.last_retrieved

    def CLEAR(self) -> None:
        self.memory.clear()

    def BJPI(self) -> None:
        if self.last_itch_dir is None:
            return
        dx, dy = DIRS[self.last_itch_dir]
        self._jump(dx, dy, self.last_itch_x)
        # stop itch
        self.last_itch_dir = None
        self.last_itch_x = 0

    def CJPI(self) -> None:
        if self.last_itch_dir is None:
            return
        dx, dy = DIRS[self.last_itch_dir]
        self._jump(dx, dy, 1)
        # stop itch
        self.last_itch_dir = None
        self.last_itch_x = 0

    def BACKTRACK(self) -> None:
        if self.last_retrieved is None:
            return
        tx, ty = self.last_retrieved
        if not self._is_traversable(tx, ty):
            return
        self.x, self.y = tx, ty
        self._on_enter_cell()

    # --- execution ---
    def execute(self, op: str) -> None:
        fn = getattr(self, op, None)
        if fn is None:
            raise ValueError(f"Unknown op: {op}")
        fn()
