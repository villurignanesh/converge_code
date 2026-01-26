from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Set, Tuple

from .maze import Maze
from .stack import Position, Stack, StackEmptyError, StackFullError


class Direction(str, Enum):
    L = "L"
    R = "R"
    F = "F"
    B = "B"


DIR_DELTAS = {
    Direction.F: (1, 0),
    Direction.B: (-1, 0),
    Direction.L: (0, -1),
    Direction.R: (0, 1),
}


@dataclass
class ItchState:
    direction: Optional[Direction] = None
    distance: int = 0  # x in spec

    def clear(self) -> None:
        self.direction = None
        self.distance = 0


class VirtualAnt:
    """Virtual Ant ADT implementing all actions."""

    def __init__(self, maze: Maze, max_stack_size: int):
        self.maze = maze
        self.pos = Position(maze.entry.x, maze.entry.y)
        self.memory: Stack[Position] = Stack(max_stack_size)

        self.pheromone: Set[Tuple[int, int]] = set()
        self.itch = ItchState()

        self.last_retrieved: Optional[Position] = None  # from POP/PEEK

        self.books_found = 0
        self.books_available = 0
        self.puzzles_solved = 0
        self.points = 0
        self.solved_puzzles: Set[Tuple[int, int]] = set()

    # --- helpers ---
    def _try_move_to(self, x: int, y: int) -> bool:
        if self.maze.is_wall(x, y):
            return False
        self.pos = Position(x, y)
        self._on_enter_tile()
        return True

    def _on_enter_tile(self) -> None:
        ch = self.maze.tile(self.pos.x, self.pos.y)
        if ch == "B":
            self.books_found += 1
            self.books_available += 1
            # remove book from maze so it can't be collected twice
            self.maze.grid[self.pos.x][self.pos.y] = " "
        elif ch.isdigit() and ch != "0":
            key = (self.pos.x, self.pos.y)
            if key not in self.solved_puzzles and self.books_available > 0:
                self.books_available -= 1
                self.solved_puzzles.add(key)
                self.puzzles_solved += 1
                self.points += int(ch)
                # keep digit in maze (visual), but mark solved in set

    def _scan(self, direction: Direction) -> int:
        dx, dy = DIR_DELTAS[direction]
        x, y = self.pos.x, self.pos.y
        count = 0
        while True:
            nx, ny = x + dx, y + dy
            if self.maze.is_wall(nx, ny):
                break
            if (nx, ny) in self.pheromone:
                break
            count += 1
            x, y = nx, ny
        return count

    # --- actions ---
    def MARK(self) -> None:
        self.pheromone.add((self.pos.x, self.pos.y))

    def MOVE_F(self) -> None:
        self._try_move_to(self.pos.x + 1, self.pos.y)

    def MOVE_B(self) -> None:
        self._try_move_to(self.pos.x - 1, self.pos.y)

    def MOVE_L(self) -> None:
        self._try_move_to(self.pos.x, self.pos.y - 1)

    def MOVE_R(self) -> None:
        self._try_move_to(self.pos.x, self.pos.y + 1)

    def CWL(self) -> None:
        d = Direction.L
        self.itch.direction = d
        self.itch.distance = self._scan(d)

    def CWR(self) -> None:
        d = Direction.R
        self.itch.direction = d
        self.itch.distance = self._scan(d)

    def CWF(self) -> None:
        d = Direction.F
        self.itch.direction = d
        self.itch.distance = self._scan(d)

    def CWB(self) -> None:
        d = Direction.B
        self.itch.direction = d
        self.itch.distance = self._scan(d)

    def PUSH(self) -> None:
        self.memory.push(Position(self.pos.x, self.pos.y))

    def POP(self) -> None:
        self.last_retrieved = self.memory.pop()

    def PEEK(self) -> None:
        self.last_retrieved = self.memory.peek()

    def CLEAR(self) -> None:
        self.memory.clear()
        self.last_retrieved = None

    def BJPI(self) -> None:
        if self.itch.direction is None:
            return
        d = self.itch.direction
        dist = self.itch.distance
        dx, dy = DIR_DELTAS[d]
        # If dist==0 => no move
        if dist > 0:
            self._try_move_to(self.pos.x + dx * dist, self.pos.y + dy * dist)
        self.itch.clear()

    def CJPI(self) -> None:
        if self.itch.direction is None:
            return
        d = self.itch.direction
        dx, dy = DIR_DELTAS[d]
        self._try_move_to(self.pos.x + dx, self.pos.y + dy)
        self.itch.clear()

    def BACKTRACK(self) -> None:
        if self.last_retrieved is None:
            return
        # Move directly (teleport) to retrieved position if not a wall
        if not self.maze.is_wall(self.last_retrieved.x, self.last_retrieved.y):
            self.pos = Position(self.last_retrieved.x, self.last_retrieved.y)
            self._on_enter_tile()

    def stats(self) -> Dict[str, int]:
        return {
            "books_found": self.books_found,
            "puzzles_solved": self.puzzles_solved,
            "points": self.points,
            "books_available": self.books_available,
        }
