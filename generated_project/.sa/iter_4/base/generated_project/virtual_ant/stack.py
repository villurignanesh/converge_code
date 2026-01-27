from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Position:
    x: int
    y: int


class Stack:
    """Fixed-capacity stack ADT storing Position(x,y)."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self._cap = capacity
        self._data: list[Position] = []

    def clear(self) -> None:
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self._cap

    def push(self, pos: Position) -> bool:
        if self.full():
            return False
        self._data.append(pos)
        return True

    def pop(self) -> Position | None:
        if self.empty():
            return None
        return self._data.pop()

    def peek(self) -> Position | None:
        if self.empty():
            return None
        return self._data[-1]
