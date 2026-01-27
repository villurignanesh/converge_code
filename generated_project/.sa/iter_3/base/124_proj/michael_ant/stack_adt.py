from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


Position = Tuple[int, int]


@dataclass
class StackADT:
    """Fixed-capacity stack storing (x,y) positions."""

    max_size: int

    def __post_init__(self) -> None:
        if self.max_size <= 0:
            raise ValueError("max_size must be > 0")
        self._data: List[Position] = []

    def clear(self) -> None:
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self.max_size

    def push(self, pos: Position) -> bool:
        if self.full():
            return False
        self._data.append(pos)
        return True

    def pop(self) -> Optional[Position]:
        if self.empty():
            return None
        return self._data.pop()

    def peek(self) -> Optional[Position]:
        if self.empty():
            return None
        return self._data[-1]
