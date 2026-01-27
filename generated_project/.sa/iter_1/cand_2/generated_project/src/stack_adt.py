from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


Position = Tuple[int, int]


@dataclass
class Stack:
    """Fixed-capacity stack ADT storing (x,y) integer pairs."""

    max_size: int
    _data: List[Position]

    def __init__(self, max_size: int):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self.max_size = max_size
        self._data = []

    def clear(self) -> None:
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self.max_size

    def push(self, pos: Position) -> bool:
        """Push position. Returns True if pushed, False if full."""
        if self.full():
            return False
        self._data.append((int(pos[0]), int(pos[1])))
        return True

    def pop(self) -> Optional[Position]:
        """Pop position. Returns None if empty."""
        if self.empty():
            return None
        return self._data.pop()

    def peek(self) -> Optional[Position]:
        """Peek position. Returns None if empty."""
        if self.empty():
            return None
        return self._data[-1]
