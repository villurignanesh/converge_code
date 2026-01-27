from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, List, Optional, TypeVar


T = TypeVar("T")


class StackFullError(Exception):
    pass


class StackEmptyError(Exception):
    pass


@dataclass(frozen=True)
class Position:
    x: int  # row
    y: int  # col


class StackADT(Generic[T]):
    """Fixed-capacity stack ADT with push/pop/peek/clear/empty/full."""

    def __init__(self, max_size: int):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max_size = max_size
        self._data: List[T] = []

    @property
    def max_size(self) -> int:
        return self._max_size

    def clear(self) -> None:
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self._max_size

    def push(self, item: T) -> bool:
        """Push item. Returns True if pushed, False if full (handled gracefully)."""
        if self.full():
            return False
        self._data.append(item)
        return True

    def pop(self) -> Optional[T]:
        """Pop item. Returns None if empty (handled gracefully)."""
        if self.empty():
            return None
        return self._data.pop()

    def peek(self) -> Optional[T]:
        """Peek item. Returns None if empty (handled gracefully)."""
        if self.empty():
            return None
        return self._data[-1]
