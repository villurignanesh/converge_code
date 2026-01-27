from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, List, Optional, TypeVar

T = TypeVar("T")


class StackOverflowError(Exception):
    pass


class StackUnderflowError(Exception):
    pass


@dataclass
class Stack(Generic[T]):
    """Fixed-capacity stack ADT with push/pop/peek/clear/empty/full."""

    max_size: int

    def __post_init__(self) -> None:
        if self.max_size <= 0:
            raise ValueError("max_size must be > 0")
        self._data: List[T] = []

    def clear(self) -> None:
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self.max_size

    def push(self, item: T) -> bool:
        """Returns True if pushed, False if full (no crash)."""
        if self.full():
            return False
        self._data.append(item)
        return True

    def pop(self) -> Optional[T]:
        """Returns item or None if empty (no crash)."""
        if self.empty():
            return None
        return self._data.pop()

    def peek(self) -> Optional[T]:
        """Returns item or None if empty (no crash)."""
        if self.empty():
            return None
        return self._data[-1]
