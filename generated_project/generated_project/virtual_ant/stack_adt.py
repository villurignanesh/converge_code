from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, List, Optional, Tuple, TypeVar

T = TypeVar("T")


@dataclass
class StackADT(Generic[T]):
    """Fixed-capacity stack ADT.

    Operations: push, pop, peek, clear, empty, full.
    """

    capacity: int
    _data: List[T]

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._data = []

    def clear(self) -> None:
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self.capacity

    def push(self, item: T) -> bool:
        if self.full():
            return False
        self._data.append(item)
        return True

    def pop(self) -> Optional[T]:
        if self.empty():
            return None
        return self._data.pop()

    def peek(self) -> Optional[T]:
        if self.empty():
            return None
        return self._data[-1]


Position = Tuple[int, int]
