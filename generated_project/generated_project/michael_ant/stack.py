from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, List, Optional, Tuple, TypeVar

T = TypeVar("T")


class StackFullError(RuntimeError):
    pass


class StackEmptyError(RuntimeError):
    pass


@dataclass(frozen=True)
class Position:
    x: int  # row
    y: int  # col


class Stack(Generic[T]):
    """Fixed-capacity stack ADT."""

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

    def push(self, item: T) -> None:
        if self.full():
            raise StackFullError("stack is full")
        self._data.append(item)

    def pop(self) -> T:
        if self.empty():
            raise StackEmptyError("stack is empty")
        return self._data.pop()

    def peek(self) -> T:
        if self.empty():
            raise StackEmptyError("stack is empty")
        return self._data[-1]

    def __len__(self) -> int:
        return len(self._data)


def pos_tuple(p: Position) -> Tuple[int, int]:
    return (p.x, p.y)
