from typing import Tuple, List
from dataclasses import dataclass

# Position type alias
Position = Tuple[int, int]


class StackOverflowError(Exception):
    pass


class StackUnderflowError(Exception):
    pass


class Stack:
    """Simple stack ADT storing (x,y) integer coordinate tuples.

    Methods:
      - push(pos: (x,y))
      - pop() -> (x,y)
      - peek() -> (x,y)
      - clear()
      - empty() -> bool
      - full() -> bool

    The stack enforces a max_size passed at construction.
    """

    def __init__(self, max_size: int = 100):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max = int(max_size)
        self._data: List[Position] = []

    def push(self, pos: Position) -> None:
        if not (isinstance(pos, tuple) and len(pos) == 2 and isinstance(pos[0], int) and isinstance(pos[1], int)):
            raise TypeError("Position must be a tuple of two integers (x,y)")
        if self.full():
            raise StackOverflowError("Stack is full")
        self._data.append((int(pos[0]), int(pos[1])))

    def pop(self) -> Position:
        if self.empty():
            raise StackUnderflowError("Stack is empty")
        return self._data.pop()

    def peek(self) -> Position:
        if self.empty():
            raise StackUnderflowError("Stack is empty")
        return self._data[-1]

    def clear(self) -> None:
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self._max

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Stack(max={self._max}, elems={self._data})"
