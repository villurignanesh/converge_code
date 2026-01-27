from typing import NamedTuple, Tuple, Optional


class Position(NamedTuple):
    x: int
    y: int


class StackOverflowError(Exception):
    pass


class StackUnderflowError(Exception):
    pass


class Stack:
    """Simple stack ADT for storing Position (x,y) tuples.

    Methods:
      - push(pos)
      - pop() -> Position
      - peek() -> Position
      - clear()
      - empty() -> bool
      - full() -> bool
    """

    def __init__(self, max_size: int = 100):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max_size = int(max_size)
        self._data = []  # type: list[Position]

    def push(self, pos: Tuple[int, int]):
        if self.full():
            raise StackOverflowError("Stack is full")
        if not (isinstance(pos, (tuple, list)) and len(pos) == 2):
            raise TypeError("Position must be a tuple (x, y)")
        x, y = pos
        if not (isinstance(x, int) and isinstance(y, int)):
            raise TypeError("Position coordinates must be integers")
        self._data.append(Position(x, y))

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
        return len(self._data) >= self._max_size

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Stack(max_size={self._max_size}, size={len(self._data)})"
