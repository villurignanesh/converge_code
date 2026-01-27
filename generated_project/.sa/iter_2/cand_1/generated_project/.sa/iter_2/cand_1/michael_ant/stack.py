from typing import Tuple

Position = Tuple[int, int]


class StackOverflowError(Exception):
    pass


class StackUnderflowError(Exception):
    pass


class Stack:
    """A simple stack ADT that stores (x, y) integer positions.

    Methods:
    - push((x,y))
    - pop() -> (x,y)
    - peek() -> (x,y)
    - clear()
    - empty() -> bool
    - full() -> bool
    """

    def __init__(self, max_size: int = 100):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max_size = int(max_size)
        self._data = []

    def push(self, pos: Position):
        if self.full():
            raise StackOverflowError("stack is full")
        if (not isinstance(pos, tuple)) or len(pos) != 2:
            raise TypeError("position must be a tuple (x, y)")
        x, y = pos
        if not (isinstance(x, int) and isinstance(y, int)):
            raise TypeError("coordinates must be integers")
        self._data.append((x, y))

    def pop(self) -> Position:
        if self.empty():
            raise StackUnderflowError("stack is empty")
        return self._data.pop()

    def peek(self) -> Position:
        if self.empty():
            raise StackUnderflowError("stack is empty")
        return self._data[-1]

    def clear(self):
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self._max_size

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self):
        return f"Stack(max_size={self._max_size}, size={len(self)})"
