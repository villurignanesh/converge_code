from collections import namedtuple
from typing import Tuple, List

Position = namedtuple("Position", ["x", "y"])  # exported symbol expected by tests


class StackOverflowError(Exception):
    pass


class StackUnderflowError(Exception):
    pass


class Stack:
    """Simple stack ADT storing Positions (x:int, y:int).

    Methods required by tests/validation:
      - push((x,y))
      - pop() -> (x,y)
      - peek() -> (x,y)
      - clear()
      - empty() -> bool
      - full() -> bool

    The stack enforces a maximum size provided at construction time.
    """

    def __init__(self, max_size: int = 100):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max_size = int(max_size)
        self._items: List[Position] = []

    def push(self, pos: Tuple[int, int]):
        if self.full():
            raise StackOverflowError("stack is full")
        # ensure tuple of ints
        x, y = pos
        self._items.append(Position(int(x), int(y)))

    def pop(self):
        if self.empty():
            raise StackUnderflowError("stack is empty")
        return self._items.pop()

    def peek(self):
        if self.empty():
            raise StackUnderflowError("stack is empty")
        return self._items[-1]

    def clear(self):
        self._items.clear()

    def empty(self) -> bool:
        return len(self._items) == 0

    def full(self) -> bool:
        return len(self._items) >= self._max_size

    def size(self) -> int:
        return len(self._items)

    def max_size(self) -> int:
        return self._max_size


# keep names stable for imports
__all__ = ["Position", "Stack", "StackOverflowError", "StackUnderflowError"]
