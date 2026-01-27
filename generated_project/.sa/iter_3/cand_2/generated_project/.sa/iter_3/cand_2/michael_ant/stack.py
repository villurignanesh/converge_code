from dataclasses import dataclass
from typing import Tuple, List

class StackOverflowError(Exception):
    pass

class StackUnderflowError(Exception):
    pass

@dataclass(frozen=True)
class Position:
    x: int
    y: int

class Stack:
    """
    Simple stack ADT storing integer (x, y) positions with MAX size.
    Methods: push((x,y)), pop() -> (x,y), peek() -> (x,y), clear(), empty() -> bool, full() -> bool
    Raises StackOverflowError and StackUnderflowError appropriately.
    """
    def __init__(self, max_size: int = 100):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self.max_size = max_size
        self._data: List[Position] = []

    def push(self, pos: Tuple[int, int]):
        if self.full():
            raise StackOverflowError("stack full")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2 and isinstance(pos[0], int) and isinstance(pos[1], int)):
            raise ValueError("position must be a tuple of two ints (x, y)")
        self._data.append(Position(pos[0], pos[1]))

    def pop(self) -> Tuple[int, int]:
        if self.empty():
            raise StackUnderflowError("stack empty")
        p = self._data.pop()
        return (p.x, p.y)

    def peek(self) -> Tuple[int, int]:
        if self.empty():
            raise StackUnderflowError("stack empty")
        p = self._data[-1]
        return (p.x, p.y)

    def clear(self):
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self.max_size

    def __len__(self):
        return len(self._data)
