from typing import Tuple, Optional, List

Position = Tuple[int, int]


class StackOverflowError(Exception):
    pass


class StackUnderflowError(Exception):
    pass


class Stack:
    """Simple stack ADT for positions (x,y).

    Methods:
    - push(pos: (x,y))
    - pop() -> (x,y)
    - peek() -> (x,y)
    - clear()
    - empty() -> bool
    - full() -> bool

    Enforces a maximum size.
    """

    def __init__(self, max_size: int = 100):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max_size = int(max_size)
        self._data: List[Position] = []

    def push(self, pos: Position) -> None:
        if not (isinstance(pos, tuple) and len(pos) == 2):
            raise TypeError("Position must be a tuple (x,y)")
        if self.full():
            raise StackOverflowError("stack is full")
        x, y = pos
        # ensure integers
        self._data.append((int(x), int(y)))

    def pop(self) -> Position:
        if self.empty():
            raise StackUnderflowError("stack is empty")
        return self._data.pop()

    def peek(self) -> Position:
        if self.empty():
            raise StackUnderflowError("stack is empty")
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
        return f"Stack(max_size={self._max_size}, size={len(self)})"
