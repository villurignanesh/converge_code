from typing import Tuple, List, Optional

Position = Tuple[int, int]


class StackOverflowError(Exception):
    pass


class StackUnderflowError(Exception):
    pass


class Stack:
    """Simple bounded stack ADT storing (x,y) integer positions.

    Methods:
    - push(pos)
    - pop() -> pos
    - peek() -> pos
    - clear()
    - empty() -> bool
    - full() -> bool

    The stack enforces a max_size if provided (default 100).
    """

    def __init__(self, max_size: Optional[int] = 100) -> None:
        if max_size is None:
            max_size = 100
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max_size = int(max_size)
        self._data: List[Position] = []

    def push(self, pos: Position) -> None:
        if not (isinstance(pos, tuple) and len(pos) == 2 and all(isinstance(i, int) for i in pos)):
            raise TypeError("Position must be a tuple of two integers (x, y)")
        if self.full():
            raise StackOverflowError("Stack is full")
        self._data.append(pos)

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

    def size(self) -> int:
        return len(self._data)

    def max_size(self) -> int:
        return self._max_size

    def __repr__(self) -> str:
        return f"Stack(size={len(self._data)}/{self._max_size}, data={self._data})"
