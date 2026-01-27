from typing import Tuple, List

# Position alias: a tuple of two integers (x, y)
Position = Tuple[int, int]

class StackOverflowError(Exception):
    pass

class StackUnderflowError(Exception):
    pass

class Stack:
    """Simple stack ADT storing (x,y) integer positions.

    Methods:
      - push((x,y))
      - pop() -> (x,y)
      - peek() -> (x,y)
      - clear()
      - empty() -> bool
      - full() -> bool
    """
    def __init__(self, max_size: int = 100):
        if not isinstance(max_size, int) or max_size <= 0:
            raise ValueError("max_size must be a positive integer")
        self._max = max_size
        self._data: List[Position] = []

    def push(self, pos: Position) -> None:
        if self.full():
            raise StackOverflowError("stack is full")
        if (
            not isinstance(pos, tuple)
            or len(pos) != 2
            or not isinstance(pos[0], int)
            or not isinstance(pos[1], int)
        ):
            raise TypeError("position must be a tuple of two integers (x,y)")
        self._data.append((pos[0], pos[1]))

    def pop(self) -> Position:
        if self.empty():
            raise StackUnderflowError("pop from empty stack")
        return self._data.pop()

    def peek(self) -> Position:
        if self.empty():
            raise StackUnderflowError("peek from empty stack")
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
        return f"Stack(max_size={self._max}, size={len(self)})"
