class Stack:
    """Simple stack ADT storing (x,y) integer coordinate tuples with a max size."""

    def __init__(self, max_size: int):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self.max_size = int(max_size)
        self._data = []

    def push(self, pos):
        """Push a position (x,y). Raises OverflowError if full.
        Ensures stored values are integer tuples.
        """
        if self.full():
            raise OverflowError("stack is full")
        if (
            not isinstance(pos, (tuple, list))
            or len(pos) != 2
            or not isinstance(pos[0], int)
            or not isinstance(pos[1], int)
        ):
            raise TypeError("position must be a tuple (x:int, y:int)")
        self._data.append((int(pos[0]), int(pos[1])))

    def pop(self):
        """Pop and return the top (x,y). Raises IndexError if empty."""
        if self.empty():
            raise IndexError("pop from empty stack")
        return self._data.pop()

    def peek(self):
        """Return the top (x,y) without removing. Raises IndexError if empty."""
        if self.empty():
            raise IndexError("peek from empty stack")
        return self._data[-1]

    def clear(self):
        """Clear all elements."""
        self._data.clear()

    def empty(self) -> bool:
        return len(self._data) == 0

    def full(self) -> bool:
        return len(self._data) >= self.max_size

    def __len__(self):
        return len(self._data)
