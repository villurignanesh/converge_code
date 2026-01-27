class Stack:
    """
    Simple stack ADT storing (x,y) integer coordinate tuples.

    Methods:
      push((x,y)) -> raises ValueError if full or if tuple invalid
      pop() -> (x,y) or raises IndexError if empty
      peek() -> (x,y) or raises IndexError if empty
      clear()
      empty() -> bool
      full() -> bool
    """

    def __init__(self, max_size=100):
        if not isinstance(max_size, int) or max_size <= 0:
            raise ValueError("max_size must be a positive integer")
        self._max = max_size
        self._data = []

    def push(self, pos):
        if self.full():
            raise OverflowError("Stack is full")
        if (
            not isinstance(pos, (tuple, list))
            or len(pos) != 2
            or not isinstance(pos[0], int)
            or not isinstance(pos[1], int)
        ):
            raise ValueError("Position must be a tuple of two integers (x,y)")
        self._data.append((pos[0], pos[1]))

    def pop(self):
        if self.empty():
            raise IndexError("Pop from empty stack")
        return self._data.pop()

    def peek(self):
        if self.empty():
            raise IndexError("Peek from empty stack")
        return self._data[-1]

    def clear(self):
        self._data.clear()

    def empty(self):
        return len(self._data) == 0

    def full(self):
        return len(self._data) >= self._max

    def __len__(self):
        return len(self._data)

    def max_size(self):
        return self._max
