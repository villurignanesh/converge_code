class Stack:
    """Simple fixed-size stack storing (x,y) integer coordinate tuples.

    Methods:
    - push((x,y))
    - pop() -> (x,y)  (raises IndexError if empty)
    - peek() -> (x,y) (raises IndexError if empty)
    - clear()
    - empty() -> bool
    - full() -> bool

    Enforces max_size and type checking for stored elements.
    """

    def __init__(self, max_size=100):
        if not isinstance(max_size, int) or max_size <= 0:
            raise ValueError("max_size must be positive integer")
        self._max = max_size
        self._data = []

    def push(self, coord):
        if self.full():
            raise OverflowError("Stack is full")
        if (
            not isinstance(coord, (tuple, list))
            or len(coord) != 2
            or not isinstance(coord[0], int)
            or not isinstance(coord[1], int)
        ):
            raise TypeError("Stack elements must be (x:int, y:int) tuples")
        self._data.append((coord[0], coord[1]))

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
