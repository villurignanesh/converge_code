from typing import Optional, Tuple
from .stack import Stack

# Constants required by validation
MAX_SIZE = 64
MAX_NUMBER_OF_STEPS = 1000

Position = Tuple[int, int]


class VirtualAnt:
    """Minimal Virtual Ant (Michael) ADT.

    This class provides a small API surface to be used by tests:
    - memory: uses Stack to store positions
    - push/pop/peek/clear memory operations
    - simple itch tracking fields used by CW*/BJPI/CJPI semantics
    """

    def __init__(self, start: Optional[Position] = (0, 0), memory_size: Optional[int] = MAX_SIZE) -> None:
        self.position: Position = start if start is not None else (0, 0)
        self.memory: Stack = Stack(memory_size)
        # itch distance set by CWL/CWR/CWF/CWB
        self.itch_distance: int = 0
        # itch_direction one of 'L','R','F','B' or None
        self.itch_direction: Optional[str] = None
        self.steps_taken: int = 0

    # Memory related wrappers
    def push(self) -> None:
        self.memory.push(self.position)

    def pop(self):
        return self.memory.pop()

    def peek(self):
        return self.memory.peek()

    def clear(self):
        self.memory.clear()

    def empty(self) -> bool:
        return self.memory.empty()

    def full(self) -> bool:
        return self.memory.full()

    # Itch helpers (the detailed sensing over the maze is out of scope here)
    def set_itch(self, direction: str, distance: int) -> None:
        self.itch_direction = direction
        self.itch_distance = int(distance)

    def clear_itch(self) -> None:
        self.itch_direction = None
        self.itch_distance = 0

    def bjpi(self) -> None:
        """Bold jump for itching: jump itch_distance along itch_direction and clear the itch.
        If itch_distance is 0, stays in place. This is a minimal semantic implementation."""
        d = self.itch_distance
        dir = self.itch_direction
        if dir and d > 0:
            x, y = self.position
            if dir == 'L':
                self.position = (x, y - d)
            elif dir == 'R':
                self.position = (x, y + d)
            elif dir == 'F':
                self.position = (x + d, y)
            elif dir == 'B':
                self.position = (x - d, y)
        # stop the itch regardless
        self.clear_itch()

    def cjpi(self) -> None:
        """Cautious jump for itching: jump exactly one in itch_direction and clear the itch."""
        dir = self.itch_direction
        if dir:
            x, y = self.position
            if dir == 'L':
                self.position = (x, y - 1)
            elif dir == 'R':
                self.position = (x, y + 1)
            elif dir == 'F':
                self.position = (x + 1, y)
            elif dir == 'B':
                self.position = (x - 1, y)
        self.clear_itch()

    def __repr__(self) -> str:
        return f"VirtualAnt(pos={self.position}, memory={self.memory}, itch_dir={self.itch_direction}, itch_dist={self.itch_distance})"
