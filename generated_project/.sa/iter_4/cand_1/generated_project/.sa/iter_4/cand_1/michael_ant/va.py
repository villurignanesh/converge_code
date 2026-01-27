from typing import Tuple, Set
from .stack import Stack

# Minimal configuration constants expected by tests
MAX_SIZE = 100
MAX_NUMBER_OF_STEPS = 1000

class VirtualAnt:
    """A minimal Virtual Ant (Michael) ADT.

    This implementation is intentionally lightweight: it provides basic
    properties and simple methods with the expected names so tests and
    higher-level code can import and call them.
    """
    def __init__(self, start_pos: Tuple[int, int] = (0, 0), memory_size: int = MAX_SIZE):
        self.x, self.y = int(start_pos[0]), int(start_pos[1])
        self.pheromones: Set[Tuple[int, int]] = set()
        self.memory = Stack(memory_size)
        # itch state: a dict mapping direction -> distance (int)
        self._itch = {"L": 0, "R": 0, "F": 0, "B": 0}
        self.steps = 0
        self.books_found = 0
        self.points = 0

    # movement primitives
    def move_f(self):
        self.x += 1
        self.steps += 1

    def move_b(self):
        self.x -= 1
        self.steps += 1

    def move_l(self):
        self.y -= 1
        self.steps += 1

    def move_r(self):
        self.y += 1
        self.steps += 1

    # mark pheromone at current position
    def mark(self):
        self.pheromones.add((self.x, self.y))

    # PUSH/POP/PEEK/CLEAR memory operations
    def push(self):
        self.memory.push((self.x, self.y))

    def pop(self):
        return self.memory.pop()

    def peek(self):
        return self.memory.peek()

    def clear(self):
        self.memory.clear()

    def empty(self):
        return self.memory.empty()

    def full(self):
        return self.memory.full()

    # CW* checks: minimal behavior sets itch distance to 0 (no maze context provided)
    def cwl(self):
        self._itch["L"] = 0
        return 0

    def cwr(self):
        self._itch["R"] = 0
        return 0

    def cwf(self):
        self._itch["F"] = 0
        return 0

    def cwb(self):
        self._itch["B"] = 0
        return 0

    # BJPI: bold jump for itching: jump x positions where x is itch distance
    def bjpi(self, direction: str = None):
        # direction optional: prefer the first non-zero itch if direction not provided
        dir_map = {"L": (0, -1), "R": (0, 1), "F": (1, 0), "B": (-1, 0)}
        if direction is None:
            for k in ("L", "R", "F", "B"):
                if self._itch.get(k, 0) > 0:
                    direction = k
                    break
        if not direction or direction not in dir_map:
            return
        dist = self._itch.get(direction, 0)
        dx, dy = dir_map[direction]
        self.x += dx * dist
        self.y += dy * dist
        self._itch[direction] = 0

    # CJPI: cautious jump = jump exactly 1 in the itching direction
    def cjpi(self, direction: str = None):
        dir_map = {"L": (0, -1), "R": (0, 1), "F": (1, 0), "B": (-1, 0)}
        if direction is None:
            for k in ("L", "R", "F", "B"):
                if self._itch.get(k, 0) > 0:
                    direction = k
                    break
        if not direction or direction not in dir_map:
            return
        dx, dy = dir_map[direction]
        self.x += dx
        self.y += dy
        self._itch[direction] = 0

    # BACKTRACK: move to a position retrieved from memory
    def backtrack(self, use_peek: bool = True):
        try:
            if use_peek:
                pos = self.peek()
            else:
                pos = self.pop()
            self.x, self.y = pos
        except Exception:
            # ignore if memory empty
            pass

    def __repr__(self):
        return f"VirtualAnt(pos=({self.x},{self.y}), steps={self.steps})"
