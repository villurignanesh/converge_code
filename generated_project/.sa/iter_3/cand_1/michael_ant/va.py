from typing import Optional, Tuple
from .stack import Stack

# Constants requested by validation
MAX_SIZE = 100
MAX_NUMBER_OF_STEPS = 1000


class VirtualAnt:
    """Minimal Virtual Ant ADT implementation.

    This provides basic state and memory (stack) so higher-level code/tests
    can interact with the ant. The ant maintains an internal (x,y) position
    for movement; although the project description says Michael doesn't know
    coordinates, the ADT must still track them for simulation.
    """

    def __init__(self, start_pos: Tuple[int, int] = (0, 0), max_memory: int = MAX_SIZE):
        self.x, self.y = int(start_pos[0]), int(start_pos[1])
        self.memory = Stack(max_memory)
        # pheromone marks stored as set of positions
        self.pheromones = set()
        # last itch: tuple(direction, distance) direction in {"L","R","F","B"}
        self.last_itch: Optional[Tuple[str, int]] = None
        # statistics
        self.steps = 0

    def mark(self):
        self.pheromones.add((self.x, self.y))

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

    def push(self):
        self.memory.push((self.x, self.y))

    def pop(self):
        return self.memory.pop()

    def peek(self):
        return self.memory.peek()

    def clear_memory(self):
        self.memory.clear()

    def set_itch(self, direction: str, distance: int):
        # direction should be one of 'L','R','F','B'
        self.last_itch = (direction, int(distance))

    def consume_itch(self):
        it = self.last_itch
        self.last_itch = None
        return it

    def bjpi(self):
        # Bold jump for itching: jump x positions along itching direction
        if not self.last_itch:
            return
        direction, dist = self.consume_itch()
        if dist <= 0:
            return
        if direction == "L":
            self.y -= dist
        elif direction == "R":
            self.y += dist
        elif direction == "F":
            self.x += dist
        elif direction == "B":
            self.x -= dist
        self.steps += abs(dist)

    def cjpi(self):
        # Cautious: jump 1 in itching direction and clear itch
        if not self.last_itch:
            return
        direction, _ = self.consume_itch()
        if direction == "L":
            self.y -= 1
        elif direction == "R":
            self.y += 1
        elif direction == "F":
            self.x += 1
        elif direction == "B":
            self.x -= 1
        self.steps += 1

    def backtrack(self, pos_tuple):
        # Move to given position (x,y)
        x, y = pos_tuple
        self.x, self.y = int(x), int(y)

    def __repr__(self):
        return f"VirtualAnt(pos=({self.x},{self.y}), steps={self.steps})"
