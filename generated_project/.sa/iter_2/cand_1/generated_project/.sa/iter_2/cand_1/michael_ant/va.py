from typing import List, Tuple, Optional
from .stack import Stack, StackUnderflowError

# Constants required by the validation harness
MAX_SIZE = 100
MAX_NUMBER_OF_STEPS = 10000

Position = Tuple[int, int]


class VirtualAnt:
    """Minimal Virtual Ant ADT implementing required API surface.

    This is a minimal, test-friendly implementation. It keeps track of a
    position inside a textual maze and implements the memory stack and
    itch-sensing/jump primitives at a basic level.
    """

    def __init__(self, maze: List[str], max_stack_size: int = MAX_SIZE):
        self.maze = maze
        self.stack = Stack(max_stack_size)
        # find entry 'E' if present, else start at (0,0)
        self.pos = self._find_entry() or (0, 0)
        self.pheromones = set()  # set of positions marked
        self.itched_distance: Optional[int] = None
        self.itched_direction: Optional[str] = None
        self.books_found = 0
        self.points = 0
        self.steps = 0

    def _find_entry(self):
        for x, row in enumerate(self.maze):
            for y, ch in enumerate(row):
                if ch == "E":
                    return (x, y)
        return None

    # Movement primitives
    def move_f(self):
        x, y = self.pos
        self.pos = (x + 1, y)
        self.steps += 1

    def move_b(self):
        x, y = self.pos
        self.pos = (x - 1, y)
        self.steps += 1

    def move_l(self):
        x, y = self.pos
        self.pos = (x, y - 1)
        self.steps += 1

    def move_r(self):
        x, y = self.pos
        self.pos = (x, y + 1)
        self.steps += 1

    # MARK places pheromone at current position
    def mark(self):
        self.pheromones.add(self.pos)

    # Stack memory ops
    def push(self):
        self.stack.push(self.pos)

    def pop(self):
        try:
            return self.stack.pop()
        except StackUnderflowError:
            return None

    def peek(self):
        try:
            return self.stack.peek()
        except StackUnderflowError:
            return None

    def clear_memory(self):
        self.stack.clear()

    # BACKTRACK: move to position retrieved from memory (use pos from pop or peek)
    def backtrack(self, use_peek: bool = False):
        if use_peek:
            p = self.peek()
        else:
            p = self.pop()
        if p is not None:
            self.pos = p

    # Sensing: CWL/CWR/CWF/CWB set itch distance: number of free cells until wall or pheromone
    def _count_free_in_direction(self, direction: str) -> int:
        dx, dy = 0, 0
        if direction == "L":
            dx, dy = 0, -1
        elif direction == "R":
            dx, dy = 0, 1
        elif direction == "F":
            dx, dy = 1, 0
        elif direction == "B":
            dx, dy = -1, 0
        else:
            raise ValueError("unknown direction")

        x, y = self.pos
        count = 0
        while True:
            x += dx
            y += dy
            # out of bounds -> wall
            if x < 0 or y < 0 or x >= len(self.maze) or y >= len(self.maze[0]):
                break
            ch = self.maze[x][y]
            if ch == "#":
                break
            if (x, y) in self.pheromones:
                break
            count += 1
        return count

    def cwl(self):
        self.itched_distance = self._count_free_in_direction("L")
        self.itched_direction = "L"
        return self.itched_distance

    def cwr(self):
        self.itched_distance = self._count_free_in_direction("R")
        self.itched_direction = "R"
        return self.itched_distance

    def cwf(self):
        self.itched_distance = self._count_free_in_direction("F")
        self.itched_direction = "F"
        return self.itched_distance

    def cwb(self):
        self.itched_distance = self._count_free_in_direction("B")
        self.itched_direction = "B"
        return self.itched_distance

    # BJPI: bold jump for itching (jump x positions where x is last itch distance)
    def bjpi(self):
        if self.itched_direction is None or self.itched_distance is None:
            return
        dx, dy = 0, 0
        if self.itched_direction == "L":
            dx, dy = 0, -1
        elif self.itched_direction == "R":
            dx, dy = 0, 1
        elif self.itched_direction == "F":
            dx, dy = 1, 0
        elif self.itched_direction == "B":
            dx, dy = -1, 0
        x, y = self.pos
        # jump itched_distance steps (may be zero)
        x += dx * (self.itched_distance or 0)
        y += dy * (self.itched_distance or 0)
        self.pos = (x, y)
        # clear itch
        self.itched_distance = None
        self.itched_direction = None
        self.steps += 1

    # CJPI: cautious jump for itching (jump one position along itching direction)
    def cjpi(self):
        if self.itched_direction is None:
            return
        dx, dy = 0, 0
        if self.itched_direction == "L":
            dx, dy = 0, -1
        elif self.itched_direction == "R":
            dx, dy = 0, 1
        elif self.itched_direction == "F":
            dx, dy = 1, 0
        elif self.itched_direction == "B":
            dx, dy = -1, 0
        x, y = self.pos
        x += dx
        y += dy
        self.pos = (x, y)
        # clear itch
        self.itched_distance = None
        self.itched_direction = None
        self.steps += 1

    # Simple method to apply a command name (string) - used by executor
    def apply_command(self, cmd_name: str):
        cmd = cmd_name.strip().upper()
        if cmd == "MARK":
            self.mark()
        elif cmd == "MOVE_F":
            self.move_f()
        elif cmd == "MOVE_B":
            self.move_b()
        elif cmd == "MOVE_L":
            self.move_l()
        elif cmd == "MOVE_R":
            self.move_r()
        elif cmd == "PUSH":
            self.push()
        elif cmd == "POP":
            self.pop()
        elif cmd == "PEEK":
            self.peek()
        elif cmd == "CLEAR":
            self.clear_memory()
        elif cmd == "BACKTRACK":
            self.backtrack()
        elif cmd == "CWL":
            self.cwl()
        elif cmd == "CWR":
            self.cwr()
        elif cmd == "CWF":
            self.cwf()
        elif cmd == "CWB":
            self.cwb()
        elif cmd == "BJPI":
            self.bjpi()
        elif cmd == "CJPI":
            self.cjpi()
        else:
            # Unknown commands are ignored in this minimal implementation
            pass

