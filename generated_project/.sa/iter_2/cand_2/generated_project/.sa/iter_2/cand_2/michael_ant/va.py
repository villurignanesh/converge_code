from typing import Optional, Tuple, Set
from .stack import Stack

# Constants required by tests/validation
MAX_SIZE = 100
MAX_NUMBER_OF_STEPS = 1000

Position = Tuple[int, int]


class VirtualAnt:
    """A minimal Virtual Ant (Michael) implementation.

    The class implements the ADT surface described in the assignment in a lightweight
    way so unit tests can import and use the interface. It keeps an internal position
    (x,y), a pheromone set, a Stack for memory, and basic itch/jump state.
    """

    def __init__(self, start: Position = (0, 0), stack_size: int = MAX_SIZE):
        self.pos: Position = (int(start[0]), int(start[1]))
        self.pheromones: Set[Position] = set()
        self.memory: Stack = Stack(max_size=stack_size)
        self._itch_direction: Optional[str] = None  # one of 'L','R','F','B' or None
        self._itch_distance: int = 0
        self.books_found = 0
        self.points = 0
        self.steps = 0

    # Movement primitives
    def _inc_step(self):
        self.steps += 1

    def MOVE_F(self):
        x, y = self.pos
        self.pos = (x + 1, y)
        self._inc_step()

    def MOVE_B(self):
        x, y = self.pos
        self.pos = (x - 1, y)
        self._inc_step()

    def MOVE_L(self):
        x, y = self.pos
        self.pos = (x, y - 1)
        self._inc_step()

    def MOVE_R(self):
        x, y = self.pos
        self.pos = (x, y + 1)
        self._inc_step()

    def MARK(self):
        # Place pheromone at current position
        self.pheromones.add(self.pos)
        self._inc_step()

    # Memory operations
    def PUSH(self):
        self.memory.push(self.pos)
        self._inc_step()

    def POP(self):
        p = self.memory.pop()
        self._inc_step()
        return p

    def PEEK(self):
        p = self.memory.peek()
        self._inc_step()
        return p

    def CLEAR(self):
        self.memory.clear()
        self._inc_step()

    # Backtrack: move to position retrieved from memory without removing it unless pop
    def BACKTRACK(self, use_pop: bool = True):
        if use_pop:
            p = self.memory.pop()
        else:
            p = self.memory.peek()
        self.pos = p
        self._inc_step()

    # CW* checks: compute a synthetic itch distance. For this minimal implementation
    # we define a simple rule: count consecutive positions in the direction that are
    # not currently marked by pheromone until we reach a pheromone or (simulated) wall.
    # Since there's no real maze here, we simulate a short "wall" at distance 10.
    def CWL(self):
        self._compute_itch('L')
        self._inc_step()

    def CWR(self):
        self._compute_itch('R')
        self._inc_step()

    def CWF(self):
        self._compute_itch('F')
        self._inc_step()

    def CWB(self):
        self._compute_itch('B')
        self._inc_step()

    def _compute_itch(self, direction: str):
        # direction is one of 'L','R','F','B'
        max_dist = 10  # simulated wall distance
        x, y = self.pos
        count = 0
        for d in range(1, max_dist + 1):
            if direction == 'L':
                p = (x, y - d)
            elif direction == 'R':
                p = (x, y + d)
            elif direction == 'F':
                p = (x + d, y)
            else:  # 'B'
                p = (x - d, y)
            if p in self.pheromones:
                break
            # otherwise location is free
            count += 1
        self._itch_direction = direction
        self._itch_distance = count

    # Jumps for itching
    def BJPI(self):
        # Bold jump: jump by itch_distance along the itching direction, then clear itch
        dist = self._itch_distance
        dir = self._itch_direction
        if dir is None:
            # nothing to do
            return
        for _ in range(dist):
            if dir == 'L':
                self.MOVE_L()
            elif dir == 'R':
                self.MOVE_R()
            elif dir == 'F':
                self.MOVE_F()
            elif dir == 'B':
                self.MOVE_B()
        # After jump, stop itch
        self._itch_direction = None
        self._itch_distance = 0

    def CJPI(self):
        # Cautious jump: jump one position along itching direction then clear itch
        dir = self._itch_direction
        if dir is None:
            return
        if dir == 'L':
            self.MOVE_L()
        elif dir == 'R':
            self.MOVE_R()
        elif dir == 'F':
            self.MOVE_F()
        elif dir == 'B':
            self.MOVE_B()
        self._itch_direction = None
        self._itch_distance = 0

    # Utility for tests: a simple method to collect a book or solve a puzzle
    def collect_book(self):
        self.books_found += 1

    def solve_puzzle(self, points: int = 1):
        # Requires a previously found book; minimal enforcement
        if self.books_found <= 0:
            return False
        self.books_found -= 1
        self.points += int(points)
        return True

    def __repr__(self) -> str:
        return f"VirtualAnt(pos={self.pos}, steps={self.steps}, books={self.books_found}, points={self.points})"
