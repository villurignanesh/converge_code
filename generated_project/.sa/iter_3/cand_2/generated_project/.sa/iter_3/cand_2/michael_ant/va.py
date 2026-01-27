from typing import Tuple, List, Set, Optional
from .stack import Stack, Position

# Required constants
MAX_SIZE = 100
MAX_NUMBER_OF_STEPS = 1000

class VirtualAnt:
    """
    Minimal Virtual Ant ADT implementing core actions and memory.
    This is a compact, test-friendly implementation (not feature-complete but provides required APIs).
    """
    def __init__(self, maze: List[str], max_stack: int = MAX_SIZE):
        self.maze = [list(row) for row in maze]
        self.rows = len(self.maze)
        self.cols = len(self.maze[0]) if self.rows else 0
        self.x, self.y = self._find_entry()
        self.memory = Stack(max_stack)
        self.pheromones: Set[Tuple[int,int]] = set()
        # itch state: (direction, distance)
        self.itch_dir: Optional[str] = None
        self.itch_distance: int = 0
        # simple book/puzzle tracking
        self.books_found = 0
        self.puzzle_points = 0
        self.steps = 0

    def _find_entry(self):
        for i in range(self.rows):
            for j in range(self.cols):
                if self.maze[i][j] == 'E':
                    return i, j
        # default to 0,0
        return 0, 0

    def _in_bounds(self, x, y):
        return 0 <= x < self.rows and 0 <= y < self.cols

    def _is_wall(self, x, y):
        if not self._in_bounds(x,y):
            return True
        return self.maze[x][y] == '#'

    def mark(self):
        self.pheromones.add((self.x, self.y))

    def move(self, dx: int, dy: int):
        nx, ny = self.x + dx, self.y + dy
        if self._in_bounds(nx, ny) and not self._is_wall(nx, ny):
            self.x, self.y = nx, ny
            self.steps += 1
            self._pickup_or_solve()
            return True
        return False

    def move_f(self):
        return self.move(1, 0)

    def move_b(self):
        return self.move(-1, 0)

    def move_l(self):
        return self.move(0, -1)

    def move_r(self):
        return self.move(0, 1)

    def _count_free_until_wall(self, dx: int, dy: int) -> int:
        cnt = 0
        cx, cy = self.x + dx, self.y + dy
        while self._in_bounds(cx, cy) and not self._is_wall(cx, cy) and (cx, cy) not in self.pheromones:
            cnt += 1
            cx += dx
            cy += dy
        return cnt

    # CWL, CWR, CWF, CWB
    def cwl(self):
        self.itch_distance = self._count_free_until_wall(0, -1)
        self.itch_dir = 'L' if self.itch_distance > 0 else None
        return self.itch_distance

    def cwr(self):
        self.itch_distance = self._count_free_until_wall(0, 1)
        self.itch_dir = 'R' if self.itch_distance > 0 else None
        return self.itch_distance

    def cwf(self):
        self.itch_distance = self._count_free_until_wall(1, 0)
        self.itch_dir = 'F' if self.itch_distance > 0 else None
        return self.itch_distance

    def cwb(self):
        self.itch_distance = self._count_free_until_wall(-1, 0)
        self.itch_dir = 'B' if self.itch_distance > 0 else None
        return self.itch_distance

    # BJPI: jump x positions in last itching direction
    def bjpi(self):
        steps = self.itch_distance
        if self.itch_dir is None or steps <= 0:
            # nothing happens but itch cleared
            self.itch_dir = None
            self.itch_distance = 0
            return False
        dx, dy = 0, 0
        if self.itch_dir == 'L':
            dx, dy = 0, -1
        elif self.itch_dir == 'R':
            dx, dy = 0, 1
        elif self.itch_dir == 'F':
            dx, dy = 1, 0
        elif self.itch_dir == 'B':
            dx, dy = -1, 0
        moved = False
        for _ in range(steps):
            if self.move(dx, dy):
                moved = True
            else:
                break
        # stop itch
        self.itch_dir = None
        self.itch_distance = 0
        return moved

    # CJPI: jump one position in last itching direction
    def cjpi(self):
        if self.itch_dir is None:
            return False
        dx, dy = 0, 0
        if self.itch_dir == 'L':
            dx, dy = 0, -1
        elif self.itch_dir == 'R':
            dx, dy = 0, 1
        elif self.itch_dir == 'F':
            dx, dy = 1, 0
        elif self.itch_dir == 'B':
            dx, dy = -1, 0
        moved = self.move(dx, dy)
        self.itch_dir = None
        self.itch_distance = 0
        return moved

    # Memory ops
    def push(self):
        self.memory.push((self.x, self.y))

    def pop(self):
        return self.memory.pop()

    def peek(self):
        return self.memory.peek()

    def clear_memory(self):
        self.memory.clear()

    def backtrack(self, use_peek: bool = False):
        # retrieve position with peek or pop and move directly there (teleport)
        if use_peek:
            pos = self.peek()
        else:
            pos = self.pop()
        if pos:
            px, py = pos
            if self._in_bounds(px, py) and not self._is_wall(px, py):
                self.x, self.y = px, py
                return True
        return False

    def _pickup_or_solve(self):
        c = self.maze[self.x][self.y]
        if c == 'B':
            self.books_found += 1
            # remove book
            self.maze[self.x][self.y] = '.'
        elif c == 'P':
            # each puzzle gives 1 point for simplicity only if book available
            if self.books_found > 0:
                self.books_found -= 1
                self.puzzle_points += 1
                # remove puzzle
                self.maze[self.x][self.y] = '.'

