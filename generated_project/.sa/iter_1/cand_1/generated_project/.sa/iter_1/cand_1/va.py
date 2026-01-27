from collections import deque
from stack import Stack

# Required constants
MAX_SIZE = 100
MAX_NUMBER_OF_STEPS = 1000


class VirtualAnt:
    """Minimal Virtual Ant ADT implementing required actions.

    - Maintains a maze (2D list of chars), pheromones set, position.
    - Memory is a Stack (uses stack.Stack) sized by MAX_SIZE by default.
    - Exposes actions used by the brain interpreter.

    The ant does not "know" map coordinates conceptually, but we represent
    and use them internally as (x=row, y=col) integer tuples.
    """

    def __init__(self, maze, entry_pos, max_stack=MAX_SIZE, max_steps=MAX_NUMBER_OF_STEPS, output_log_path=None):
        self.maze = [list(r) for r in maze]
        self.rows = len(self.maze)
        self.cols = len(self.maze[0]) if self.rows > 0 else 0
        self.pos = tuple(entry_pos)
        self.pheromones = set()
        self.memory = Stack(max_stack)
        self.max_steps = max_steps
        self.steps = 0

        # books & puzzles stats
        self.books_found = 0
        self.points = 0

        # last value returned by POP/PEEK (to be used by BACKTRACK)
        self._last_retrieved = None

        # itch info set by CWL/CWR/CWF/CWB
        # structure: {'dir': one of 'L','R','F','B', 'dist': int}
        self.itch = None

        # simple output log (list of executed action strings)
        self.log = []
        self.output_log_path = output_log_path

    # Helper utilities
    def _in_bounds(self, x, y):
        return 0 <= x < self.rows and 0 <= y < self.cols

    def _is_wall(self, x, y):
        if not self._in_bounds(x, y):
            return True
        return self.maze[x][y] == '#'

    def _is_pheromone(self, x, y):
        return (x, y) in self.pheromones

    def _record(self, action_str):
        self.log.append(action_str)

    def _increment_step(self):
        self.steps += 1
        if self.steps > self.max_steps:
            raise RuntimeError("Reached MAX_NUMBER_OF_STEPS")

    # Actions
    def MARK(self):
        """Mark current position with pheromone."""
        self._increment_step()
        self.pheromones.add(self.pos)
        self._record(f"MARK @ {self.pos}")

    def _move_to(self, newpos):
        x, y = newpos
        if not self._in_bounds(x, y) or self._is_wall(x, y):
            # hitting a wall means no movement; still counts as action that attempted movement
            self._record(f"MOVE_BLOCKED to {newpos}")
            return False
        self.pos = (x, y)
        self._record(f"MOVED to {self.pos}")

        # interact with books/puzzles
        cell = self.maze[x][y]
        if cell == 'B':
            self.books_found += 1
            self.maze[x][y] = ' '  # take the book
            self._record(f"FOUND_BOOK @ {self.pos}")
        elif cell == 'P':
            # only solve if we have a book
            if self.books_found > 0:
                self.books_found -= 1
                gained = 10
                self.points += gained
                self.maze[x][y] = ' '  # puzzle solved
                self._record(f"SOLVED_PUZZLE @ {self.pos} +{gained}pts")
            else:
                self._record(f"PUZZLE_IGNORED @ {self.pos} (no book)")
        return True

    def MOVE_F(self):
        self._increment_step()
        x, y = self.pos
        return self._move_to((x + 1, y))

    def MOVE_B(self):
        self._increment_step()
        x, y = self.pos
        return self._move_to((x - 1, y))

    def MOVE_L(self):
        self._increment_step()
        x, y = self.pos
        return self._move_to((x, y - 1))

    def MOVE_R(self):
        self._increment_step()
        x, y = self.pos
        return self._move_to((x, y + 1))

    def _count_free_until_wall_or_pheromone(self, dx, dy):
        # count cells starting from next cell in direction until a wall or pheromone
        cnt = 0
        x, y = self.pos
        nx, ny = x + dx, y + dy
        while self._in_bounds(nx, ny) and not self._is_wall(nx, ny) and not self._is_pheromone(nx, ny):
            cnt += 1
            nx += dx
            ny += dy
        return cnt

    def CWL(self):
        self._increment_step()
        count = self._count_free_until_wall_or_pheromone(0, -1)
        self.itch = {'dir': 'L', 'dist': count}
        self._record(f"CWL -> itch={count}")
        return count > 0

    def CWR(self):
        self._increment_step()
        count = self._count_free_until_wall_or_pheromone(0, 1)
        self.itch = {'dir': 'R', 'dist': count}
        self._record(f"CWR -> itch={count}")
        return count > 0

    def CWF(self):
        self._increment_step()
        count = self._count_free_until_wall_or_pheromone(1, 0)
        self.itch = {'dir': 'F', 'dist': count}
        self._record(f"CWF -> itch={count}")
        return count > 0

    def CWB(self):
        self._increment_step()
        count = self._count_free_until_wall_or_pheromone(-1, 0)
        self.itch = {'dir': 'B', 'dist': count}
        self._record(f"CWB -> itch={count}")
        return count > 0

    def PUSH(self):
        self._increment_step()
        self.memory.push(self.pos)
        self._record(f"PUSH {self.pos}")

    def POP(self):
        self._increment_step()
        val = self.memory.pop()
        # per spec: POP retrieves the position but then immediately forgets it too
        self._last_retrieved = val
        self._record(f"POP -> {val}")
        return val

    def PEEK(self):
        self._increment_step()
        val = self.memory.peek()
        self._last_retrieved = val
        self._record(f"PEEK -> {val}")
        return val

    def CLEAR(self):
        self._increment_step()
        self.memory.clear()
        self._record("CLEAR")

    def BJPI(self):
        self._increment_step()
        if not self.itch:
            self._record("BJPI_IGNORED (no itch)")
            return False
        dir = self.itch['dir']
        dist = self.itch['dist']
        dx, dy = 0, 0
        if dir == 'L':
            dx, dy = 0, -1
        elif dir == 'R':
            dx, dy = 0, 1
        elif dir == 'F':
            dx, dy = 1, 0
        elif dir == 'B':
            dx, dy = -1, 0
        # jump dist steps (if dist==0, stay in place)
        newx = self.pos[0] + dx * dist
        newy = self.pos[1] + dy * dist
        # ensure within bounds and not through walls: because itch counted free cells, the target should be valid
        self._move_to((newx, newy))
        # clear the itch that triggered this jump
        self.itch = None
        self._record(f"BJPI -> jumped {dist} in {dir}")
        return True

    def CJPI(self):
        self._increment_step()
        if not self.itch:
            self._record("CJPI_IGNORED (no itch)")
            return False
        dir = self.itch['dir']
        dx, dy = 0, 0
        if dir == 'L':
            dx, dy = 0, -1
        elif dir == 'R':
            dx, dy = 0, 1
        elif dir == 'F':
            dx, dy = 1, 0
        elif dir == 'B':
            dx, dy = -1, 0
        # cautious jump exactly one cell (if blocked or wall, attempt will be blocked)
        self._move_to((self.pos[0] + dx, self.pos[1] + dy))
        self.itch = None
        self._record(f"CJPI -> jumped 1 in {dir}")
        return True

    def BACKTRACK(self):
        self._increment_step()
        if not self._last_retrieved:
            self._record("BACKTRACK_IGNORED (no retrieved pos)")
            return False
        self._move_to(self._last_retrieved)
        self._record(f"BACKTRACK -> {self._last_retrieved}")
        # spec does not say to clear _last_retrieved; keep it
        return True

    def save_log(self):
        if not self.output_log_path:
            return
        with open(self.output_log_path, 'w') as f:
            for entry in self.log:
                f.write(entry + '\n')
            f.write('\n')
            f.write(f"STEPS={self.steps}\n")
            f.write(f"BOOKS_LEFT={self.books_found}\n")
            f.write(f"POINTS={self.points}\n")

    # Expose a minimal API to run a parsed action name
    def execute(self, action_name):
        """Execute an action by name (string). Returns True if executed (or had effect).
        action_name should exactly match one of the method names above.
        """
        method = getattr(self, action_name, None)
        if not method:
            raise ValueError(f"Unknown action: {action_name}")
        return method()
