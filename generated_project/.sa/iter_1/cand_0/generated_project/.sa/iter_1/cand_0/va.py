from stack import Stack

# VA-level constants (exposed)
MAX_SIZE = 50
MAX_NUMBER_OF_STEPS = 1000


class VirtualAnt:
    """
    Minimal Virtual Ant (Michael) ADT.

    It keeps:
      - maze: 2D list of chars
      - position (x=row, y=col)
      - pheromones: set of (x,y)
      - memory: Stack of (x,y) positions
      - itch state: (direction, distance) where direction in {'L','R','F','B'} or None
      - counters for books/points/steps

    The class exposes methods corresponding to project actions.
    """

    def __init__(self, maze, start_pos, memory_max_size=None):
        # maze: list[list[str]]
        self.maze = maze
        self.rows = len(maze)
        self.cols = len(maze[0]) if self.rows else 0
        self.x, self.y = start_pos
        self.pheromones = set()
        self.memory = Stack(memory_max_size if memory_max_size is not None else MAX_SIZE)
        self.itch_dir = None
        self.itch_dist = 0
        self.last_memory_retrieved = None
        self.steps = 0
        self.books = 0
        self.points = 0

    # helpers
    def _in_bounds(self, x, y):
        return 0 <= x < self.rows and 0 <= y < self.cols

    def _is_wall(self, x, y):
        return not self._in_bounds(x, y) or self.maze[x][y] == '#'

    def _cell(self, x, y):
        if not self._in_bounds(x, y):
            return '#'
        return self.maze[x][y]

    def _move_to(self, nx, ny):
        # moves ant to nx,ny regardless of content; if wall -> stay in place
        if self._is_wall(nx, ny):
            # cannot move into wall
            return False
        self.x, self.y = nx, ny
        # handle picking up books / solving puzzles automatically when stepping in
        cell = self.maze[self.x][self.y]
        if cell == 'B':
            self.books += 1
            # remove the book from maze
            self.maze[self.x][self.y] = '.'
        elif cell.isdigit():
            # puzzle found: requires at least one book to solve
            points = int(cell)
            if self.books > 0:
                self.books -= 1
                self.points += points
                # remove puzzle from maze
                self.maze[self.x][self.y] = '.'
        return True

    # movement actions
    def MOVE_F(self):
        nx, ny = self.x + 1, self.y
        moved = self._move_to(nx, ny)
        self.steps += 1
        return moved

    def MOVE_B(self):
        nx, ny = self.x - 1, self.y
        moved = self._move_to(nx, ny)
        self.steps += 1
        return moved

    def MOVE_L(self):
        nx, ny = self.x, self.y - 1
        moved = self._move_to(nx, ny)
        self.steps += 1
        return moved

    def MOVE_R(self):
        nx, ny = self.x, self.y + 1
        moved = self._move_to(nx, ny)
        self.steps += 1
        return moved

    # MARK
    def MARK(self):
        self.pheromones.add((self.x, self.y))
        self.steps += 1
        return True

    # memory ops: PUSH/POP/PEEK/CLEAR
    def PUSH(self):
        self.memory.push((self.x, self.y))
        self.steps += 1

    def POP(self):
        pos = self.memory.pop()
        self.last_memory_retrieved = pos
        self.steps += 1
        return pos

    def PEEK(self):
        pos = self.memory.peek()
        self.last_memory_retrieved = pos
        self.steps += 1
        return pos

    def CLEAR(self):
        self.memory.clear()
        self.steps += 1

    # BACKTRACK: move to last retrieved memory position
    def BACKTRACK(self):
        if self.last_memory_retrieved is None:
            # nothing to do
            self.steps += 1
            return False
        x, y = self.last_memory_retrieved
        moved = self._move_to(x, y)
        self.steps += 1
        return moved

    # sensing: check until wall for pheromones
    # directions: L (-y), R (+y), F (+x), B (-x)
    def _check_dir(self, dx, dy, dir_letter):
        # start from next cell
        dist = 0
        cx, cy = self.x + dx, self.y + dy
        # if immediate wall, no free cells
        if self._is_wall(cx, cy):
            self.itch_dir = None
            self.itch_dist = 0
            self.steps += 1
            return 0
        found_phero = False
        while not self._is_wall(cx, cy):
            if (cx, cy) in self.pheromones:
                found_phero = True
                break
            dist += 1
            cx += dx
            cy += dy
        if not found_phero:
            # itch is set to number of free cells up to the wall
            self.itch_dir = dir_letter
            self.itch_dist = dist
        else:
            self.itch_dir = None
            self.itch_dist = 0
        self.steps += 1
        return self.itch_dist

    def CWL(self):
        return self._check_dir(0, -1, 'L')

    def CWR(self):
        return self._check_dir(0, 1, 'R')

    def CWF(self):
        return self._check_dir(1, 0, 'F')

    def CWB(self):
        return self._check_dir(-1, 0, 'B')

    # BJPI: bold jump for itching: jump itch_dist along itch_dir, then clear itch
    def BJPI(self):
        if self.itch_dir is None or self.itch_dist == 0:
            # nothing to do
            self.steps += 1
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
        # attempt consecutive moves; stop if wall encountered (should not normally happen because itch ensures free until wall)
        moved_any = False
        for _ in range(self.itch_dist):
            nx, ny = self.x + dx, self.y + dy
            if self._is_wall(nx, ny):
                break
            self.x, self.y = nx, ny
            moved_any = True
            # when landing on cell, may collect books/solve puzzles
            cell = self.maze[self.x][self.y]
            if cell == 'B':
                self.books += 1
                self.maze[self.x][self.y] = '.'
            elif cell.isdigit():
                if self.books > 0:
                    points = int(cell)
                    self.books -= 1
                    self.points += points
                    self.maze[self.x][self.y] = '.'
        # clear itch
        self.itch_dir = None
        self.itch_dist = 0
        self.steps += 1
        return moved_any

    # CJPI: cautious jump one cell along itching direction
    def CJPI(self):
        if self.itch_dir is None:
            self.steps += 1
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
        nx, ny = self.x + dx, self.y + dy
        moved = False
        if not self._is_wall(nx, ny):
            self._move_to(nx, ny)
            moved = True
        # clear itch
        self.itch_dir = None
        self.itch_dist = 0
        self.steps += 1
        return moved

    # utilities for external reporting
    def position(self):
        return (self.x, self.y)

    def stats(self):
        return {"books": self.books, "points": self.points, "steps": self.steps}
