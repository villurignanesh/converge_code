from typing import List, Tuple
from stack import Stack

# Required constants
MAX_SIZE = 16
MAX_NUMBER_OF_STEPS = 500


class VirtualAnt:
    """Virtual Ant (Michael) ADT implementing the actions described in the spec.

    Notes:
    - Grid is a list of list of single-character strings.
    - Coordinate system: (x, y) where x is row index (0..R-1), y is column index (0..C-1).
    - MOVE_F moves to (x+1, y), MOVE_B to (x-1, y), MOVE_L to (x, y-1), MOVE_R to (x, y+1).
    - Pheromone marks are stored as 'M' in the maze.
    - WALL is '#'. Books 'B' and puzzles 'P'.
    """

    DIR_VECTORS = {
        "L": (0, -1),
        "R": (0, 1),
        "F": (1, 0),
        "B": (-1, 0),
    }

    def __init__(self, maze: List[List[str]], start_pos: Tuple[int, int], max_size: int = MAX_SIZE):
        self.maze = maze
        self.rows = len(maze)
        self.cols = len(maze[0]) if self.rows > 0 else 0
        self.pos = (int(start_pos[0]), int(start_pos[1]))
        self.stack = Stack(max_size)
        self.books = 0
        self.points = 0
        self.step_count = 0
        self.max_steps = MAX_NUMBER_OF_STEPS

        # itch state: direction letter 'L'|'R'|'F'|'B' or None, and itch_distance int
        self.itch_dir = None
        self.itch_distance = 0

        # memory recall from POP/PEEK stored here for BACKTRACK to use
        self.last_recalled = None

        # log of performed actions (strings)
        self.action_log = []

    # --- Utility helpers ---
    def in_bounds(self, x, y):
        return 0 <= x < self.rows and 0 <= y < self.cols

    def cell(self, x, y):
        if not self.in_bounds(x, y):
            return '#'
        return self.maze[x][y]

    def set_cell(self, x, y, val):
        if self.in_bounds(x, y):
            self.maze[x][y] = val

    def _log(self, action_str: str):
        pos = self.pos
        self.action_log.append(f"{action_str} @ {pos}")

    def _step(self):
        self.step_count += 1
        if self.step_count > self.max_steps:
            raise RuntimeError("Exceeded MAX_NUMBER_OF_STEPS")

    # --- Movement actions ---
    def MOVE_F(self):
        self._step(); self._move_by((1, 0), "MOVE_F")

    def MOVE_B(self):
        self._step(); self._move_by((-1, 0), "MOVE_B")

    def MOVE_L(self):
        self._step(); self._move_by((0, -1), "MOVE_L")

    def MOVE_R(self):
        self._step(); self._move_by((0, 1), "MOVE_R")

    def _move_by(self, dvec, name):
        nx = self.pos[0] + dvec[0]
        ny = self.pos[1] + dvec[1]
        if not self.in_bounds(nx, ny) or self.cell(nx, ny) == '#':
            # blocked by wall/out of bounds -> stay in place
            self._log(f"{name} (blocked)")
            return
        self.pos = (nx, ny)
        self._log(name)

        # If we step on a book or puzzle handle it
        c = self.cell(nx, ny)
        if c == 'B':
            self.books += 1
            self.set_cell(nx, ny, ' ')
            self._log("FOUND_BOOK")
        elif c == 'P':
            # require a book to solve puzzle
            if self.books > 0:
                self.books -= 1
                gained = 5  # fixed points per puzzle for simplicity
                self.points += gained
                self.set_cell(nx, ny, ' ')
                self._log(f"SOLVED_PUZZLE +{gained}")
            else:
                self._log("PUZZLE_IGNORED_NO_BOOK")

    # --- MARK ---
    def MARK(self):
        self._step()
        x, y = self.pos
        if self.cell(x, y) != '#':
            self.set_cell(x, y, 'M')
            self._log("MARK")
        else:
            self._log("MARK_BLOCKED")

    # --- Sensing CW* ---
    def _check_dir_for_itch(self, dir_letter: str):
        self._step()
        d = self.DIR_VECTORS[dir_letter]
        x, y = self.pos
        curx = x + d[0]
        cury = y + d[1]
        distance = 0
        found_pheromone = False
        # traverse until wall
        while self.in_bounds(curx, cury) and self.cell(curx, cury) != '#':
            if self.cell(curx, cury) == 'M':
                found_pheromone = True
                break
            distance += 1
            curx += d[0]
            cury += d[1]
        if not found_pheromone and distance > 0:
            self.itch_dir = dir_letter
            self.itch_distance = distance
            self._log(f"C{dir_letter} ITCH={distance}")
        else:
            # no itch
            self.itch_dir = None
            self.itch_distance = 0
            self._log(f"C{dir_letter} NO_ITCH")

    def CWL(self):
        self._check_dir_for_itch('L')

    def CWR(self):
        self._check_dir_for_itch('R')

    def CWF(self):
        self._check_dir_for_itch('F')

    def CWB(self):
        self._check_dir_for_itch('B')

    # --- Jumps ---
    def BJPI(self):
        self._step()
        if not self.itch_dir or self.itch_distance <= 0:
            self._log("BJPI NO_ITCH")
            # clear itch per spec
            self.itch_dir = None
            self.itch_distance = 0
            return
        d = self.DIR_VECTORS[self.itch_dir]
        jump = self.itch_distance
        # move step by step stopping if wall encountered
        nx, ny = self.pos
        moved = 0
        for _ in range(jump):
            tx = nx + d[0]
            ty = ny + d[1]
            if not self.in_bounds(tx, ty) or self.cell(tx, ty) == '#':
                break
            nx, ny = tx, ty
            moved += 1
        self.pos = (nx, ny)
        self._log(f"BJPI moved={moved}")
        # stop the itch
        self.itch_dir = None
        self.itch_distance = 0

        # if landing on book/puzzle handle them
        self._handle_current_cell_after_move()

    def CJPI(self):
        self._step()
        if not self.itch_dir:
            self._log("CJPI NO_ITCH")
            return
        d = self.DIR_VECTORS[self.itch_dir]
        nx = self.pos[0] + d[0]
        ny = self.pos[1] + d[1]
        if not self.in_bounds(nx, ny) or self.cell(nx, ny) == '#':
            self._log("CJPI BLOCKED")
        else:
            self.pos = (nx, ny)
            self._log("CJPI moved=1")
            self._handle_current_cell_after_move()
        # clear itch after CJPI
        self.itch_dir = None
        self.itch_distance = 0

    def _handle_current_cell_after_move(self):
        x, y = self.pos
        c = self.cell(x, y)
        if c == 'B':
            self.books += 1
            self.set_cell(x, y, ' ')
            self._log("FOUND_BOOK")
        elif c == 'P':
            if self.books > 0:
                self.books -= 1
                gained = 5
                self.points += gained
                self.set_cell(x, y, ' ')
                self._log(f"SOLVED_PUZZLE +{gained}")
            else:
                self._log("PUZZLE_IGNORED_NO_BOOK")

    # --- Memory ops ---
    def PUSH(self):
        self._step()
        try:
            self.stack.push(self.pos)
            self._log("PUSH")
        except Exception as e:
            self._log(f"PUSH_FAILED {e}")

    def POP(self):
        self._step()
        try:
            p = self.stack.pop()
            self.last_recalled = p
            self._log(f"POP -> {p}")
        except Exception as e:
            self._log(f"POP_FAILED {e}")

    def PEEK(self):
        self._step()
        try:
            p = self.stack.peek()
            self.last_recalled = p
            self._log(f"PEEK -> {p}")
        except Exception as e:
            self._log(f"PEEK_FAILED {e}")

    def CLEAR(self):
        self._step()
        self.stack.clear()
        self._log("CLEAR")

    # BACKTRACK uses the last_recalled value (from a prior POP or PEEK) to move
    def BACKTRACK(self):
        self._step()
        if not self.last_recalled:
            self._log("BACKTRACK_NO_RECALL")
            return
        tx, ty = self.last_recalled
        if not self.in_bounds(tx, ty) or self.cell(tx, ty) == '#':
            self._log("BACKTRACK_INVALID")
            return
        self.pos = (tx, ty)
        self._log(f"BACKTRACK -> {self.pos}")
        # after backtrack, stay on the cell and possibly pick up book/puzzle
        self._handle_current_cell_after_move()

    # Generic perform action
    def perform(self, action: str):
        """Perform a single action by name. Unknown actions are logged."""
        a = action.strip()
        if a == "":
            return
        # dispatch map
        dispatch = {
            'MOVE_F': self.MOVE_F,
            'MOVE_B': self.MOVE_B,
            'MOVE_L': self.MOVE_L,
            'MOVE_R': self.MOVE_R,
            'MARK': self.MARK,
            'CWL': self.CWL,
            'CWR': self.CWR,
            'CWF': self.CWF,
            'CWB': self.CWB,
            'PUSH': self.PUSH,
            'POP': self.POP,
            'PEEK': self.PEEK,
            'CLEAR': self.CLEAR,
            'BJPI': self.BJPI,
            'CJPI': self.CJPI,
            'BACKTRACK': self.BACKTRACK,
        }
        fn = dispatch.get(a)
        if fn is None:
            # ignore/unknown
            self._step()
            self._log(f"UNKNOWN_ACTION {a}")
        else:
            fn()

    def summary(self):
        return {
            'books': self.books,
            'points': self.points,
            'steps': self.step_count,
            'pos': self.pos,
        }
