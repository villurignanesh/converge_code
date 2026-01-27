# Tunable constants for experiments
MAX_SIZE = 64
MAX_NUMBER_OF_STEPS = 10_000

# Maze symbols (kept permissive; loader supports multiple common formats)
WALL = "#"
EMPTY = " "
ENTRY = "E"
BOOK = "B"

# Puzzles can be encoded as digits (0-9) or 'P' (worth default points)
PUZZLE_GENERIC = "P"
DEFAULT_PUZZLE_POINTS = 5

# Pheromone mark stored separately from maze grid
