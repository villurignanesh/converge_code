from michael_ant.maze import Maze
from michael_ant.stack import Position
from michael_ant.va import VirtualAnt


def test_scan_stops_at_pheromone_and_wall_and_bjpi_x0_no_move():
    # Maze: open corridor with a wall at end
    grid = [list("S....#")]
    m = Maze(grid=grid)
    ant = VirtualAnt(m, max_stack_size=4, max_number_of_steps=100)

    # At S (0,0), right has 5 cells before wall (# at 0,5)
    ant.CWR()
    assert ant._itch.distance == 4  # cells (0,1..0,4)

    # Mark at (0,2) by moving and marking
    ant.MOVE_R()
    ant.MOVE_R()
    ant.MARK()

    # Go back to start
    ant.MOVE_L()
    ant.MOVE_L()

    ant.CWR()
    # Now scan stops at pheromone at (0,2), so only (0,1) is free
    assert ant._itch.distance == 1

    ant.BJPI()
    # Jump 1 to the right
    assert ant.pos == Position(0, 1)

    # If scan finds 0, BJPI should not move
    ant.MARK()  # mark (0,1)
    ant.CWR()   # next cell (0,2) is pheromone, so 0
    assert ant._itch.distance == 0
    before = ant.pos
    ant.BJPI()
    assert ant.pos == before
