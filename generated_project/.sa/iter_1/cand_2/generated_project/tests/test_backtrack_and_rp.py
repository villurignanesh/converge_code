from michael_ant.brain import Command, execute, expand_rp
from michael_ant.maze import Maze
from michael_ant.stack import Position
from michael_ant.va import VirtualAnt


def test_backtrack_no_retrieved_is_noop():
    m = Maze(grid=[list("S..")])
    ant = VirtualAnt(m, max_stack_size=2, max_number_of_steps=10)
    ant.BACKTRACK()
    assert ant.pos == Position(0, 0)


def test_pop_peek_and_backtrack():
    m = Maze(grid=[list("S..")])
    ant = VirtualAnt(m, max_stack_size=2, max_number_of_steps=50)

    ant.PUSH()        # push (0,0)
    ant.MOVE_R()      # (0,1)
    ant.PEEK()        # retrieved (0,0)
    ant.BACKTRACK()   # back to (0,0)
    assert ant.pos == Position(0, 0)

    ant.MOVE_R()      # (0,1)
    ant.POP()         # retrieved (0,0) and stack empty
    ant.BACKTRACK()
    assert ant.pos == Position(0, 0)


def test_rp_expansion_and_step_limit_mid_expansion_execution():
    m = Maze(grid=[list("S....")])
    ant = VirtualAnt(m, max_stack_size=2, max_number_of_steps=3)

    cmds = [
        Command("RP", (2, 3)),
        Command("MOVE_R"),
        Command("MOVE_R"),
        Command("MOVE_R"),
    ]
    expanded = expand_rp(cmds)
    executed = execute(ant, expanded)

    # With max steps=3, only 3 actions executed.
    assert len(executed) == 3
    assert ant.steps == 3
