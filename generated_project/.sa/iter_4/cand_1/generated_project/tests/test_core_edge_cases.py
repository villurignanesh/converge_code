from michael_ant.brain import Action, expand_rp
from michael_ant.maze import load_first_maze
from michael_ant.va import VirtualAntADT
from michael_ant.executor import ActionExecutor


def _write(tmp_path, name: str, content: str) -> str:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return str(p)


def test_stack_pop_peek_on_empty_no_crash(tmp_path):
    maze_path = _write(
        tmp_path,
        "m.txt",
        "#####\n#E  #\n#####\n",
    )
    maze = load_first_maze(maze_path)
    ant = VirtualAntADT(maze, max_stack_size=1)

    assert ant.POP() is None
    assert ant.PEEK() is None
    ant.BACKTRACK()  # no-op


def test_push_on_full_handled(tmp_path):
    maze_path = _write(tmp_path, "m.txt", "###\n#E#\n###\n")
    maze = load_first_maze(maze_path)
    ant = VirtualAntADT(maze, max_stack_size=1)
    assert ant.PUSH() is True
    assert ant.PUSH() is False


def test_cw_and_bjpi_x0_no_move(tmp_path):
    maze_path = _write(tmp_path, "m.txt", "#####\n#E# #\n#####\n")
    maze = load_first_maze(maze_path)
    ant = VirtualAntADT(maze, max_stack_size=4)
    x0 = ant.CWR()  # right is wall immediately
    assert x0 == 0
    x, y = ant.x, ant.y
    ant.BJPI()
    assert (ant.x, ant.y) == (x, y)


def test_rp_expand_basic():
    prog = [Action("RP", (2, 3), raw="RP 2 3"), Action("MOVE_R", raw="MOVE_R"), Action("MOVE_L", raw="MOVE_L")]
    flat = expand_rp(prog)
    assert [a.name for a in flat] == ["MOVE_R", "MOVE_L"] * 3


def test_executor_respects_max_steps(tmp_path):
    maze_path = _write(tmp_path, "m.txt", "#####\n#E  #\n#####\n")
    maze = load_first_maze(maze_path)
    ant = VirtualAntADT(maze, max_stack_size=4)
    ex = ActionExecutor(ant, max_steps=2)
    prog = [Action("MOVE_R", raw="MOVE_R"), Action("MOVE_R", raw="MOVE_R"), Action("MOVE_R", raw="MOVE_R")]
    res = ex.run(prog)
    assert res.steps_performed == 2
