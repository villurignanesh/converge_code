import importlib
import os
import pytest

# Expected student module name. Adjust if your project uses a different entrypoint.
MODULE_CANDIDATES = [
    "virtual_ant",
    "michael_ant",
    "main",
]


def _import_student_module():
    last_err = None
    for name in MODULE_CANDIDATES:
        try:
            return importlib.import_module(name)
        except Exception as e:
            last_err = e
    raise AssertionError(
        f"Could not import any expected module {MODULE_CANDIDATES}. Last error: {last_err}"
    )


def test_stack_adt_exists_and_has_required_ops():
    m = _import_student_module()
    Stack = getattr(m, "Stack", None) or getattr(m, "MemoryStack", None)
    assert Stack is not None, "Missing Stack/MemoryStack ADT"

    s = Stack(max_size=3) if "max_size" in Stack.__init__.__code__.co_varnames else Stack(3)

    for fn in ["push", "pop", "peek", "clear", "empty", "full"]:
        assert hasattr(s, fn), f"Stack missing method: {fn}"

    assert s.empty() is True
    s.push((1, 2))
    assert s.empty() is False
    assert s.peek() == (1, 2)
    assert s.pop() == (1, 2)
    assert s.empty() is True


def test_stack_capacity_max_size_enforced():
    m = _import_student_module()
    Stack = getattr(m, "Stack", None) or getattr(m, "MemoryStack", None)
    s = Stack(max_size=2) if "max_size" in Stack.__init__.__code__.co_varnames else Stack(2)

    s.push((0, 0))
    s.push((1, 1))
    assert s.full() is True

    # Third push must not silently exceed capacity.
    with pytest.raises(Exception):
        s.push((2, 2))


def test_rp_repeat_semantics_simple():
    """RP n t repeats the next n actions t times.

    This test uses a minimal brain program and expects deterministic expansion.
    Student code should expose a parser/expander or interpreter we can call.
    """
    m = _import_student_module()

    expand = getattr(m, "expand_brain", None) or getattr(m, "expand_commands", None)
    if expand is None:
        pytest.skip("No expand_brain/expand_commands helper exposed; cannot validate RP expansion")

    cmds = ["RP 2 3", "MOVE_R", "MOVE_R", "MOVE_L"]
    expanded = expand(cmds)
    # RP 2 3 repeats next 2 actions (MOVE_R, MOVE_R) three times, then continues with MOVE_L
    assert expanded == ["MOVE_R", "MOVE_R"] * 3 + ["MOVE_L"]


def test_cw_scan_until_wall_and_bjpi_uses_last_itch_distance():
    """Validates: CW* scans until wall; BJPI jumps x based on last CW*.

    Requires student module to expose a small test harness API:
      - Maze.from_lines(lines) or load_maze_from_lines
      - VA(maze, max_steps, max_size)
      - va.exec(command)
      - va.pos or va.get_position() for internal verification (allowed for testing)

    If not available, skip.
    """
    m = _import_student_module()

    Maze = getattr(m, "Maze", None)
    VA = getattr(m, "VA", None) or getattr(m, "VirtualAnt", None)
    if Maze is None or VA is None:
        pytest.skip("Maze/VA ADTs not exposed; cannot validate CW/BJPI behavior")

    # Simple corridor with walls (#). Start at S.
    # Layout (row 1): # S . . #
    lines = [
        "#####",
        "#S..#",
        "#####",
    ]

    if hasattr(Maze, "from_lines"):
        maze = Maze.from_lines(lines)
    else:
        loader = getattr(m, "load_maze_from_lines", None)
        if loader is None:
            pytest.skip("No Maze.from_lines or load_maze_from_lines")
        maze = loader(lines)

    va = VA(maze=maze, max_steps=50, max_size=10) if "maze" in VA.__init__.__code__.co_varnames else VA(maze, 50, 10)

    # Check right: there are 2 free cells until wall.
    va.exec("CWR")
    # Bold jump should move 2 to the right.
    va.exec("BJPI")

    pos = getattr(va, "pos", None) or (va.get_position() if hasattr(va, "get_position") else None)
    if pos is None:
        pytest.skip("VA position not observable for testing")

    # Start at (1,1) -> after jump to (1,3)
    assert pos == (1, 3)


def test_max_number_of_steps_enforced():
    m = _import_student_module()
    run = getattr(m, "run", None) or getattr(m, "run_simulation", None)
    if run is None:
        pytest.skip("No run/run_simulation entrypoint exposed")

    # Provide tiny maze and a brain that would exceed max steps.
    maze_lines = [
        "#####",
        "#S..#",
        "#####",
    ]
    brain_lines = ["MOVE_R"] * 100

    result = run(maze_lines=maze_lines, brain_lines=brain_lines, max_steps=10, max_size=5)
    assert result["steps"] <= 10
