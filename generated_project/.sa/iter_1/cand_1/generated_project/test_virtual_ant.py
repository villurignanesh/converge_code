import os
from virtual_ant import run, MemoryStack, load_first_maze, VirtualAnt, parse_brain


def test_stack_basic():
    s = MemoryStack(2)
    assert s.empty()
    assert s.push((1, 2))
    assert s.push((3, 4))
    assert s.full()
    assert not s.push((5, 6))
    assert s.peek() == (3, 4)
    assert s.pop() == (3, 4)
    assert s.pop() == (1, 2)
    assert s.pop() is None


def test_rp_and_step_limit(tmp_path):
    maze_path = os.path.join(os.path.dirname(__file__), 'maze_examples.txt')
    brain = tmp_path / 'brain.txt'
    outp = tmp_path / 'out.txt'
    brain.write_text('RP 2 10\nMOVE_R\nMOVE_L\n', encoding='utf-8')
    stats = run(maze_path, str(brain), str(outp), max_steps=5, max_size=10)
    assert stats['steps'] == 5
    assert outp.exists()


def test_bjpi_without_itch_no_crash(tmp_path):
    maze_path = os.path.join(os.path.dirname(__file__), 'maze_examples.txt')
    brain = tmp_path / 'brain.txt'
    outp = tmp_path / 'out.txt'
    brain.write_text('BJPI\nCJPI\nBACKTRACK\n', encoding='utf-8')
    stats = run(maze_path, str(brain), str(outp), max_steps=10, max_size=10)
    assert stats['steps'] == 3


def test_book_required_for_puzzle(tmp_path):
    # Use first maze: entry near middle; puzzle digits exist.
    maze = load_first_maze(os.path.join(os.path.dirname(__file__), 'maze_examples.txt'))
    ant = VirtualAnt(maze=maze, max_steps=100, max_size=10)
    # Move to a puzzle '3' in first maze without collecting a book: from E at (5,1)
    # Path: right to corridor then down/up etc; easiest: move down to wall? We'll just attempt to step onto '3' by known coordinates.
    ant.pos = (5, 4)  # this is '3' in maze1 row 5 col 4 (0-based)
    ant._on_enter_cell()
    assert ant.points == 0
    # Give a book and re-enter a puzzle cell
    ant._available_books = 1
    ant.pos = (3, 5)  # '2'
    ant._on_enter_cell()
    assert ant.points == 2
