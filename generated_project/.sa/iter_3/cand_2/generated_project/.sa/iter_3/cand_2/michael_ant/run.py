import sys
from .brain import BrainProgram, Command
from .va import VirtualAnt, MAX_NUMBER_OF_STEPS


def load_first_maze(path: str):
    # simple format: first non-empty block of lines (until blank) is the first maze
    with open(path, 'r') as f:
        lines = [ln.rstrip('\n') for ln in f]
    block = []
    for ln in lines:
        if ln.strip() == '' and block:
            break
        if ln.strip() == '':
            continue
        block.append(ln)
    if not block:
        raise ValueError('no maze found in file')
    return block


def execute_program(maze_file: str, brain_file: str, out_path: str = 'output.txt'):
    maze = load_first_maze(maze_file)
    brain = BrainProgram.from_file(brain_file)
    # expand RP if any
    brain.expand()
    ant = VirtualAnt(maze)

    logs = []

    def exec_cmd(cmd: Command):
        name = cmd.name.upper()
        args = cmd.args
        logs.append(f"EXEC {name} {args}")
        if name == 'MARK':
            ant.mark()
        elif name == 'MOVE_F':
            ant.move_f()
        elif name == 'MOVE_B':
            ant.move_b()
        elif name == 'MOVE_L':
            ant.move_l()
        elif name == 'MOVE_R':
            ant.move_r()
        elif name == 'CWL':
            ant.cwl()
        elif name == 'CWR':
            ant.cwr()
        elif name == 'CWF':
            ant.cwf()
        elif name == 'CWB':
            ant.cwb()
        elif name == 'BJPI':
            ant.bjpi()
        elif name == 'CJPI':
            ant.cjpi()
        elif name == 'PUSH':
            ant.push()
        elif name == 'POP':
            try:
                ant.pop()
            except Exception as e:
                logs.append(f"POP_ERROR: {e}")
        elif name == 'PEEK':
            try:
                ant.peek()
            except Exception as e:
                logs.append(f"PEEK_ERROR: {e}")
        elif name == 'CLEAR':
            ant.clear_memory()
        elif name == 'BACKTRACK':
            # default uses pop if available
            try:
                ant.backtrack(use_peek=False)
            except Exception as e:
                logs.append(f"BACKTRACK_ERROR: {e}")
        else:
            logs.append(f"UNKNOWN_CMD {name}")

    steps_limit = MAX_NUMBER_OF_STEPS
    steps = 0
    for c in brain:
        if steps >= steps_limit:
            logs.append('STEP_LIMIT_REACHED')
            break
        exec_cmd(c)
        steps += 1
    # final stats
    stats = {
        'books_found': ant.books_found,
        'puzzle_points': ant.puzzle_points,
        'steps': ant.steps
    }
    with open(out_path, 'w') as f:
        for l in logs:
            f.write(l + '\n')
        f.write('\n')
        f.write('STATS:\n')
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")
    return stats


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) < 2:
        print('Usage: python -m michael_ant.run <maze_file> <brain_file>')
        return 2
    maze_file, brain_file = argv[0], argv[1]
    stats = execute_program(maze_file, brain_file, out_path='output.txt')
    print('Done. Wrote output.txt')
    print(stats)
    return 0


if __name__ == '__main__':
    sys.exit(main())
