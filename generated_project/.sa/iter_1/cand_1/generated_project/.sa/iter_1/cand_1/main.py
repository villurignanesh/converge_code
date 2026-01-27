import sys
import os
from va import VirtualAnt, MAX_NUMBER_OF_STEPS, MAX_SIZE


def read_first_maze(path):
    # simple format: first non-empty block of lines until an empty line is the first maze
    with open(path, 'r') as f:
        lines = [ln.rstrip('\n') for ln in f.readlines()]
    maze = []
    for ln in lines:
        if ln.strip() == '' and len(maze) > 0:
            break
        if ln.strip() == '':
            continue
        maze.append(ln)
    if not maze:
        raise ValueError('No maze found in file')
    # ensure rectangular
    width = max(len(r) for r in maze)
    maze = [r.ljust(width, ' ') for r in maze]
    return maze


def find_entry(maze):
    for i, row in enumerate(maze):
        for j, ch in enumerate(row):
            if ch == 'E':
                return (i, j)
    # fallback: top-left free cell
    for i, row in enumerate(maze):
        for j, ch in enumerate(row):
            if ch == ' ':
                return (i, j)
    raise ValueError('No entry or free cell found')


def parse_brain_file(path):
    with open(path, 'r') as f:
        raw = [ln.strip() for ln in f.readlines()]
    # remove blank lines and comments (#)
    lines = []
    for ln in raw:
        if not ln or ln.startswith('#'):
            continue
        lines.append(ln)
    return lines


def run(maze_file, brain_file):
    maze = read_first_maze(maze_file)
    entry = find_entry(maze)
    brain = parse_brain_file(brain_file)

    output_log = os.path.splitext(brain_file)[0] + '_out.txt'

    ant = VirtualAnt(maze, entry, max_stack=MAX_SIZE, max_steps=MAX_NUMBER_OF_STEPS, output_log_path=output_log)

    # interpreter: one action per line; support RP n t which repeats the next n actions t times
    i = 0
    try:
        while i < len(brain):
            line = brain[i]
            parts = line.split()
            cmd = parts[0].upper()
            if cmd == 'RP':
                # RP n t -> repeat next n actions t times
                if len(parts) < 3:
                    # malformed, ignore
                    ant._record(f"RP_MALFORMED: {line}")
                    i += 1
                    continue
                try:
                    n = int(parts[1])
                    t = int(parts[2])
                except Exception:
                    ant._record(f"RP_BADARGS: {line}")
                    i += 1
                    continue
                # collect next n actions
                block = []
                for k in range(1, n + 1):
                    if i + k < len(brain):
                        block.append(brain[i + k])
                # execute t times
                for _ in range(t):
                    for act_line in block:
                        # guard step limit inside execute via ant._increment_step in each action
                        act = act_line.split()[0].upper()
                        if hasattr(ant, act):
                            ant.execute(act)
                        else:
                            ant._record(f"UNKNOWN_IN_RP: {act_line}")
                # skip the RP line and the n lines consumed
                i += 1 + len(block)
                continue
            else:
                # single action
                act = cmd
                if hasattr(ant, act):
                    ant.execute(act)
                else:
                    ant._record(f"UNKNOWN: {line}")
            i += 1
    except RuntimeError as e:
        ant._record(f"STOPPED: {e}")

    # save log and print summary
    ant.save_log()
    print(f"Execution finished. Output written to: {output_log}")
    print(f"STEPS={ant.steps} BOOKS_LEFT={ant.books_found} POINTS={ant.points}")


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('Usage: python3 main.py <maze_file> <brain_file>')
        sys.exit(1)
    run(sys.argv[1], sys.argv[2])
