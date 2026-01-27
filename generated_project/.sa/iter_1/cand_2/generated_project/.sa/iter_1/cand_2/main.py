import sys
from va import VirtualAnt, MAX_NUMBER_OF_STEPS, MAX_SIZE


def load_maze(path):
    """Load the first maze from a maze file. Simple format: a block of lines until EOF.
    Characters: '#', ' ', 'E' (entry), 'B' (book), 'P' (puzzle), other chars treated as space.
    """
    with open(path, 'r') as f:
        lines = [ln.rstrip('\n') for ln in f.readlines() if ln.strip('\n') != '']
    if not lines:
        raise ValueError("Empty maze file")
    grid = [list(line) for line in lines]
    rows = len(grid)
    cols = max(len(r) for r in grid)
    # normalize row lengths
    for r in grid:
        if len(r) < cols:
            r.extend(' ' * (cols - len(r)))
    # find entry 'E'
    entry = None
    for i in range(rows):
        for j in range(cols):
            if grid[i][j] == 'E':
                entry = (i, j)
                grid[i][j] = ' '
                break
        if entry:
            break
    if entry is None:
        # if no explicit E, pick first non-wall cell
        for i in range(rows):
            for j in range(cols):
                if grid[i][j] != '#':
                    entry = (i, j)
                    break
            if entry:
                break
    return grid, entry


def load_brain(path):
    """Load brain as a flat list of action tokens. Supports RP n t by expanding it.
    RP n t semantics: repeat the next n actions t times.
    """
    with open(path, 'r') as f:
        tokens = []
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            tokens.extend(parts)

    # expand RP constructs
    i = 0
    expanded = []
    while i < len(tokens):
        tok = tokens[i]
        if tok == 'RP':
            if i + 2 >= len(tokens):
                # malformed RP, ignore
                i += 1
                continue
            try:
                n = int(tokens[i + 1])
                t = int(tokens[i + 2])
            except Exception:
                i += 1
                continue
            # collect next n actions (if insufficient, take what remains)
            seq = []
            j = i + 3
            for k in range(n):
                if j + k < len(tokens):
                    seq.append(tokens[j + k])
            # repeat t times
            for _ in range(t):
                expanded.extend(seq)
            # advance pointer past RP n t and the n actions
            i = i + 3 + n
        else:
            expanded.append(tok)
            i += 1
    return expanded


def run(maze_file, brain_file, out_file='output.txt'):
    maze, entry = load_maze(maze_file)
    if entry is None:
        raise RuntimeError('No entry found in maze')
    actions = load_brain(brain_file)

    ant = VirtualAnt(maze, entry, max_size=MAX_SIZE)

    # Execute actions until exhausted or step limit reached
    for a in actions:
        if ant.step_count >= ant.max_steps:
            ant._log('STOP_MAX_STEPS')
            break
        try:
            ant.perform(a)
        except RuntimeError:
            # exceeded steps inside instruction
            break

    # write output
    with open(out_file, 'w') as f:
        f.write('Action Log:\n')
        for ln in ant.action_log:
            f.write(ln + '\n')
        f.write('\nFinal Stats:\n')
        s = ant.summary()
        f.write(f"books={s['books']}\n")
        f.write(f"points={s['points']}\n")
        f.write(f"steps={s['steps']}\n")
        f.write(f"pos={s['pos']}\n")
    print(f"Wrote output to {out_file}")


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('Usage: python3 main.py <maze_file> <brain_file>')
        sys.exit(1)
    maze_file = sys.argv[1]
    brain_file = sys.argv[2]
    run(maze_file, brain_file)
