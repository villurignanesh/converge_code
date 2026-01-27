import sys
from va import VirtualAnt, MAX_NUMBER_OF_STEPS, MAX_SIZE


def load_maze(path):
    with open(path, 'r') as f:
        lines = [l.rstrip('\n') for l in f.readlines()]
    # Allow multiple mazes separated by blank line; pick first non-empty block
    block = []
    for line in lines:
        if line.strip() == '' and block:
            break
        if line.strip() == '' and not block:
            continue
        block.append(line)
    if not block:
        return [], (0, 0)
    maze = [list(row) for row in block]
    # find entry 'E' or first '.' on border
    start = None
    for i, row in enumerate(maze):
        for j, ch in enumerate(row):
            if ch == 'E':
                start = (i, j)
                # turn entry into '.'
                maze[i][j] = '.'
                return maze, start
    # fallback: find first '.' on border
    rows = len(maze)
    cols = len(maze[0])
    for i in range(rows):
        for j in range(cols):
            if (i in (0, rows - 1) or j in (0, cols - 1)) and maze[i][j] == '.':
                return maze, (i, j)
    # otherwise use top-left
    return maze, (0, 0)


def load_brain(path):
    # Read brain file and return flat list of tokens
    tokens = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            tokens.extend(parts)
    return tokens


def expand_rp(tokens):
    # Expand RP n t semantics: when encountering 'RP', next token is n (int), next is t (int)
    # then the next n actions are repeated t times. We'll expand inline.
    out = []
    i = 0
    n_tokens = len(tokens)
    while i < n_tokens:
        tok = tokens[i]
        if tok == 'RP':
            if i + 2 >= n_tokens:
                # malformed RP, ignore
                i += 1
                continue
            try:
                n = int(tokens[i + 1])
                t = int(tokens[i + 2])
            except ValueError:
                i += 1
                continue
            # gather next n actions
            start = i + 3
            end = start + n
            block = tokens[start:end]
            if len(block) < n:
                # not enough tokens, stop
                i = n_tokens
                continue
            for _ in range(t):
                out.extend(block)
            i = end
        else:
            out.append(tok)
            i += 1
    return out


def execute_actions(ant, actions, out_log_path):
    logs = []
    step_limit = MAX_NUMBER_OF_STEPS
    for idx, act in enumerate(actions):
        if ant.steps >= step_limit:
            logs.append(f"Step limit {step_limit} reached; stopping execution")
            break
        # map action string to method calls
        logs.append(f"Executing: {act}")
        try:
            if act == 'MARK':
                ant.MARK()
            elif act == 'MOVE_F':
                ant.MOVE_F()
            elif act == 'MOVE_B':
                ant.MOVE_B()
            elif act == 'MOVE_L':
                ant.MOVE_L()
            elif act == 'MOVE_R':
                ant.MOVE_R()
            elif act == 'CWL':
                d = ant.CWL()
                logs.append(f"  CWL itch_dist={d}")
            elif act == 'CWR':
                d = ant.CWR()
                logs.append(f"  CWR itch_dist={d}")
            elif act == 'CWF':
                d = ant.CWF()
                logs.append(f"  CWF itch_dist={d}")
            elif act == 'CWB':
                d = ant.CWB()
                logs.append(f"  CWB itch_dist={d}")
            elif act == 'BJPI':
                moved = ant.BJPI()
                logs.append(f"  BJPI moved={moved}")
            elif act == 'CJPI':
                moved = ant.CJPI()
                logs.append(f"  CJPI moved={moved}")
            elif act == 'PUSH':
                ant.PUSH()
                logs.append(f"  PUSHed {(ant.x, ant.y)}")
            elif act == 'POP':
                pos = ant.POP()
                logs.append(f"  POP -> {pos}")
            elif act == 'PEEK':
                pos = ant.PEEK()
                logs.append(f"  PEEK -> {pos}")
            elif act == 'CLEAR':
                ant.CLEAR()
                logs.append("  CLEAR memory")
            elif act == 'BACKTRACK':
                moved = ant.BACKTRACK()
                logs.append(f"  BACKTRACK moved={moved}")
            else:
                logs.append(f"  Unknown action '{act}', ignored")
        except Exception as e:
            logs.append(f"  Exception during action {act}: {e}")
    # final stats
    stats = ant.stats()
    logs.append("")
    logs.append(f"FINAL STATS: books={stats['books']} points={stats['points']} steps={stats['steps']}")
    with open(out_log_path, 'w') as f:
        for line in logs:
            f.write(line + "\n")
    return logs


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 main.py <maze_file> <brain_file>")
        sys.exit(1)
    maze_file = sys.argv[1]
    brain_file = sys.argv[2]
    maze, start = load_maze(maze_file)
    actions_tokens = load_brain(brain_file)
    actions = expand_rp(actions_tokens)
    ant = VirtualAnt(maze, start, memory_max_size=MAX_SIZE)
    out_log = 'actions_log.txt'
    logs = execute_actions(ant, actions, out_log)
    # also print summary to stdout
    print('\n'.join(logs[-3:]))


if __name__ == '__main__':
    main()
