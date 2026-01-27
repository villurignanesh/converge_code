import sys
from michael_ant.brain import parse_brain, expand_rp
from michael_ant.va import VirtualAnt, MAX_NUMBER_OF_STEPS

OUTPUT_FILE = "output.txt"


def run(maze_path: str, brain_path: str):
    # Load maze (not used heavily in this minimal implementation)
    try:
        with open(maze_path, "r", encoding="utf-8") as f:
            maze_text = f.read()
    except FileNotFoundError:
        maze_text = ""

    brain = parse_brain(brain_path)
    commands = expand_rp(brain.commands)

    ant = VirtualAnt()

    steps = 0
    books = 0
    points = 0
    log_lines = []

    for cmd in commands:
        if steps >= MAX_NUMBER_OF_STEPS:
            log_lines.append(f"STOP: reached MAX_NUMBER_OF_STEPS={MAX_NUMBER_OF_STEPS}")
            break
        name = cmd.name
        args = cmd.args
        log_lines.append(f"EXEC {name} {args}")
        # Minimal execution semantics
        if name == "MARK":
            ant.mark()
        elif name == "MOVE_F":
            ant.move_f()
        elif name == "MOVE_B":
            ant.move_b()
        elif name == "MOVE_L":
            ant.move_l()
        elif name == "MOVE_R":
            ant.move_r()
        elif name == "PUSH":
            try:
                ant.push()
            except Exception as e:
                log_lines.append(f"ERROR PUSH: {e}")
        elif name == "POP":
            try:
                pos = ant.pop()
                log_lines.append(f"POP -> {pos}")
            except Exception as e:
                log_lines.append(f"ERROR POP: {e}")
        elif name == "PEEK":
            try:
                pos = ant.peek()
                log_lines.append(f"PEEK -> {pos}")
            except Exception as e:
                log_lines.append(f"ERROR PEEK: {e}")
        elif name == "CLEAR":
            ant.clear_memory()
        elif name == "CWL":
            # Fake sensing: set itch distance based on simple heuristic: count empty spaces until 'wall' in maze.
            # For minimal implementation, set to 3.
            ant.set_itch("L", 3)
        elif name == "CWR":
            ant.set_itch("R", 2)
        elif name == "CWF":
            ant.set_itch("F", 4)
        elif name == "CWB":
            ant.set_itch("B", 1)
        elif name == "BJPI":
            ant.bjpi()
        elif name == "CJPI":
            ant.cjpi()
        elif name == "BACKTRACK":
            # Try to pop and move there
            try:
                pos = ant.pop()
                ant.backtrack(pos)
            except Exception as e:
                log_lines.append(f"ERROR BACKTRACK: {e}")
        # Increment steps for any command executed (conservative)
        steps += 1
        ant.steps = steps

    # Final stats
    stats = [f"books={books}", f"points={points}", f"steps={steps}"]

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        out.write("\n".join(log_lines) + "\n")
        out.write("FINAL_STATS:\n")
        out.write(" ".join(stats) + "\n")

    print("Wrote", OUTPUT_FILE)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python main.py <maze file> <brain file>")
        sys.exit(2)
    maze_path = sys.argv[1]
    brain_path = sys.argv[2]
    run(maze_path, brain_path)
