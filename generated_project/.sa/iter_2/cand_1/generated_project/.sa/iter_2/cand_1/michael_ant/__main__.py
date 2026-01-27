import sys
from .brain import load_brain_file, expand_rp
from .va import VirtualAnt, MAX_NUMBER_OF_STEPS


def read_maze_file(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip('\n') for line in f]


def run(maze_path: str, brain_path: str, out_path: str):
    maze = read_maze_file(maze_path)
    commands = load_brain_file(brain_path)
    commands = expand_rp(commands)
    ant = VirtualAnt(maze)

    executed = []
    steps = 0
    # Minimal execution: apply each command once until step limit
    for cmd in commands:
        if steps >= MAX_NUMBER_OF_STEPS:
            break
        # apply by name
        ant.apply_command(cmd.name)
        executed.append(cmd.name)
        steps = ant.steps
        # ensure we don't loop forever in case commands don't increment steps
        if steps >= MAX_NUMBER_OF_STEPS:
            break
    # produce a simple output file
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Executed actions:\n")
        for a in executed:
            f.write(a + "\n")
        f.write("\nFinal stats:\n")
        f.write(f"books={ant.books_found}\n")
        f.write(f"points={ant.points}\n")
        f.write(f"steps={ant.steps}\n")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python -m michael_ant <maze_file> <brain_file> <output_file>")
        sys.exit(1)
    maze_file = sys.argv[1]
    brain_file = sys.argv[2]
    out_file = sys.argv[3]
    run(maze_file, brain_file, out_file)
