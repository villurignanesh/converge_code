import sys
from michael_ant.brain import BrainProgram
from michael_ant.va import MAX_SIZE, MAX_NUMBER_OF_STEPS


def main(argv):
    if len(argv) < 4:
        print("Usage: python run_demo.py <brain_file> <maze_file> <out_file>")
        return 2
    brain_file = argv[1]
    maze_file = argv[2]
    out_file = argv[3]

    bp = BrainProgram.from_file(brain_file)
    # Write a simple log: list of expanded commands and some constants
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"MAX_SIZE={MAX_SIZE}\n")
        f.write(f"MAX_NUMBER_OF_STEPS={MAX_NUMBER_OF_STEPS}\n")
        f.write("# Expanded brain program commands:\n")
        for c in bp.commands:
            args = " ".join(c.args) if c.args else ""
            f.write(f"{c.name} {args}\n")
    print(f"Demo run completed. Wrote expanded brain and constants to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
