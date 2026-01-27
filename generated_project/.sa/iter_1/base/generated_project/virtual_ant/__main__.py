import argparse
from .runner import run


def main() -> int:
    p = argparse.ArgumentParser(
        prog="python -m virtual_ant",
        description="Michael: The Curious Ant (Virtual Ant)"
    )
    p.add_argument("maze_file")
    p.add_argument("brain_file")
    p.add_argument("output_file")
    p.add_argument("--max-steps", type=int, default=10_000)
    p.add_argument("--max-size", type=int, default=1_024)
    args = p.parse_args()

    stats = run(
        args.maze_file,
        args.brain_file,
        args.output_file,
        max_steps=args.max_steps,
        max_size=args.max_size,
    )

    # Print final stats (required)
    print(f"books={stats['books']} points={stats['points']} steps={stats['steps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
