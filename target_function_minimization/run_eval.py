from __future__ import annotations

from pathlib import Path

import typer

from evaluator import evaluate

app = typer.Typer(add_completion=False)


@app.command()
def main(program_path: Path = typer.Argument(Path("initial_program.py"))) -> None:
    result = evaluate(str(program_path))
    combined_score = float(result.metrics.get("combined_score", 0.0))
    print(f"COMBINED_SCORE: {combined_score}")


if __name__ == "__main__":
    app()
