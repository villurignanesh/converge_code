from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from convergecode.agents.generate_validate import GenerateValidateAgent, GenerateValidateConfig
from convergecode.environments.local import LocalEnvironment
from convergecode.kg_extraction import build_kg
from convergecode.models.openai_chat import OpenAIChatModel
from convergecode.utils.env import load_env_file


app = typer.Typer(add_completion=False)


@app.command()
def main(
    description_file: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    out_dir: Path = typer.Option(Path("generated_project"), "--out", "-o"),
    model: str = typer.Option("gpt-5.2", "--model", "-m"),
    base_url: str = typer.Option("https://api.openai.com/v1", "--base-url"),
    max_iters: int = typer.Option(8, "--max-iters"),
    skip_kg: bool = typer.Option(False, "--skip-kg", help="Skip KG extraction (pass empty KG)."),
    write_kg_json: Path | None = typer.Option(None, "--write-kg-json", help="Optional path to write KG JSON."),
    validate_cmd: list[str] = typer.Option(
        None,
        "--validate-cmd",
        help="(Deprecated) Validation command to run. If provided, must be a single command.",
    ),
    run_cmd: str | None = typer.Option(
        None,
        "--run-cmd",
        help="Command used to validate the generated project (executed in --out directory). "
        "If omitted, the model must provide `run_command` in its plan JSON.",
    ),
    trace_dir: Path | None = typer.Option(
        None,
        "--trace-dir",
        help="If set, write a JSONL trace of prompts, raw model outputs, file writes, and bash validation outputs.",
    ),
) -> Any:
    load_env_file()
    description = description_file.read_text(encoding="utf-8", errors="ignore")
    out_dir.mkdir(parents=True, exist_ok=True)
    kg: dict[str, Any] | None = None if skip_kg else build_kg(description)
    if not skip_kg:
        (out_dir / "kg.json").write_text(json.dumps(kg, indent=2), encoding="utf-8")
    if write_kg_json:
        write_kg_json.write_text(json.dumps(kg, indent=2), encoding="utf-8")

    if validate_cmd and len(validate_cmd) > 1:
        raise typer.BadParameter("--validate-cmd is deprecated; provide only one command or use --run-cmd.")
    if validate_cmd and not run_cmd:
        run_cmd = validate_cmd[0]

    agent = GenerateValidateAgent(
        OpenAIChatModel(model_name=model, base_url=base_url),
        LocalEnvironment(),
        config=GenerateValidateConfig(max_iters=max_iters, trace_dir=trace_dir),
    )
    result = agent.run(description=description, kg=kg, out_dir=out_dir, run_command=run_cmd)
    typer.echo(json.dumps(result, indent=2))
    raise typer.Exit(code=0 if result["status"] == "pass" else 2)


if __name__ == "__main__":
    app()

