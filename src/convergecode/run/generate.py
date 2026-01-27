from __future__ import annotations

import json
import os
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
    out_dir: Path = typer.Option(Path("target_project"), "--out", "-o"),
    model: str | None = typer.Option(None, "--model", "-m"),
    base_url: str = typer.Option("https://api.openai.com/v1", "--base-url"),
    max_iters: int = typer.Option(8, "--max-iters"),
    skip_kg: bool = typer.Option(False, "--skip-kg", help="Skip KG extraction (pass empty KG)."),
    write_kg_json: Path | None = typer.Option(None, "--write-kg-json", help="Optional path to write KG JSON."),
    run_cmd: str | None = typer.Option(
        "sh ./run_all_mazes.sh",
        "--run-cmd",
        help="Command used to evaluate the project (executed in --out directory).",
    ),
    trace_dir: Path | None = typer.Option(
        Path("traces"),
        "--trace-dir",
        help="Write a JSONL trace of prompts, raw model outputs, file writes, and bash validation outputs (default: traces/).",
    ),
    sa_candidates: int = typer.Option(5, "--sa-candidates", help="Number of SA candidates per iteration."),
    sa_temperature: float = typer.Option(1.0, "--sa-temp", help="Initial SA temperature."),
    sa_alpha: float = typer.Option(0.85, "--sa-alpha", help="SA cooling rate per iteration."),
    sa_min_temperature: float = typer.Option(0.01, "--sa-min-temp", help="Minimum SA temperature."),
    include_agent_behavior: bool = typer.Option(
        True,
        "--agent-behavior/--no-agent-behavior",
        help="Include agent behavior templates in generation prompts.",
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

    model_name = model or os.getenv("LLM_MODEL", "gpt-5-mini")
    agent = GenerateValidateAgent(
        OpenAIChatModel(model_name=model_name, base_url=base_url),
        LocalEnvironment(),
        config=GenerateValidateConfig(
            max_iters=max_iters,
            trace_dir=trace_dir,
            sa_candidates_per_iter=sa_candidates,
            sa_temperature=sa_temperature,
            sa_alpha=sa_alpha,
            sa_min_temperature=sa_min_temperature,
            include_agent_behavior_templates=include_agent_behavior,
        ),
    )
    result = agent.run(
        description=description,
        kg=kg,
        out_dir=out_dir,
        run_command=run_cmd,
    )
    typer.echo(json.dumps(result, indent=2))
    raise typer.Exit(code=0 if result["status"] == "pass" else 2)


if __name__ == "__main__":
    app()

