from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import typer

from convergecode.agents.generate_validate import GenerateValidateAgent, GenerateValidateConfig
from convergecode.config import OptimizerConfig
from convergecode.environments.local import LocalEnvironment
from convergecode.kg_extraction import build_kg
from convergecode.models.openai_chat import OpenAIChatModel
from convergecode.utils.env import load_env_file


app = typer.Typer(add_completion=False)


def _circle_packing_run_cmd(log_path: str) -> str:
    log_dir = Path(log_path).parent
    mkdir_cmd = f"mkdir -p {log_dir}" if str(log_dir) != "." else ":"
    return (
        f"{mkdir_cmd} && "
        f"python - <<'PY' > {log_path} 2>&1\n"
        "from evaluator import evaluate\n"
        "metrics = evaluate('initial_program.py')\n"
        "print(f\"SCORE: {metrics['combined_score']}\")\n"
        "print(f\"SUM_RADII: {metrics['sum_radii']}\")\n"
        "print(f\"TARGET_RATIO: {metrics['target_ratio']}\")\n"
        "print(f\"VALIDITY: {metrics['validity']}\")\n"
        "PY"
    )


def _profile_defaults(profile: str) -> dict[str, Any]:
    base = GenerateValidateConfig()
    defaults = {
        "generate_validate": {
            "target_file_path": base.target_file_path,
            "output_log_path": base.output_log_path,
            "score_regex": base.score_regex,
            "maze_examples_path": base.maze_examples_path,
            "run_cmd": "sh ./run_all_mazes.sh",
            "max_possible_score": None,
        },
        "circle_packing": {
            "target_file_path": "initial_program.py",
            "output_log_path": "outputs/run.log",
            "score_regex": r"SCORE:\s*([0-9]+(?:\.[0-9]+)?)",
            "maze_examples_path": base.maze_examples_path,
            "run_cmd": None,
            "max_possible_score": None,
        },
    }
    return defaults.get(profile, defaults["generate_validate"])


@app.command()
def main(
    description_file: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    out_dir: Path = typer.Option(Path("target_maze_project"), "--out", "-o"),
    model: str | None = typer.Option(None, "--model", "-m"),
    base_url: str = typer.Option("https://api.openai.com/v1", "--base-url"),
    max_iters: int = typer.Option(GenerateValidateConfig().max_iters, "--max-iters"),
    prompt_profile: str = typer.Option(GenerateValidateConfig().prompt_profile, "--prompt-profile"),
    target_file_path: str | None = typer.Option(None, "--target-file-path"),
    output_log_path: str | None = typer.Option(None, "--output-log-path"),
    score_regex: str | None = typer.Option(None, "--score-regex"),
    max_possible_score: float | None = typer.Option(None, "--max-possible-score"),
    maze_examples_path: str | None = typer.Option(None, "--maze-examples-path"),
    skip_kg: bool = typer.Option(False, "--skip-kg", help="Skip KG extraction (pass empty KG)."),
    write_kg_json: Path | None = typer.Option(None, "--write-kg-json", help="Optional path to write KG JSON."),
    run_cmd: str | None = typer.Option(
        None,
        "--run-cmd",
        help="Command used to evaluate the project (executed in --out directory).",
    ),
    trace_dir: Path | None = typer.Option(
        Path("traces"),
        "--trace-dir",
        help="Write a JSONL trace of prompts, raw model outputs, file writes, and bash validation outputs (default: traces/).",
    ),
    sa_candidates: int = typer.Option(
        GenerateValidateConfig().optimizer.sa_candidates_per_iter,
        "--sa-candidates",
        help="Number of SA candidates per iteration.",
    ),
    greedy_candidates: int = typer.Option(
        GenerateValidateConfig().optimizer.greedy_candidates_per_iter,
        "--greedy-candidates",
        help="Number of greedy candidates per iteration.",
    ),
    sa_temperature: float = typer.Option(
        GenerateValidateConfig().optimizer.sa_temperature,
        "--sa-temp",
        help="Initial SA temperature.",
    ),
    sa_alpha: float = typer.Option(
        GenerateValidateConfig().optimizer.sa_alpha,
        "--sa-alpha",
        help="SA cooling rate per iteration.",
    ),
    sa_min_temperature: float = typer.Option(
        GenerateValidateConfig().optimizer.sa_min_temperature,
        "--sa-min-temp",
        help="Minimum SA temperature.",
    ),
    include_agent_behavior: bool = typer.Option(
        False,
        "--agent-behavior/--no-agent-behavior",
        help="Include agent behavior templates in generation prompts.",
    ),
) -> Any:
    load_env_file()
    profile_defaults = _profile_defaults(prompt_profile)
    target_file_path = target_file_path or profile_defaults["target_file_path"]
    output_log_path = output_log_path or profile_defaults["output_log_path"]
    score_regex = score_regex or profile_defaults["score_regex"]
    maze_examples_path = maze_examples_path or profile_defaults["maze_examples_path"]
    if run_cmd is None:
        if prompt_profile == "circle_packing":
            run_cmd = _circle_packing_run_cmd(output_log_path)
        else:
            run_cmd = profile_defaults["run_cmd"]
    if max_possible_score is None:
        max_possible_score = profile_defaults["max_possible_score"]
    description = description_file.read_text(encoding="utf-8", errors="ignore")
    out_dir.mkdir(parents=True, exist_ok=True)
    kg: dict[str, Any] | None = None
    kg_path = out_dir / "kg.json"
    if not skip_kg:
        if kg_path.exists():
            kg = json.loads(kg_path.read_text(encoding="utf-8", errors="ignore"))
        else:
            kg = build_kg(description)
            kg_path.write_text(json.dumps(kg, indent=2), encoding="utf-8")
        if write_kg_json and not write_kg_json.exists():
            write_kg_json.write_text(json.dumps(kg, indent=2), encoding="utf-8")

    model_name = model or os.getenv("LLM_MODEL", "gpt-5-mini")
    agent = GenerateValidateAgent(
        OpenAIChatModel(model_name=model_name, base_url=base_url),
        LocalEnvironment(),
        config=GenerateValidateConfig(
            max_iters=max_iters,
            trace_dir=trace_dir,
            include_agent_behavior_templates=include_agent_behavior,
            prompt_profile=prompt_profile,
            target_file_path=target_file_path,
            output_log_path=output_log_path,
            score_regex=score_regex,
            max_possible_score=max_possible_score,
            maze_examples_path=maze_examples_path,
            optimizer=OptimizerConfig(
                sa_candidates_per_iter=sa_candidates,
                greedy_candidates_per_iter=greedy_candidates,
                sa_temperature=sa_temperature,
                sa_alpha=sa_alpha,
                sa_min_temperature=sa_min_temperature,
            ),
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

