from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from convergecode.agents.generate_validate import GenerateValidateAgent, GenerateValidateConfig, ValidationPlan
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
    use_validation_plan: bool = typer.Option(True, "--validation-plan/--no-validation-plan"),
    accept_validation: bool = typer.Option(
        False,
        "--accept-validation",
        help="Auto-accept the generated validation file without prompting.",
    ),
    overwrite_validation: bool = typer.Option(
        True,
        "--overwrite-validation/--no-overwrite-validation",
        help="If disabled, do not overwrite the accepted validation files during iterations.",
    ),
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
        Path("traces"),
        "--trace-dir",
        help="Write a JSONL trace of prompts, raw model outputs, file writes, and bash validation outputs (default: traces/).",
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
    validation_plan: ValidationPlan | None = None
    if use_validation_plan:
        validation_plan = agent.draft_validation_plan(description=description, kg=kg, out_dir=out_dir)
        agent.write_validation_file(out_dir, validation_plan)
        agent.write_spec_file(out_dir, validation_plan)
        validation_preview = (
            f"Validation command:\n{validation_plan.command}\n\n"
            f"Constraints:\n- " + "\n- ".join(validation_plan.constraints or ["(none)"]) + "\n\n"
            f"Edge cases:\n- " + "\n- ".join(validation_plan.edge_cases or ["(none)"]) + "\n\n"
            f"File path (edit before accepting):\n{validation_plan.file_path}\n\n"
            f"File content:\n{validation_plan.file_content}\n\n"
            f"Spec path (edit before accepting):\n{validation_plan.spec_path}\n\n"
            f"Spec content:\n{validation_plan.spec_content}"
        )
        if not accept_validation and not typer.confirm(f"Use this validation file?\n\n{validation_preview}"):
            raise typer.Exit(code=1)
        edited_content = (out_dir / validation_plan.file_path).read_text(encoding="utf-8")
        edited_spec = (out_dir / validation_plan.spec_path).read_text(encoding="utf-8")
        spec_data = json.loads(edited_spec)
        edge_cases = validation_plan.edge_cases
        if isinstance(spec_data, dict):
            spec_edge_cases = spec_data.get("edge_cases")
            if isinstance(spec_edge_cases, list):
                edge_cases = [str(item) for item in spec_edge_cases]
        validation_plan = ValidationPlan(
            constraints=validation_plan.constraints,
            file_path=validation_plan.file_path,
            file_content=edited_content,
            spec_path=validation_plan.spec_path,
            spec_content=edited_spec,
            edge_cases=edge_cases,
            command=validation_plan.command,
            notes=validation_plan.notes,
        )

    result = agent.run(
        description=description,
        kg=kg,
        out_dir=out_dir,
        run_command=run_cmd,
        validation_plan=validation_plan,
        overwrite_validation_files=overwrite_validation,
    )
    typer.echo(json.dumps(result, indent=2))
    raise typer.Exit(code=0 if result["status"] == "pass" else 2)


if __name__ == "__main__":
    app()

