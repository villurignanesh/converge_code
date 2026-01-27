from __future__ import annotations

import json
import math
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from convergecode import Environment, Model
from convergecode.models.openai_chat import _extract_json_payload
from convergecode.prompts import get_prompt_template, render_prompt
from convergecode.utils.trace import TraceWriter


@dataclass(frozen=True)
class GenerateValidateConfig:
    max_iters: int = 8
    validate_timeout_s: int = 120
    trace_dir: Path | None = Path("traces")
    sa_candidates_per_iter: int = 3
    sa_temperature: float = 1.0
    sa_alpha: float = 0.85
    sa_min_temperature: float = 0.01
    sa_use_full_validation: bool = True
    include_agent_behavior_templates: bool = True


@dataclass(frozen=True)
class ValidationPlan:
    constraints: list[str]
    file_path: str
    file_content: str
    spec_path: str
    spec_content: str
    edge_cases: list[str]
    command: str
    notes: str = ""


def _default_validation_commands() -> list[str]:
    return []


def _normalize_command(command: str) -> str:
    if "python -m pytest" in command:
        return command
    return re.sub(r"(^|[;&]\s*|&&\s*)pytest(\s|$)", r"\1python -m pytest\2", command)


class GenerateValidateAgent:
    """Iteratively generates code and repairs it until validations pass."""

    def __init__(self, model: Model, env: Environment, *, config: GenerateValidateConfig | None = None) -> None:
        self.model = model
        self.env = env
        self.config = config or GenerateValidateConfig()
        self.messages: list[dict[str, str]] = []
        self._trace = TraceWriter(self.config.trace_dir) if self.config.trace_dir else None

    def run(
        self,
        *,
        description: str,
        kg: dict[str, Any] | None,
        out_dir: Path,
        run_command: str | None = None,
        validation_plan: ValidationPlan | None = None,
        overwrite_validation_files: bool = True,
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        commands = _default_validation_commands()
        feedback = ""
        if self._trace:
            self._trace.write(
                "run_start",
                {
                    "out_dir": str(out_dir),
                    "run_command_override": run_command or "",
                },
            )

        for i in range(1, self.config.max_iters + 1):
            if self._trace:
                self._trace.write(
                    "iteration_start",
                    {"iteration": i, "previous_feedback": feedback},
                )
            if self.config.sa_candidates_per_iter > 1:
                plan, validation, effective_run = self._run_with_annealing(
                    description=description,
                    kg=kg,
                    out_dir=out_dir,
                    feedback=feedback,
                    iteration=i,
                    validation_plan=validation_plan,
                    run_command=run_command,
                    overwrite_validation_files=overwrite_validation_files,
                )
            else:
                plan = self._generate(
                    description=description,
                    kg=kg,
                    out_dir=out_dir,
                    feedback=feedback,
                    iteration=i,
                    validation_plan=validation_plan,
                )
                self._apply_plan(out_dir, plan, validation_plan)
                if validation_plan and overwrite_validation_files:
                    self._write_validation_file(out_dir, validation_plan)
                    self._write_spec_file(out_dir, validation_plan)
                self._ensure_pytest_import_path(out_dir)
                effective_run = (
                    run_command
                    or (validation_plan.command if validation_plan else "")
                    or str(plan.get("run_command", "")).strip()
                )
                if not effective_run:
                    raise ValueError("Missing run command. Provide --run-cmd or include run_command in the plan JSON.")
                validation = self._preflight_validate(out_dir, validation_plan)
                if validation.get("ok"):
                    validation = self._validate(out_dir, [effective_run])
            verdict = self._judge(description=description, validation=validation, out_dir=out_dir, iteration=i)
            if verdict["status"] == "pass":
                if self._trace:
                    self._trace.write("run_end", {"status": "pass", "iteration": i})
                return {
                    "status": "pass",
                    "iteration": i,
                    "plan": plan,
                    "run_command": effective_run,
                    "validation": validation,
                    "verdict": verdict,
                }
            feedback = verdict["feedback"]

        if self._trace:
            self._trace.write("run_end", {"status": "fail", "iteration": self.config.max_iters})
        return {"status": "fail", "iteration": self.config.max_iters, "validation": validation, "verdict": verdict}

    def draft_validation_plan(
        self,
        *,
        description: str,
        kg: dict[str, Any] | None,
        out_dir: Path,
    ) -> ValidationPlan:
        system = render_prompt("generate_validate", "validation_plan_system")
        user = render_prompt(
            "generate_validate",
            "validation_plan_user",
            task=description,
            kg=kg or {},
            out_dir=str(out_dir),
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        raw_msg = self.model.query(messages)
        raw = raw_msg["content"]
        if self._trace:
            self._trace.write(
                "llm_validation_plan",
                {
                    "messages": messages,
                    "raw_response": raw,
                },
            )
        plan = _extract_json_payload(raw)
        constraints = plan.get("constraints", [])
        if not isinstance(constraints, list):
            raise ValueError("Validation plan constraints must be a list.")
        validation_file = plan.get("validation_file", {})
        if not isinstance(validation_file, dict):
            raise ValueError("Validation plan must include validation_file.")
        spec_file = plan.get("spec_file", {})
        if not isinstance(spec_file, dict):
            raise ValueError("Validation plan must include spec_file.")
        file_path = str(validation_file.get("path", "")).strip()
        file_content = str(validation_file.get("content", ""))
        spec_path = str(spec_file.get("path", "")).strip()
        spec_content = str(spec_file.get("content", ""))
        edge_cases = plan.get("edge_cases", [])
        if not isinstance(edge_cases, list):
            raise ValueError("Validation plan edge_cases must be a list.")
        command = str(plan.get("command", "")).strip()
        notes = str(plan.get("notes", "")).strip()
        if not file_path or not spec_path or not command:
            raise ValueError("Validation plan must include file path, spec path, and command.")
        if self._trace:
            self._trace.write(
                "validation_plan_parsed",
                {
                    "n_constraints": len(constraints),
                    "file_path": file_path,
                    "spec_path": spec_path,
                    "command": command,
                    "notes": notes,
                },
            )
        return ValidationPlan(
            constraints=[str(c) for c in constraints],
            file_path=file_path,
            file_content=file_content,
            spec_path=spec_path,
            spec_content=spec_content,
            edge_cases=[str(c) for c in edge_cases],
            command=command,
            notes=notes,
        )

    def reformat_validation_spec(self, raw_spec: str, error: Exception) -> str:
        messages = [
            {"role": "system", "content": render_prompt("generate_validate", "validation_spec_reformat_system")},
            {
                "role": "user",
                "content": render_prompt(
                    "generate_validate",
                    "validation_spec_reformat_user",
                    error=str(error),
                    content=raw_spec,
                ),
            },
        ]
        raw_msg = self.model.query(messages)
        raw = raw_msg["content"]
        if self._trace:
            self._trace.write(
                "llm_validation_spec_reformat",
                {
                    "messages": messages,
                    "raw_response": raw,
                },
            )
        return raw

    def _generate(
        self,
        *,
        description: str,
        kg: dict[str, Any] | None,
        out_dir: Path,
        feedback: str,
        iteration: int,
        validation_plan: ValidationPlan | None,
        candidate_id: int | None = None,
        total_candidates: int | None = None,
    ) -> dict[str, Any]:
        system = render_prompt("generate_validate", "generate_system")
        agent_behavior_templates: dict[str, str] = {}
        if self.config.include_agent_behavior_templates:
            agent_behavior_templates = {
                "system_template": get_prompt_template("agent_behavior", "system_template"),
                "instance_template": get_prompt_template("agent_behavior", "instance_template"),
                "action_observation_template": get_prompt_template("agent_behavior", "action_observation_template"),
                "format_error_template": get_prompt_template("agent_behavior", "format_error_template"),
                "timeout_template": get_prompt_template("agent_behavior", "timeout_template"),
            }
        user = render_prompt(
            "generate_validate",
            "generate_user",
            task=description,
            kg=kg or {},
            out_dir=str(out_dir),
            iteration=iteration,
            candidate_id=candidate_id,
            total_candidates=total_candidates,
            previous_feedback=feedback,
            validation_constraints=validation_plan.constraints if validation_plan else [],
            validation_spec=validation_plan.spec_content if validation_plan else "",
            validation_edge_cases=validation_plan.edge_cases if validation_plan else [],
            validation_command=validation_plan.command if validation_plan else "",
            agent_behavior_templates=agent_behavior_templates,
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        raw_msg = self.model.query(messages)
        raw = raw_msg["content"]
        if self._trace:
            self._trace.write(
                "llm_generate",
                {
                    "iteration": iteration,
                    "messages": messages,
                    "raw_response": raw,
                },
            )
        plan = _extract_json_payload(raw)
        if self._trace:
            self._trace.write(
                "plan_parsed",
                {
                    "iteration": iteration,
                    "n_files": len(plan.get("files", []) if isinstance(plan.get("files"), list) else []),
                    "notes": plan.get("notes", ""),
                },
            )
        return plan

    def _write_validation_file(self, out_dir: Path, validation_plan: ValidationPlan) -> None:
        rel = validation_plan.file_path.lstrip("/").strip()
        if not rel:
            raise ValueError("Validation file path is empty.")
        target = (out_dir / rel).resolve()
        if out_dir.resolve() not in target.parents and target != out_dir.resolve():
            raise ValueError(f"Refusing to write outside out_dir: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        content = validation_plan.file_content
        if "\n" not in content and "\\n" in content:
            content = content.replace("\\n", "\n")
        Path(target).write_text(content, encoding="utf-8")
        if self._trace:
            self._trace.write("validation_file_written", {"path": rel})

    def _write_spec_file(self, out_dir: Path, validation_plan: ValidationPlan) -> None:
        rel = validation_plan.spec_path.lstrip("/").strip()
        if not rel:
            raise ValueError("Spec file path is empty.")
        target = (out_dir / rel).resolve()
        if out_dir.resolve() not in target.parents and target != out_dir.resolve():
            raise ValueError(f"Refusing to write outside out_dir: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text(validation_plan.spec_content, encoding="utf-8")
        if self._trace:
            self._trace.write("validation_spec_written", {"path": rel})

    def write_validation_file(self, out_dir: Path, validation_plan: ValidationPlan) -> None:
        self._write_validation_file(out_dir, validation_plan)

    def write_spec_file(self, out_dir: Path, validation_plan: ValidationPlan) -> None:
        self._write_spec_file(out_dir, validation_plan)

    def _apply_plan(self, out_dir: Path, plan: dict[str, Any], validation_plan: ValidationPlan | None) -> None:
        self._apply_plan_to_dir(out_dir, plan, validation_plan)

    def _apply_plan_to_dir(
        self,
        target_dir: Path,
        plan: dict[str, Any],
        validation_plan: ValidationPlan | None,
    ) -> None:
        files = plan.get("files", [])
        if not isinstance(files, list) or not files:
            raise ValueError("Plan JSON must contain non-empty 'files' list.")
        written: list[str] = []
        for f in files:
            rel = str(f.get("path", "")).lstrip("/").strip()
            content = f.get("content", "")
            if not rel:
                raise ValueError("File entry missing path.")
            if self._is_non_validation_test_file(rel, validation_plan):
                continue
            target = (target_dir / rel).resolve()
            if target_dir.resolve() not in target.parents and target != target_dir.resolve():
                raise ValueError(f"Refusing to write outside out_dir: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            Path(target).write_text(str(content), encoding="utf-8")
            written.append(rel)
        if self._trace:
            self._trace.write("files_written", {"paths": written})

    def _ensure_pytest_import_path(self, out_dir: Path) -> None:
        conftest = out_dir / "conftest.py"
        if conftest.exists():
            return
        src_dirs = sorted({p.resolve() for p in out_dir.rglob("src") if p.is_dir()})
        if not src_dirs:
            return
        entries = ",\n".join(f"    {p.as_posix()!r}" for p in src_dirs)
        content = (
            "from __future__ import annotations\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "ROOT = Path(__file__).resolve().parent\n"
            "SRC_DIRS = [\n"
            f"{entries}\n"
            "]\n"
            "for src in SRC_DIRS:\n"
            "    if src not in sys.path:\n"
            "        sys.path.insert(0, src)\n"
        )
        conftest.write_text(content, encoding="utf-8")
        if self._trace:
            self._trace.write("conftest_written", {"path": "conftest.py"})

    def _run_with_annealing(
        self,
        *,
        description: str,
        kg: dict[str, Any] | None,
        out_dir: Path,
        feedback: str,
        iteration: int,
        validation_plan: ValidationPlan | None,
        run_command: str | None,
        overwrite_validation_files: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        iter_dir = out_dir / ".sa" / f"iter_{iteration}"
        base_dir = iter_dir / "base"
        if iter_dir.exists():
            shutil.rmtree(iter_dir)
        iter_dir.mkdir(parents=True, exist_ok=True)
        self._copy_tree(out_dir, base_dir)
        temperature = self._sa_temperature(iteration)
        accepted = None
        accepted_score = None
        accepted_validation: dict[str, Any] | None = None
        accepted_plan: dict[str, Any] | None = None
        accepted_run = ""
        for candidate_id in range(self.config.sa_candidates_per_iter):
            candidate_dir = iter_dir / f"cand_{candidate_id}"
            self._copy_tree(base_dir, candidate_dir)
            plan = self._generate(
                description=description,
                kg=kg,
                out_dir=candidate_dir,
                feedback=feedback,
                iteration=iteration,
                validation_plan=validation_plan,
                candidate_id=candidate_id,
                total_candidates=self.config.sa_candidates_per_iter,
            )
            self._apply_plan_to_dir(candidate_dir, plan, validation_plan)
            if validation_plan and overwrite_validation_files:
                self._write_validation_file(candidate_dir, validation_plan)
                self._write_spec_file(candidate_dir, validation_plan)
            self._ensure_pytest_import_path(candidate_dir)
            effective_run = (
                run_command
                or (validation_plan.command if validation_plan else "")
                or str(plan.get("run_command", "")).strip()
            )
            if not effective_run:
                raise ValueError("Missing run command. Provide --run-cmd or include run_command in the plan JSON.")
            validation = self._preflight_validate(candidate_dir, validation_plan)
            if validation.get("ok") and self.config.sa_use_full_validation:
                validation = self._validate(candidate_dir, [effective_run])
            score = self._score_validation(validation)
            if self._trace:
                self._trace.write(
                    "sa_candidate",
                    {
                        "iteration": iteration,
                        "candidate_id": candidate_id,
                        "score": score,
                        "temperature": temperature,
                        "run_command": effective_run,
                    },
                )
            if accepted is None:
                accepted = candidate_id
                accepted_score = score
                accepted_validation = validation
                accepted_plan = plan
                accepted_run = effective_run
                continue
            delta = float(score) - float(accepted_score or 0.0)
            if self._sa_accept(delta, temperature):
                accepted = candidate_id
                accepted_score = score
                accepted_validation = validation
                accepted_plan = plan
                accepted_run = effective_run
        if accepted is None or accepted_plan is None or accepted_validation is None:
            raise ValueError("Simulated annealing produced no candidates.")
        chosen_dir = iter_dir / f"cand_{accepted}"
        self._sync_dir(chosen_dir, out_dir)
        if self._trace:
            self._trace.write(
                "sa_selected",
                {
                    "iteration": iteration,
                    "candidate_id": accepted,
                    "score": accepted_score,
                    "temperature": temperature,
                },
            )
        return accepted_plan, accepted_validation, accepted_run

    def _preflight_validate(self, out_dir: Path, validation_plan: ValidationPlan | None) -> dict[str, Any]:
        if not validation_plan:
            return {"results": [], "ok": True}
        rel = validation_plan.file_path.lstrip("/").strip()
        target = (out_dir / rel).resolve()
        if not target.exists():
            return {"results": [], "ok": True}
        compile_cmd = f"python -m py_compile {target}"
        compile_result = self.env.execute(compile_cmd, cwd=str(out_dir), timeout=self.config.validate_timeout_s)
        outputs = [{"command": compile_cmd, **compile_result}]
        if self._trace:
            self._trace.write(
                "bash_preflight",
                {"command": compile_cmd, "returncode": compile_result.get("returncode"), "output": compile_result.get("output", "")},
            )
        if int(compile_result.get("returncode", 0)) != 0:
            return {"results": outputs, "ok": False}
        modules = self._extract_required_modules(validation_plan.file_content)
        if not modules:
            return {"results": outputs, "ok": True}
        src_dirs = sorted({p.resolve() for p in out_dir.rglob("src") if p.is_dir()})
        list_literal = repr([str(p) for p in src_dirs])
        module_list = ", ".join(modules)
        import_cmd = f'python -c "import sys; sys.path[:0]={list_literal}; import {module_list}"'
        import_result = self.env.execute(import_cmd, cwd=str(out_dir), timeout=self.config.validate_timeout_s)
        outputs.append({"command": import_cmd, **import_result})
        if self._trace:
            self._trace.write(
                "bash_preflight",
                {"command": import_cmd, "returncode": import_result.get("returncode"), "output": import_result.get("output", "")},
            )
        ok = all(int(r.get("returncode", 0)) == 0 for r in outputs)
        return {"results": outputs, "ok": ok}

    def _score_validation(self, validation: dict[str, Any]) -> float:
        if validation.get("ok"):
            return 0.0
        outputs = validation.get("results", [])
        output = ""
        if outputs:
            output = str(outputs[-1].get("output", ""))
        match = re.search(r"(\d+)\s+failed", output)
        score = float(match.group(1)) if match else 1.0
        if "ERROR" in output or "Traceback" in output:
            score += 5.0
        if "ModuleNotFoundError" in output:
            score += 5.0
        return score

    def _is_non_validation_test_file(self, rel: str, validation_plan: ValidationPlan | None) -> bool:
        if not validation_plan:
            return False
        validation_path = validation_plan.file_path.lstrip("/").strip()
        if rel == validation_path:
            return False
        lower = rel.lower()
        if "/tests/" in f"/{lower}/":
            return True
        name = Path(lower).name
        return name.startswith("test_") or name.endswith("_test.py")

    def _sa_temperature(self, iteration: int) -> float:
        temp = self.config.sa_temperature * (self.config.sa_alpha ** max(iteration - 1, 0))
        return max(temp, self.config.sa_min_temperature)

    def _sa_accept(self, delta: float, temperature: float) -> bool:
        if delta <= 0:
            return True
        if temperature <= 0:
            return False
        return random.random() < math.exp(-delta / temperature)

    def _copy_tree(self, src: Path, dst: Path) -> None:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".sa"))

    def _sync_dir(self, src: Path, dst: Path) -> None:
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".sa"))

    def _extract_required_modules(self, content: str) -> list[str]:
        modules = []
        if re.search(r"\bimport\s+michael_ant\b|\bfrom\s+michael_ant\b", content):
            modules.append("michael_ant")
        if re.search(r"\bimport\s+virtual_ant\b|\bfrom\s+virtual_ant\b", content):
            modules.append("virtual_ant")
        return modules

    def _validate(self, out_dir: Path, commands: list[str]) -> dict[str, Any]:
        outputs: list[dict[str, Any]] = []
        for cmd in commands:
            normalized = _normalize_command(cmd)
            result = self.env.execute(normalized, cwd=str(out_dir), timeout=self.config.validate_timeout_s)
            outputs.append({"command": cmd, **result})
            if self._trace:
                self._trace.write(
                    "bash_validate",
                    {"command": normalized, "returncode": result.get("returncode"), "output": result.get("output", "")},
                )
            if int(result.get("returncode", 0)) != 0:
                break
        ok = bool(outputs) and all(int(r.get("returncode", 0)) == 0 for r in outputs) and len(outputs) == len(commands)
        return {"results": outputs, "ok": ok}

    def _judge(self, *, description: str, validation: dict[str, Any], out_dir: Path, iteration: int) -> dict[str, str]:
        system = render_prompt("generate_validate", "judge_system")
        user = render_prompt(
            "generate_validate",
            "judge_user",
            task=description,
            out_dir=str(out_dir),
            iteration=iteration,
            validation_results=validation,
        )
        judge_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        raw_msg = self.model.query(judge_messages)
        raw = raw_msg["content"]
        if self._trace:
            self._trace.write(
                "llm_judge",
                {
                    "iteration": iteration,
                    "messages": judge_messages,
                    "raw_response": raw,
                },
            )
        verdict = _extract_json_payload(raw)
        feedback = str(verdict.get("feedback", "")).strip()
        status = "pass" if bool(validation.get("ok")) else "fail"
        if status == "fail" and not feedback:
            feedback = "Fix validation failures."
        if self._trace:
            self._trace.write("iteration_end", {"iteration": iteration, "status": status, "feedback": feedback})
        return {"status": status, "feedback": feedback}


__all__ = ["GenerateValidateAgent", "GenerateValidateConfig", "ValidationPlan"]

