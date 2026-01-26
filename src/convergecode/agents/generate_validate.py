from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from convergecode import Environment, Model
from convergecode.models.openai_chat import _extract_json_payload
from convergecode.utils.trace import TraceWriter


@dataclass(frozen=True)
class GenerateValidateConfig:
    max_iters: int = 8
    validate_timeout_s: int = 120
    trace_dir: Path | None = None


def _default_validation_commands() -> list[str]:
    return []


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
            plan = self._generate(description=description, kg=kg, out_dir=out_dir, feedback=feedback, iteration=i)
            self._apply_plan(out_dir, plan)
            effective_run = run_command or str(plan.get("run_command", "")).strip()
            if not effective_run:
                raise ValueError("Missing run command. Provide --run-cmd or include run_command in the plan JSON.")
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

    def _generate(
        self,
        *,
        description: str,
        kg: dict[str, Any] | None,
        out_dir: Path,
        feedback: str,
        iteration: int,
    ) -> dict[str, Any]:
        system = (
            "You are a careful software engineer. "
            "You generate or update a Python codebase based on a project description.\n"
            "Return ONLY valid JSON.\n"
        )
        schema = {
            "files": [{"path": "relative/path.py", "content": "file contents"}],
            "run_command": "command to execute the generated project (run from out_dir)",
            "notes": "short",
        }
        user = {
            "task": description,
            "kg": kg or {},
            "out_dir": str(out_dir),
            "iteration": iteration,
            "previous_feedback": feedback,
            "output_schema_example": schema,
            "rules": [
                "Only touch files under out_dir.",
                "Keep code minimal and readable.",
                "If tests are added, use pytest.",
                "Prefer a small number of files.",
                "You MUST include run_command. It will be executed to validate the project.",
            ],
        }
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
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

    def _apply_plan(self, out_dir: Path, plan: dict[str, Any]) -> None:
        files = plan.get("files", [])
        if not isinstance(files, list) or not files:
            raise ValueError("Plan JSON must contain non-empty 'files' list.")
        written: list[str] = []
        for f in files:
            rel = str(f.get("path", "")).lstrip("/").strip()
            content = f.get("content", "")
            if not rel:
                raise ValueError("File entry missing path.")
            target = (out_dir / rel).resolve()
            if out_dir.resolve() not in target.parents and target != out_dir.resolve():
                raise ValueError(f"Refusing to write outside out_dir: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            Path(target).write_text(str(content), encoding="utf-8")
            written.append(rel)
        if self._trace:
            self._trace.write("files_written", {"paths": written})

    def _validate(self, out_dir: Path, commands: list[str]) -> dict[str, Any]:
        outputs: list[dict[str, Any]] = []
        for cmd in commands:
            result = self.env.execute(cmd, cwd=str(out_dir), timeout=self.config.validate_timeout_s)
            outputs.append({"command": cmd, **result})
            if self._trace:
                self._trace.write(
                    "bash_validate",
                    {"command": cmd, "returncode": result.get("returncode"), "output": result.get("output", "")},
                )
            if int(result.get("returncode", 0)) != 0:
                break
        ok = bool(outputs) and all(int(r.get("returncode", 0)) == 0 for r in outputs) and len(outputs) == len(commands)
        return {"results": outputs, "ok": ok}

    def _judge(self, *, description: str, validation: dict[str, Any], out_dir: Path, iteration: int) -> dict[str, str]:
        system = "You are a strict validator. Return ONLY valid JSON."
        user = {
            "task": description,
            "out_dir": str(out_dir),
            "iteration": iteration,
            "validation_results": validation,
            "required_schema": {"status": "pass|fail", "feedback": "actionable minimal guidance"},
            "rules": [
                "status=pass only if all validations ran and succeeded (returncode 0).",
                "If fail, feedback must be specific and reference the error output.",
            ],
        }
        judge_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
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


__all__ = ["GenerateValidateAgent", "GenerateValidateConfig"]

