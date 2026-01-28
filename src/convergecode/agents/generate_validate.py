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
    include_agent_behavior_templates: bool = True
    actions_file_path: str = "intelligence/actions.txt"
    output_log_path: str = "outputs/all_mazes_log.txt"
    maze_examples_path: str = "src/maze examples.txt"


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
        feedback = ""
        best_score = float("-inf")
        best_plan: dict[str, Any] | None = None
        best_log = ""
        best_run = ""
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
            plan, score, effective_run, log_content = self._run_with_annealing(
                description=description,
                kg=kg,
                out_dir=out_dir,
                feedback=feedback,
                iteration=i,
                run_command=run_command,
            )
            if score > best_score:
                best_score = score
                best_plan = plan
                best_log = log_content
                best_run = effective_run
            feedback = self._llm_feedback_from_log(
                kg=kg,
                out_dir=out_dir,
                iteration=i,
                log_content=log_content,
                score=score,
            )

        if self._trace:
            self._trace.write("run_end", {"status": "pass", "iteration": self.config.max_iters})
        return {
            "status": "pass",
            "iteration": self.config.max_iters,
            "best_score": best_score,
            "plan": best_plan,
            "run_command": best_run or (run_command or ""),
            "log": best_log,
        }

    def _generate(
        self,
        *,
        description: str,
        kg: dict[str, Any] | None,
        out_dir: Path,
        feedback: str,
        iteration: int,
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
            agent_behavior_templates=agent_behavior_templates,
            actions_file_path=self.config.actions_file_path,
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

    def _apply_plan(self, out_dir: Path, plan: dict[str, Any]) -> None:
        self._apply_plan_to_dir(out_dir, plan)

    def _apply_plan_to_dir(
        self,
        target_dir: Path,
        plan: dict[str, Any],
    ) -> None:
        files = plan.get("files", [])
        if not isinstance(files, list) or not files:
            raise ValueError("Plan JSON must contain non-empty 'files' list.")
        written: list[str] = []
        allowed = self.config.actions_file_path.strip().lstrip("/")
        for f in files:
            rel = str(f.get("path", "")).lstrip("/").strip()
            content = f.get("content", "")
            if not rel:
                raise ValueError("File entry missing path.")
            if rel != allowed:
                raise ValueError(f"Plan may only edit {allowed}.")
            target = (target_dir / rel).resolve()
            if target_dir.resolve() not in target.parents and target != target_dir.resolve():
                raise ValueError(f"Refusing to write outside out_dir: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            Path(target).write_text(str(content), encoding="utf-8")
            written.append(rel)
        if self._trace:
            self._trace.write("files_written", {"paths": written})

    def _run_with_annealing(
        self,
        *,
        description: str,
        kg: dict[str, Any] | None,
        out_dir: Path,
        feedback: str,
        iteration: int,
        run_command: str | None,
    ) -> tuple[dict[str, Any], float, str, str]:
        iter_dir = out_dir / ".sa" / f"iter_{iteration}"
        base_dir = iter_dir / "base"
        if iter_dir.exists():
            shutil.rmtree(iter_dir)
        iter_dir.mkdir(parents=True, exist_ok=True)
        self._copy_tree(out_dir, base_dir)
        temperature = self._sa_temperature(iteration)
        accepted = None
        accepted_score = None
        accepted_plan: dict[str, Any] | None = None
        accepted_run = ""
        accepted_log = ""
        candidate_log_path = out_dir / ".sa" / "sa_candidates.jsonl"
        for candidate_id in range(self.config.sa_candidates_per_iter):
            candidate_dir = iter_dir / f"cand_{candidate_id}"
            self._copy_tree(base_dir, candidate_dir)
            plan = self._generate(
                description=description,
                kg=kg,
                out_dir=candidate_dir,
                feedback=feedback,
                iteration=iteration,
                candidate_id=candidate_id,
                total_candidates=self.config.sa_candidates_per_iter,
            )
            self._apply_plan_to_dir(candidate_dir, plan)
            effective_run = run_command or str(plan.get("run_command", "")).strip()
            if not effective_run:
                raise ValueError("Missing run command. Provide --run-cmd or include run_command in the plan JSON.")
            run_result = self.env.execute(effective_run, cwd=str(candidate_dir), timeout=self.config.validate_timeout_s)
            log_content = self._read_output_log(candidate_dir)
            score = self._score_from_log(log_content)
            actions_content = self._read_actions(candidate_dir)
            self._append_jsonl(
                candidate_log_path,
                {
                    "iteration": iteration,
                    "candidate_id": candidate_id,
                    "score": score,
                    "run_command": effective_run,
                    "returncode": run_result.get("returncode"),
                    "actions_file_path": self.config.actions_file_path,
                    "actions_content": actions_content,
                    "log_path": self.config.output_log_path,
                    "log_content": log_content,
                },
            )
            if self._trace:
                self._trace.write(
                    "sa_candidate",
                    {
                        "iteration": iteration,
                        "candidate_id": candidate_id,
                        "score": score,
                        "temperature": temperature,
                        "run_command": effective_run,
                        "returncode": run_result.get("returncode"),
                    },
                )
            if accepted is None:
                accepted = candidate_id
                accepted_score = score
                accepted_plan = plan
                accepted_run = effective_run
                accepted_log = log_content
                continue
            delta = float(score) - float(accepted_score or 0.0)
            if self._sa_accept_max(delta, temperature):
                accepted = candidate_id
                accepted_score = score
                accepted_plan = plan
                accepted_run = effective_run
                accepted_log = log_content
        if accepted is None or accepted_plan is None:
            raise ValueError("Simulated annealing produced no candidates.")
        chosen_dir = iter_dir / f"cand_{accepted}"
        self._sync_dir(chosen_dir, out_dir)
        self._append_jsonl(
            out_dir / ".sa" / "sa_selected.jsonl",
            {
                "iteration": iteration,
                "candidate_id": accepted,
                "score": float(accepted_score or 0.0),
                "run_command": accepted_run,
            },
        )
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
        return accepted_plan, float(accepted_score or 0.0), accepted_run, accepted_log

    def _score_from_log(self, log_content: str) -> float:
        match = re.search(r"AVERAGESCORE:\s*([0-9]+(?:\.[0-9]+)?)", log_content)
        if not match:
            return float("-inf")
        return float(match.group(1))

    def _read_actions(self, out_dir: Path) -> str:
        actions_path = out_dir / self.config.actions_file_path
        if not actions_path.exists():
            return ""
        return actions_path.read_text(encoding="utf-8", errors="ignore")

    def _read_output_log(self, out_dir: Path) -> str:
        log_path = out_dir / self.config.output_log_path
        if not log_path.exists():
            return ""
        return log_path.read_text(encoding="utf-8", errors="ignore")

    def _read_maze_examples(self) -> str:
        maze_path = Path(self.config.maze_examples_path)
        if not maze_path.exists():
            return ""
        return maze_path.read_text(encoding="utf-8", errors="ignore")

    def _sa_temperature(self, iteration: int) -> float:
        temp = self.config.sa_temperature * (self.config.sa_alpha ** max(iteration - 1, 0))
        return max(temp, self.config.sa_min_temperature)

    def _sa_accept_max(self, delta: float, temperature: float) -> bool:
        if delta >= 0:
            return True
        if temperature <= 0:
            return False
        return random.random() < math.exp(delta / temperature)

    def _copy_tree(self, src: Path, dst: Path) -> None:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".sa"))

    def _sync_dir(self, src: Path, dst: Path) -> None:
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".sa"))

    def _llm_feedback_from_log(
        self,
        *,
        kg: dict[str, Any] | None,
        out_dir: Path,
        iteration: int,
        log_content: str,
        score: float,
    ) -> str:
        system = render_prompt("generate_validate", "sa_feedback_system")
        user = render_prompt(
            "generate_validate",
            "sa_feedback_user",
            kg=kg or {},
            iteration=iteration,
            score=score,
            log_content=log_content,
            actions_file_path=self.config.actions_file_path,
            maze_examples=self._read_maze_examples(),
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        raw_msg = self.model.query(messages)
        raw = raw_msg["content"]
        if self._trace:
            self._trace.write(
                "llm_sa_feedback",
                {
                    "iteration": iteration,
                    "messages": messages,
                    "raw_response": raw,
                },
            )
        payload = _extract_json_payload(raw)
        feedback = str(payload.get("feedback", "")).strip()
        if not feedback:
            feedback = "Use the log to adjust actions for better maze coverage."
        self._append_jsonl(
            out_dir / ".sa" / "sa_feedback.jsonl",
            {
                "iteration": iteration,
                "score": score,
                "feedback": feedback,
                "log_path": self.config.output_log_path,
                "log_content": log_content,
            },
        )
        if self._trace:
            self._trace.write("iteration_end", {"iteration": iteration, "score": score, "feedback": feedback})
        return feedback

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=True) + "\n"
        if path.exists():
            path.write_text(path.read_text(encoding="utf-8") + line, encoding="utf-8")
        else:
            path.write_text(line, encoding="utf-8")


__all__ = ["GenerateValidateAgent", "GenerateValidateConfig"]

