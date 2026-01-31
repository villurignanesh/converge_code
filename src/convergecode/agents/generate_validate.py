from __future__ import annotations

import json
import math
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from convergecode import Environment, Model
from convergecode.config import OptimizerConfig
from convergecode.models.openai_chat import _extract_json_payload
from convergecode.prompts import render_prompt
from convergecode.utils.trace import TraceWriter


@dataclass(frozen=True)
class GenerateValidateConfig:
    max_iters: int = 8
    validate_timeout_s: int = 120
    trace_dir: Path | None = Path("traces")
    include_agent_behavior_templates: bool = False
    max_feedback_chars: int = 4000
    prompt_profile: str = "generate_validate"
    target_file_path: str = "intelligence/actions.txt"
    output_log_path: str = "outputs/all_mazes_log.txt"
    score_regex: str = r"AVERAGESCORE:\s*([0-9]+(?:\.[0-9]+)?)"
    sum_radii_regex: str = r"SUM_RADII:\s*([0-9]+(?:\.[0-9]+)?)"
    maze_examples_path: str = "src/maze examples.txt"
    max_possible_score: float | None = None
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    @property
    def actions_file_path(self) -> str:
        return self.target_file_path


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
        summary_path = out_dir / "summary.json"
        if summary_path.exists():
            raw_summary = summary_path.read_text(encoding="utf-8", errors="ignore").strip()
            try:
                parsed = json.loads(raw_summary)
                description_summary = str(parsed.get("summary", "")).strip()
            except json.JSONDecodeError:
                description_summary = raw_summary
            if not description_summary:
                description_summary = " ".join(description.split()[:200])
        else:
            description_summary = self._summarize_description(description)
            summary_path.write_text(json.dumps({"summary": description_summary}, ensure_ascii=True), encoding="utf-8")
        best_score = float("-inf")
        best_plan: dict[str, Any] | None = None
        best_log = ""
        best_run = ""
        best_actions = ""
        previous_score: float | None = None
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
                description_summary=description_summary,
                out_dir=out_dir,
                feedback=feedback,
                iteration=i,
                best_score_so_far=best_score,
                run_command=run_command,
            )
            if score > best_score:
                best_score = score
                best_plan = plan
                best_log = log_content
                best_run = effective_run
                best_actions = self._read_target_file(out_dir)
                (out_dir / "best_actions.txt").write_text(best_actions, encoding="utf-8")
            feedback_sa = self._llm_feedback_from_log(
                description_summary=description_summary,
                out_dir=out_dir,
                iteration=i,
                log_content=log_content,
                score=score,
                previous_score=previous_score,
                best_score_so_far=best_score,
                actions_content=self._read_target_file(out_dir),
                feedback_path=out_dir / "sa" / "sa_feedback.jsonl",
            )
            if self.config.optimizer.greedy_candidates_per_iter <= 0:
                feedback = feedback_sa
            elif plan.get("greedy_candidate") == plan.get("sa_candidate"):
                self._append_jsonl(
                    out_dir / "greedy" / "greedy_feedback.jsonl",
                    {
                        "iteration": i,
                        "score": score,
                        "feedback": feedback_sa,
                        "log_path": self.config.output_log_path,
                        "log_content": log_content,
                    },
                )
                feedback = feedback_sa
            else:
                feedback_greedy = self._llm_feedback_from_log(
                    description_summary=description_summary,
                    out_dir=out_dir,
                    iteration=i,
                    log_content=str(plan.get("greedy_log", "")),
                    score=float(plan.get("greedy_score", float("-inf"))),
                    previous_score=previous_score,
                    best_score_so_far=best_score,
                    actions_content=str(plan.get("greedy_actions", "")),
                    feedback_path=out_dir / "greedy" / "greedy_feedback.jsonl",
                )
                feedback = f"SA feedback: {feedback_sa}\nGREEDY feedback: {feedback_greedy}"
            previous_score = score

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
        description_summary: str,
        out_dir: Path,
        feedback: str,
        iteration: int,
        best_score_so_far: float,
        max_possible_score: float | None,
        candidate_id: int | None = None,
        total_candidates: int | None = None,
    ) -> dict[str, Any]:
        system = render_prompt(self._prompt_section(), "generate_system")
        feedback_payload = feedback.strip()
        max_feedback = self.config.max_feedback_chars
        if max_feedback > 0 and len(feedback_payload) > max_feedback:
            feedback_payload = feedback_payload[:max_feedback].rsplit("\n", 1)[0].strip()
        best_actions_path = out_dir / "best_actions.txt"
        best_actions = best_actions_path.read_text(encoding="utf-8", errors="ignore") if best_actions_path.exists() else ""
        current_content = self._read_target_file(out_dir)
        user = render_prompt(
            self._prompt_section(),
            "generate_user",
            task_summary=description_summary,
            out_dir=str(out_dir),
            iteration=iteration,
            best_score_so_far=best_score_so_far,
            max_possible_score=max_possible_score,
            candidate_id=candidate_id,
            total_candidates=total_candidates,
            previous_feedback=feedback_payload,
            best_actions=best_actions,
            best_content=best_actions,
            target_content=current_content,
            current_content=current_content,
            actions_file_path=self.config.target_file_path,
            target_file_path=self.config.target_file_path,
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
        allowed = self.config.target_file_path.strip().lstrip("/")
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
        description_summary: str,
        out_dir: Path,
        feedback: str,
        iteration: int,
        best_score_so_far: float,
        run_command: str | None,
    ) -> tuple[dict[str, Any], float, str, str]:
        iter_dir = out_dir / "sa" / f"iter_{iteration}"
        if iter_dir.exists():
            shutil.rmtree(iter_dir)
        iter_dir.mkdir(parents=True, exist_ok=True)
        temperature = self._sa_temperature(iteration)
        accepted = None
        accepted_score = None
        accepted_plan: dict[str, Any] | None = None
        accepted_run = ""
        accepted_log = ""
        accepted_actions = ""
        greedy_best = None
        greedy_best_score = float("-inf")
        greedy_best_run = ""
        greedy_best_log = ""
        greedy_best_actions = ""
        candidate_log_path = out_dir / "sa" / "sa_candidates.jsonl"
        greedy_candidate_log_path = out_dir / "greedy" / "greedy_candidates.jsonl"
        greedy_iter_dir = out_dir / "greedy" / f"iter_{iteration}"
        sa_candidates = self.config.optimizer.sa_candidates_per_iter
        greedy_candidates = self.config.optimizer.greedy_candidates_per_iter
        total_candidates = max(sa_candidates, greedy_candidates)
        if greedy_candidates > 0:
            greedy_iter_dir.mkdir(parents=True, exist_ok=True)
        if iteration == 1:
            actions_content = self._read_target_file(out_dir)
            if not actions_content.strip():
                raise ValueError("Missing base target file content for iteration 1.")
            effective_run = run_command or ""
            if not effective_run:
                raise ValueError("Missing run command. Provide --run-cmd or include run_command in the plan JSON.")
            log_path = out_dir / self.config.output_log_path
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_path.exists():
                log_path.unlink()
            run_result = self.env.execute(effective_run, cwd=str(out_dir), timeout=self.config.validate_timeout_s)
            log_content = self._read_output_log(out_dir)
            score = self._score_from_log(log_content)
            sum_radii = self._sum_radii_from_log(log_content)
            candidate_dir = iter_dir / "cand_0"
            actions_snapshot = candidate_dir / self.config.target_file_path
            log_snapshot = candidate_dir / self.config.output_log_path
            actions_snapshot.parent.mkdir(parents=True, exist_ok=True)
            log_snapshot.parent.mkdir(parents=True, exist_ok=True)
            actions_snapshot.write_text(actions_content, encoding="utf-8")
            log_snapshot.write_text(log_content, encoding="utf-8")
            self._append_jsonl(
                candidate_log_path,
                {
                    "iteration": iteration,
                    "candidate_id": 0,
                    "score": score,
                        "sum_radii": sum_radii,
                    "run_command": effective_run,
                    "returncode": run_result.get("returncode"),
                    "actions_file_path": self.config.target_file_path,
                    "actions_content": actions_content,
                    "log_path": self.config.output_log_path,
                    "log_content": log_content,
                },
            )
            if greedy_candidates > 0:
                greedy_candidate_dir = greedy_iter_dir / "cand_0"
                greedy_actions_snapshot = greedy_candidate_dir / self.config.target_file_path
                greedy_log_snapshot = greedy_candidate_dir / self.config.output_log_path
                greedy_actions_snapshot.parent.mkdir(parents=True, exist_ok=True)
                greedy_log_snapshot.parent.mkdir(parents=True, exist_ok=True)
                greedy_actions_snapshot.write_text(actions_content, encoding="utf-8")
                greedy_log_snapshot.write_text(log_content, encoding="utf-8")
                self._append_jsonl(
                    greedy_candidate_log_path,
                    {
                        "iteration": iteration,
                        "candidate_id": 0,
                        "score": score,
                        "sum_radii": sum_radii,
                        "run_command": effective_run,
                        "returncode": run_result.get("returncode"),
                        "actions_file_path": self.config.target_file_path,
                        "actions_content": actions_content,
                        "log_path": self.config.output_log_path,
                        "log_content": log_content,
                    },
                )
            accepted = 0
            accepted_score = score
            accepted_actions = actions_content
            accepted_run = effective_run
            accepted_log = log_content
            accepted_plan = {
                "files": [{"path": self.config.target_file_path, "content": actions_content}],
                "notes": "base actions",
            }
            if greedy_candidates > 0:
                greedy_best = 0
                greedy_best_score = score
                greedy_best_log = log_content
                greedy_best_actions = actions_content
                greedy_best_run = effective_run
        else:
            for candidate_id in range(total_candidates):
                plan = self._generate(
                    description_summary=description_summary,
                    out_dir=out_dir,
                    feedback=feedback,
                    iteration=iteration,
                    best_score_so_far=best_score_so_far,
                    max_possible_score=self._max_average_score_from_maze_examples(),
                    candidate_id=candidate_id,
                    total_candidates=total_candidates,
                )
                self._apply_plan_to_dir(out_dir, plan)
                effective_run = run_command or str(plan.get("run_command", "")).strip()
                if not effective_run:
                    raise ValueError("Missing run command. Provide --run-cmd or include run_command in the plan JSON.")
                log_path = out_dir / self.config.output_log_path
                log_path.parent.mkdir(parents=True, exist_ok=True)
                if log_path.exists():
                    log_path.unlink()
                run_result = self.env.execute(effective_run, cwd=str(out_dir), timeout=self.config.validate_timeout_s)
                log_content = self._read_output_log(out_dir)
                score = self._score_from_log(log_content)
                sum_radii = self._sum_radii_from_log(log_content)
                actions_content = self._read_target_file(out_dir)
                if candidate_id < sa_candidates:
                    candidate_dir = iter_dir / f"cand_{candidate_id}"
                    actions_snapshot = candidate_dir / self.config.target_file_path
                    log_snapshot = candidate_dir / self.config.output_log_path
                    actions_snapshot.parent.mkdir(parents=True, exist_ok=True)
                    log_snapshot.parent.mkdir(parents=True, exist_ok=True)
                    actions_snapshot.write_text(actions_content, encoding="utf-8")
                    log_snapshot.write_text(log_content, encoding="utf-8")
                    self._append_jsonl(
                        candidate_log_path,
                        {
                            "iteration": iteration,
                            "candidate_id": candidate_id,
                            "score": score,
                            "sum_radii": sum_radii,
                            "run_command": effective_run,
                            "returncode": run_result.get("returncode"),
                            "actions_file_path": self.config.target_file_path,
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
                            "sum_radii": sum_radii,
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
                        accepted_actions = actions_content
                    else:
                        delta = float(score) - float(accepted_score or 0.0)
                        if self._sa_accept_max(delta, temperature):
                            accepted = candidate_id
                            accepted_score = score
                            accepted_plan = plan
                            accepted_run = effective_run
                            accepted_log = log_content
                            accepted_actions = actions_content
                if greedy_candidates > 0 and candidate_id < greedy_candidates:
                    greedy_candidate_dir = greedy_iter_dir / f"cand_{candidate_id}"
                    greedy_actions_snapshot = greedy_candidate_dir / self.config.target_file_path
                    greedy_log_snapshot = greedy_candidate_dir / self.config.output_log_path
                    greedy_actions_snapshot.parent.mkdir(parents=True, exist_ok=True)
                    greedy_log_snapshot.parent.mkdir(parents=True, exist_ok=True)
                    greedy_actions_snapshot.write_text(actions_content, encoding="utf-8")
                    greedy_log_snapshot.write_text(log_content, encoding="utf-8")
                    self._append_jsonl(
                        greedy_candidate_log_path,
                        {
                            "iteration": iteration,
                            "candidate_id": candidate_id,
                            "score": score,
                            "sum_radii": sum_radii,
                            "run_command": effective_run,
                            "returncode": run_result.get("returncode"),
                            "actions_file_path": self.config.target_file_path,
                            "actions_content": actions_content,
                            "log_path": self.config.output_log_path,
                            "log_content": log_content,
                        },
                    )
                    if score > greedy_best_score:
                        greedy_best = candidate_id
                        greedy_best_score = score
                        greedy_best_log = log_content
                        greedy_best_actions = actions_content
                        greedy_best_run = effective_run
        if accepted is None or accepted_plan is None:
            raise ValueError("Simulated annealing produced no candidates.")
        if greedy_candidates <= 0:
            greedy_best = None
        if greedy_best is not None:
            greedy_cand_dir = greedy_iter_dir / f"cand_{greedy_best}"
            greedy_actions_path = greedy_cand_dir / self.config.target_file_path
            greedy_log_path = greedy_cand_dir / self.config.output_log_path
            greedy_actions_path.parent.mkdir(parents=True, exist_ok=True)
            greedy_log_path.parent.mkdir(parents=True, exist_ok=True)
            greedy_actions_path.write_text(greedy_best_actions, encoding="utf-8")
            greedy_log_path.write_text(greedy_best_log, encoding="utf-8")
            self._append_jsonl(
                out_dir / "greedy" / "greedy_selected.jsonl",
                {
                    "iteration": iteration,
                    "candidate_id": greedy_best,
                    "score": float(greedy_best_score),
                    "sum_radii": self._sum_radii_from_log(greedy_best_log),
                    "run_command": greedy_best_run,
                },
            )
        (out_dir / self.config.target_file_path).write_text(accepted_actions, encoding="utf-8")
        output_log_path = out_dir / self.config.output_log_path
        output_log_path.parent.mkdir(parents=True, exist_ok=True)
        output_log_path.write_text(accepted_log, encoding="utf-8")
        accepted_plan["sa_candidate"] = accepted
        accepted_plan["greedy_candidate"] = greedy_best
        accepted_plan["greedy_score"] = greedy_best_score
        accepted_plan["greedy_log"] = greedy_best_log
        accepted_plan["greedy_actions"] = greedy_best_actions
        self._append_jsonl(
            out_dir / "sa" / "sa_selected.jsonl",
            {
                "iteration": iteration,
                "candidate_id": accepted,
                "score": float(accepted_score or 0.0),
                "sum_radii": self._sum_radii_from_log(accepted_log),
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
        match = re.search(self.config.score_regex, log_content)
        if not match:
            return float("-inf")
        return float(match.group(1))

    def _sum_radii_from_log(self, log_content: str) -> float | None:
        match = re.search(self.config.sum_radii_regex, log_content)
        if not match:
            return None
        return float(match.group(1))

    def _read_target_file(self, out_dir: Path) -> str:
        target_path = out_dir / self.config.target_file_path
        if not target_path.exists():
            return ""
        return target_path.read_text(encoding="utf-8", errors="ignore")

    def _read_output_log(self, out_dir: Path) -> str:
        log_path = out_dir / self.config.output_log_path
        if not log_path.exists():
            return ""
        return log_path.read_text(encoding="utf-8", errors="ignore")

    def _per_maze_summary(self, log_content: str) -> str:
        if self.config.prompt_profile != "generate_validate":
            return ""
        summaries: list[str] = []
        maze_scores = {int(m.group(1)): m.group(2) for m in re.finditer(r"^MAZE(\d+):\s*(.+)$", log_content, re.M)}
        output_blocks = re.split(r"^MAZE(\d+)\s+OUTPUT:\s*$", log_content, flags=re.M)
        if len(output_blocks) <= 1:
            return ""
        for i in range(1, len(output_blocks), 2):
            maze_id = int(output_blocks[i])
            block = output_blocks[i + 1]
            stats = re.search(r"^STATS:\s*(.+)$", block, re.M)
            last_pos = None
            for pos_match in re.finditer(r"^POS:\s*(\([^)]+\))\s*$", block, re.M):
                last_pos = pos_match.group(1)
            score = maze_scores.get(maze_id, "unknown")
            parts = [f"maze={maze_id}", f"score={score}"]
            if stats:
                parts.append(f"stats={stats.group(1).strip()}")
            if last_pos:
                parts.append(f"last_pos={last_pos}")
            summaries.append(", ".join(parts))
        return "\n".join(summaries)

    def _read_maze_examples(self) -> str:
        if self.config.prompt_profile != "generate_validate":
            return ""
        maze_path = Path(self.config.maze_examples_path)
        if not maze_path.exists():
            return ""
        return maze_path.read_text(encoding="utf-8", errors="ignore")

    def _max_average_score_from_maze_examples(self) -> float | None:
        if self.config.max_possible_score is not None:
            return self.config.max_possible_score
        if self.config.prompt_profile != "generate_validate":
            return None
        maze_examples = self._read_maze_examples()
        if not maze_examples:
            return None
        puzzle_counts: list[int] = []
        current = 0
        in_grid = False
        for raw_line in maze_examples.splitlines():
            line = raw_line.strip()
            if not line:
                if in_grid:
                    puzzle_counts.append(current)
                    current = 0
                    in_grid = False
                continue
            if re.match(r"^\d+\*\d+$", line):
                if in_grid:
                    puzzle_counts.append(current)
                    current = 0
                in_grid = True
                continue
            if not in_grid:
                continue
            current += sum(1 for token in line.split() if token == "P")
        if in_grid:
            puzzle_counts.append(current)
        if not puzzle_counts:
            return None
        return (sum(puzzle_counts) / len(puzzle_counts)) * 10.0

    def _summarize_description(self, description: str) -> str:
        system = render_prompt(self._prompt_section(), "summary_system")
        user = render_prompt(self._prompt_section(), "summary_user", task=description)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        raw_msg = self.model.query(messages)
        raw = raw_msg["content"]
        if self._trace:
            self._trace.write(
                "llm_summary",
                {
                    "messages": messages,
                    "raw_response": raw,
                },
            )
        payload = _extract_json_payload(raw)
        summary = str(payload.get("summary", "")).strip()
        if not summary:
            summary = " ".join(description.split()[:200])
        else:
            summary = " ".join(summary.split()[:200])
        return summary

    def _sa_temperature(self, iteration: int) -> float:
        temp = self.config.optimizer.sa_temperature * (self.config.optimizer.sa_alpha ** max(iteration - 1, 0))
        return max(temp, self.config.optimizer.sa_min_temperature)

    def _sa_accept_max(self, delta: float, temperature: float) -> bool:
        if delta >= 0:
            return True
        if temperature <= 0:
            return False
        return random.random() < math.exp(delta / temperature)

    def _copy_tree(self, src: Path, dst: Path) -> None:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("sa", "greedy"))

    def _sync_dir(self, src: Path, dst: Path) -> None:
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("sa", "greedy"))

    def _llm_feedback_from_log(
        self,
        *,
        description_summary: str,
        out_dir: Path,
        iteration: int,
        log_content: str,
        score: float,
        previous_score: float | None,
        best_score_so_far: float,
        actions_content: str | None = None,
        feedback_path: Path,
    ) -> str:
        system = render_prompt(self._prompt_section(), "sa_feedback_system")
        actions_payload = actions_content if actions_content is not None else self._read_target_file(out_dir)
        user = render_prompt(
            self._prompt_section(),
            "sa_feedback_user",
            task_summary=description_summary,
            iteration=iteration,
            score=score,
            previous_score=previous_score,
            best_score_so_far=best_score_so_far,
            max_possible_score=self._max_average_score_from_maze_examples(),
            log_content=log_content,
            actions_file_path=self.config.target_file_path,
            target_file_path=self.config.target_file_path,
            maze_examples=self._read_maze_examples(),
            actions_content=actions_payload,
            target_content=actions_payload,
            per_maze_summary=self._per_maze_summary(log_content),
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
            if self.config.prompt_profile == "generate_validate":
                feedback = "Use the log to adjust actions for better maze coverage."
            else:
                feedback = "Use the log to improve the target file."
        self._append_jsonl(
            feedback_path,
            {
                "iteration": iteration,
                "score": score,
                "feedback": feedback,
                "log_path": self.config.output_log_path,
            },
        )
        if self._trace:
            self._trace.write("iteration_end", {"iteration": iteration, "score": score, "feedback": feedback})
        return feedback

    def _prompt_section(self) -> str:
        return self.config.prompt_profile

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=True) + "\n"
        if path.exists():
            path.write_text(path.read_text(encoding="utf-8") + line, encoding="utf-8")
        else:
            path.write_text(line, encoding="utf-8")


__all__ = ["GenerateValidateAgent", "GenerateValidateConfig"]

