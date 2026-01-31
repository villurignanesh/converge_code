from __future__ import annotations

import json
from pathlib import Path

import pytest

from convergecode.agents.generate_validate import GenerateValidateAgent, GenerateValidateConfig
from convergecode.environments.local import LocalEnvironment
from convergecode.models.deterministic import DeterministicModel


def test_generate_validate_converges(tmp_path: Path) -> None:
    out_dir = tmp_path / "proj"
    trace_dir = tmp_path / "traces"

    bad = json.dumps(
        {
            "files": [{"path": "main.py", "content": "def f(:\n    pass\n"}],
            "run_command": "python main.py",
            "notes": "bad",
        },
        ensure_ascii=False,
    )
    judge_fail = json.dumps({"status": "fail", "feedback": "Fix syntax error in main.py"}, ensure_ascii=False)
    good = json.dumps(
        {
            "files": [{"path": "main.py", "content": "print('ok')\n"}],
            "run_command": "python main.py",
        },
        ensure_ascii=False,
    )
    judge_pass = json.dumps({"status": "pass", "feedback": ""}, ensure_ascii=False)

    agent = GenerateValidateAgent(
        DeterministicModel(outputs=[bad, judge_fail, good, judge_pass]),
        LocalEnvironment(),
        config=GenerateValidateConfig(max_iters=4, trace_dir=trace_dir),
    )

    result = agent.run(
        description="Write a tiny module with function f.",
        kg=None,
        out_dir=out_dir,
    )

    assert result["status"] == "pass"
    assert result["iteration"] == 2
    assert (out_dir / "main.py").read_text(encoding="utf-8") == "print('ok')\n"
    assert result["validation"]["ok"] is True
    traces = list(trace_dir.glob("trace_*.jsonl"))
    assert len(traces) == 1
    assert "llm_generate" in traces[0].read_text(encoding="utf-8")


def test_refuses_path_traversal(tmp_path: Path) -> None:
    out_dir = tmp_path / "proj"
    plan = json.dumps(
        {"files": [{"path": "../evil.py", "content": "x=1\n"}], "run_command": "python -c \"print('x')\""},
        ensure_ascii=False,
    )
    agent = GenerateValidateAgent(DeterministicModel(outputs=[plan]), LocalEnvironment())
    with pytest.raises(ValueError, match="outside out_dir"):
        agent.run(description="x", kg=None, out_dir=out_dir)


def test_score_regex_parses_function_minimization() -> None:
    agent = GenerateValidateAgent(
        DeterministicModel(outputs=[]),
        LocalEnvironment(),
        config=GenerateValidateConfig(score_regex=r"combined_score[:=]\s*([0-9]+(?:\.[0-9]+)?)"),
    )
    assert agent._score_from_log("combined_score: 0.922") == 0.922

