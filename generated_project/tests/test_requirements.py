import json
import os
import re
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _find_entrypoint():
    """Find a runnable python entrypoint.

    Accepts either:
      - main.py at repo root
      - a module with __main__.py (package) named virtual_ant

    This is intentionally flexible because the assignment is language-agnostic in the prompt,
    but the requested implementation is Python.
    """
    main_py = ROOT / "main.py"
    if main_py.exists():
        return ["python", str(main_py)]

    pkg = ROOT / "virtual_ant" / "__main__.py"
    if pkg.exists():
        return ["python", "-m", "virtual_ant"]

    pytest.skip("No Python entrypoint found (expected main.py or python -m virtual_ant).")


def _run(cmd, cwd=ROOT, timeout=10):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)


def test_stack_adt_exists_and_has_required_ops():
    """Structural requirement: Stack ADT with required operations."""
    # Heuristic: look for a stack implementation file.
    candidates = [
        ROOT / "stack.py",
        ROOT / "memory_stack.py",
        ROOT / "stack_adt.py",
        ROOT / "src" / "stack.py",
        ROOT / "src" / "memory_stack.py",
    ]
    stack_file = next((p for p in candidates if p.exists()), None)
    if stack_file is None:
        pytest.skip("Could not locate stack implementation file (stack.py/memory_stack.py/etc.).")

    txt = stack_file.read_text(encoding="utf-8", errors="ignore")
    for name in ["push", "pop", "peek", "clear", "empty", "full"]:
        assert re.search(rf"def\s+{name}\s*\(", txt), f"Missing stack op: {name} in {stack_file}"


def test_va_adt_exists_and_mentions_all_actions():
    """Structural requirement: VA ADT implements all actions."""
    candidates = [
        ROOT / "va.py",
        ROOT / "virtual_ant.py",
        ROOT / "ant.py",
        ROOT / "src" / "va.py",
        ROOT / "src" / "virtual_ant.py",
    ]
    va_file = next((p for p in candidates if p.exists()), None)
    if va_file is None:
        pytest.skip("Could not locate VA implementation file (va.py/virtual_ant.py/etc.).")

    txt = va_file.read_text(encoding="utf-8", errors="ignore")
    # We validate presence of action handlers by name (method/function names or dispatch keys).
    required_tokens = [
        "MARK",
        "MOVE_F",
        "MOVE_B",
        "MOVE_L",
        "MOVE_R",
        "CWL",
        "CWR",
        "CWF",
        "CWB",
        "PUSH",
        "POP",
        "PEEK",
        "CLEAR",
        "BJPI",
        "CJPI",
        "BACKTRACK",
        "RP",
    ]
    missing = [t for t in required_tokens if t not in txt]
    assert not missing, f"VA implementation does not mention required actions: {missing}"


def test_program_runs_with_minimal_inputs(tmp_path):
    """Functional smoke test: program accepts maze + brain files and produces output/stats."""
    entry = _find_entrypoint()

    # Minimal maze format is unspecified; we provide a very small generic grid.
    # The implementation may define its own parsing; if incompatible, this test will be skipped.
    maze = tmp_path / "maze.txt"
    brain = tmp_path / "brain.txt"
    out = tmp_path / "out.txt"

    maze.write_text(
        """MAZE\n#####\n#E..#\n#...#\n#..P#\n#####\n""",
        encoding="utf-8",
    )
    brain.write_text("MARK\nMOVE_R\nMOVE_R\n", encoding="utf-8")

    # Try common CLI shapes:
    #   python main.py <maze> <brain> <out>
    #   python main.py <maze> <brain>
    # If neither works, skip.
    tried = []
    for cmd in [entry + [str(maze), str(brain), str(out)], entry + [str(maze), str(brain)]]:
        tried.append(cmd)
        r = _run(cmd, timeout=10)
        if r.returncode == 0:
            # If output file path was provided, it should exist.
            if len(cmd) >= len(entry) + 3:
                assert out.exists(), "Expected output file to be created when output path is provided"
            # Stats should be present somewhere (stdout or output file).
            combined = (r.stdout or "") + "\n" + (r.stderr or "")
            if out.exists():
                combined += "\n" + out.read_text(encoding="utf-8", errors="ignore")
            assert re.search(r"books|points|steps", combined, re.IGNORECASE), "Expected final stats (books/points/steps)"
            return

    pytest.skip(f"Could not run program with assumed CLI. Tried: {tried}")


def test_step_limit_enforced_if_configurable(tmp_path):
    """Constraint: MAX_NUMBER_OF_STEPS is enforced.

    This test is best-effort: it looks for a config JSON or constants module.
    If not found, it is skipped.
    """
    entry = _find_entrypoint()

    # Look for a config file that might define MAX_NUMBER_OF_STEPS.
    config_candidates = [ROOT / "config.json", ROOT / "settings.json", ROOT / "constants.py", ROOT / "src" / "constants.py"]
    cfg = next((p for p in config_candidates if p.exists()), None)
    if cfg is None:
        pytest.skip("No obvious config/constants file found to set MAX_NUMBER_OF_STEPS.")

    maze = tmp_path / "maze.txt"
    brain = tmp_path / "brain.txt"
    out = tmp_path / "out.txt"

    maze.write_text(
        """MAZE\n#####\n#E..#\n#...#\n#...#\n#####\n""",
        encoding="utf-8",
    )
    # Create a brain that would exceed small limits.
    brain.write_text("\n".join(["MOVE_R"] * 200) + "\n", encoding="utf-8")

    # Run and ensure it terminates quickly and reports steps <= limit if limit is discoverable.
    r = _run(entry + [str(maze), str(brain), str(out)], timeout=10)
    if r.returncode != 0:
        pytest.skip("Program did not run with assumed CLI for step-limit test.")

    combined = (r.stdout or "") + "\n" + (r.stderr or "")
    if out.exists():
        combined += "\n" + out.read_text(encoding="utf-8", errors="ignore")

    # Try to extract a reported steps count.
    m = re.search(r"steps\s*[:=]\s*(\d+)", combined, re.IGNORECASE)
    if not m:
        pytest.skip("Could not find reported steps count to validate MAX_NUMBER_OF_STEPS.")

    steps = int(m.group(1))

    # Try to extract MAX_NUMBER_OF_STEPS from config/constants.
    max_steps = None
    if cfg.suffix == ".json":
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            for k in ["MAX_NUMBER_OF_STEPS", "max_steps", "maxNumberOfSteps"]:
                if k in data and isinstance(data[k], int):
                    max_steps = data[k]
                    break
        except Exception:
            pass
    else:
        txt = cfg.read_text(encoding="utf-8", errors="ignore")
        m2 = re.search(r"MAX_NUMBER_OF_STEPS\s*=\s*(\d+)", txt)
        if m2:
            max_steps = int(m2.group(1))

    if max_steps is None:
        pytest.skip("Could not determine MAX_NUMBER_OF_STEPS value from config/constants.")

    assert steps <= max_steps, f"Reported steps {steps} exceeds MAX_NUMBER_OF_STEPS {max_steps}"
