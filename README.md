# ConvergeCode

ConvergeCode is a minimal research-oriented pipeline for **generating Python code from project descriptions**.

It follows a simple loop:

- **extract KG** from the description (optional)
- **generate** a candidate codebase (LLM → JSON plan → files)
- **run** the generated project (bash)
- **repair** based on execution output
- repeat until it **converges**

The implementation is intentionally small: **one stateless subprocess per bash command** (`subprocess.run(..., shell=True)`).

## Install

Create and activate a virtual environment (recommended), then:

```bash
python -m pip install -e .
```

For tests:

```bash
python -m pip install -e ".[dev]"
```

## Configure API key / model

Create a `.env` in the repo root:

```bash
OPENAI_API_KEY=...
LLM_MODEL=gpt-5.2
LLM_BASE_URL=https://api.openai.com/v1
```

Notes:
- **KG extraction** uses `LLM_MODEL` / `LLM_BASE_URL` and `OPENAI_API_KEY`.
- **Code generation** uses CLI flags `--model` / `--base-url` and `OPENAI_API_KEY`.

## Run

From the repo root:

```bash
PYTHONPATH=src python -m convergecode src/124_project.txt --out generated_project
```

Outputs:
- **Generated code**: written under `--out` (default: `generated_project/`)
- **KG**: `--out/kg.json` (unless `--skip-kg`)
- **Final result summary**: printed as JSON on stdout

### Overwrite behavior

Running again with the same `--out` will **overwrite files with the same paths**.

## Validation (run + preflight)

ConvergeCode validates by **executing the generated project** and now includes a lightweight preflight:
- Compiles the validation file (`python -m py_compile`) to catch malformed test files early.
- If the validation file imports `michael_ant`/`virtual_ant`, it does a quick import check with discovered `**/src` paths on `sys.path`.

- The model must include a `run_command` string in its JSON plan (executed inside `--out`).
- Or you can override with `--run-cmd`.

Example:

```bash
PYTHONPATH=src python -m convergecode src/124_project.txt \
  --out generated_project \
  --run-cmd "python -m pytest -q"
```

## Validation plan + consent (phase 1)

By default, ConvergeCode now drafts a **validation plan** before code generation:
- Extracts **constraints** and **KG-guided edge cases**
- Writes a draft **pytest validation file**
- Writes a concise **spec file** (JSON, can include edited edge cases)
- Prompts you to **review/edit** the draft files and **accept** or exit

After acceptance, the edited files are locked in and used for validation.

Flags:
- `--no-validation-plan` disables the draft/consent step
- `--accept-validation` skips the prompt (auto-accepts the draft)
- `--no-overwrite-validation` keeps your accepted validation files unchanged during iterations

## Simulated annealing (generation selection)

Enable multiple candidate generations per iteration and select with simulated annealing:

```bash
PYTHONPATH=src python -m convergecode src/124_project.txt \
  --out generated_project \
  --run-cmd "python -m pytest -q" \
  --sa-candidates 3 \
  --sa-temp 1.0 \
  --sa-alpha 0.85 \
  --sa-min-temp 0.01
```

Flags:
- `--sa-candidates` number of candidate plans per iteration (default: 3)
- `--sa-temp` initial temperature
- `--sa-alpha` cooling rate per iteration
- `--sa-min-temp` minimum temperature
- `--sa-full-validation` runs full validation per candidate (default)
- `--sa-preflight-only` uses preflight checks for faster selection

## Tracing / interpretability

Enable structured tracing (JSONL):

```bash
PYTHONPATH=src python -m convergecode src/124_project.txt \
  --out generated_project \
  --trace-dir traces
```

This writes `traces/trace_YYYYMMDD-HHMMSS.jsonl` containing:
- exact LLM prompts (system/user messages)
- raw model outputs (generate + judge)
- which files were written
- executed bash commands + outputs + return codes

Limitations:
- ConvergeCode **cannot access true internal chain-of-thought**. Traces capture **inputs/outputs** and observable behavior.

## Plan schema (what the model must output)

The generator returns JSON:

```json
{
  "files": [{"path": "relative/path.py", "content": "..." }],
  "run_command": "python main.py",
  "notes": "optional"
}
```
