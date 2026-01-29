# ConvergeCode

ConvergeCode is a minimal research-oriented pipeline for **optimizing project actions from descriptions**.

It follows a simple loop:

- **extract KG** from the description (optional)
- **generate** candidate action files (LLM → JSON plan → files)
- **run** the target project (bash)
- **refine** based on output logs + LLM feedback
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
PYTHONPATH=src python -m convergecode.run.generate target_project/README.md --out target_project --run-cmd "sh ./run_all_mazes.sh"
```

Outputs:
- **Optimized actions**: `target_project/intelligence/actions.txt`
- **KG**: `--out/kg.json` (unless `--skip-kg`)
- **Score logs**: `target_project/outputs/all_mazes_log.txt`
- **Final result summary**: printed as JSON on stdout

### Overwrite behavior

Running again with the same `--out` will **overwrite files with the same paths**.

## Simulated annealing (generation selection)

Enable multiple candidate generations per iteration and select with simulated annealing:

```bash
PYTHONPATH=src python -m convergecode.run.generate target_project/README.md \
  --out target_project \
  --run-cmd "sh ./run_all_mazes.sh" \
  --sa-candidates 5 \
  --sa-temp 1.0 \
  --sa-alpha 0.85 \
  --sa-min-temp 0.01
```

Flags:
- `--sa-candidates` number of candidate plans per iteration (default: 5)
- `--sa-temp` initial temperature
- `--sa-alpha` cooling rate per iteration
- `--sa-min-temp` minimum temperature

## SA logging (candidates + feedback)

Each candidate is logged with its actions and performance:
- `target_project/sa/sa_candidates.jsonl` includes `iteration`, `candidate_id`, `score`, `actions_content`, and full `log_content`.
- `target_project/sa/sa_selected.jsonl` records the accepted candidate per iteration.
- `target_project/sa/sa_feedback.jsonl` records the LLM feedback used to guide the next iteration.
- `target_project/greedy/greedy_candidates.jsonl` logs all candidates for greedy comparison.
- `target_project/greedy/greedy_selected.jsonl` records the best-scoring candidate per iteration.
- `target_project/greedy/greedy_feedback.jsonl` records the greedy feedback (shared if same as SA).

## Tracing / interpretability

Enable structured tracing (JSONL):

```bash
PYTHONPATH=src python -m convergecode src/124_project.txt \
  --out generated_project \
  --trace-dir traces
```

This writes `traces/trace_YYYYMMDD-HHMMSS.jsonl` containing:
- exact LLM prompts (system/user messages)
- raw model outputs (generate + feedback)
- which files were written
- executed bash commands + outputs + return codes

Limitations:
- ConvergeCode **cannot access true internal chain-of-thought**. Traces capture **inputs/outputs** and observable behavior.

## Plan schema (what the model must output)

The generator returns JSON:

```json
{
  "files": [{"path": "intelligence/actions.txt", "content": "..." }],
  "notes": "optional"
}
```
