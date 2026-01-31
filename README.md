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
PYTHONPATH=src python -m convergecode.run.generate target_maze_project/README.md --out target_maze_project --run-cmd "sh ./run_all_mazes.sh"
```

Outputs:
- **Optimized actions**: `target_maze_project/intelligence/actions.txt`
- **KG**: `--out/kg.json` (unless `--skip-kg`)
- **Score logs**: `target_maze_project/outputs/all_mazes_log.txt`
- **Final result summary**: printed as JSON on stdout

### Overwrite behavior

Running again with the same `--out` will **overwrite files with the same paths**.

## Simulated annealing (generation selection)

Enable multiple candidate generations per iteration and select with simulated annealing:

```bash
PYTHONPATH=src python -m convergecode.run.generate target_maze_project/README.md \
  --out target_maze_project \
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
- `target_maze_project/sa/sa_candidates.jsonl` includes `iteration`, `candidate_id`, `score`, `actions_content`, and full `log_content`.
- `target_maze_project/sa/sa_selected.jsonl` records the accepted candidate per iteration.
- `target_maze_project/sa/sa_feedback.jsonl` records the LLM feedback used to guide the next iteration.
- `target_maze_project/greedy/greedy_candidates.jsonl` logs all candidates for greedy comparison.
- `target_maze_project/greedy/greedy_selected.jsonl` records the best-scoring candidate per iteration.
- `target_maze_project/greedy/greedy_feedback.jsonl` records the greedy feedback (shared if same as SA).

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

---

## Target Projects

ConvergeCode includes three example target projects demonstrating different optimization scenarios.

### 1. Virtual Ant Maze (`target_maze_project/`)

A maze navigation problem where a virtual ant must collect food by following an action sequence.

**Problem**: Navigate through mazes using a fixed set of actions (Move, Left, Right, IfFoodAhead, Prog2, Prog3) to maximize points. Each puzzle is worth 10 points.

**Files**:
- `intelligence/actions.txt` — the action sequence to optimize
- `src/` — C source code for the ant simulator
- `run_all_mazes.sh` — runs the ant on all three mazes and computes the average score

**Run command**:

```bash
PYTHONPATH=src python -m convergecode.run.generate target_maze_project/README.md \
  --out target_maze_project \
  --run-cmd "sh ./run_all_mazes.sh"
```

**Scoring**: Average points across three mazes (max 30 points total, 10 per maze).

---

### 2. Circle Packing (`target_circle_packing/`)

A computational geometry problem: pack 26 circles of varying sizes into a unit square to maximize the sum of their radii.

**Problem**: Place 26 non-overlapping circles inside a 1×1 square such that all circles are fully contained and the sum of radii is maximized. Target value from the AlphaEvolve paper is **2.635**.

**Files**:
- `initial_program.py` — the packing algorithm to evolve (must define `run_packing()` returning `(centers, radii, sum_radii)`)
- `evaluator.py` — validates packing constraints and computes the score
- `requirements.txt` — Python dependencies (numpy)

**Run command**:

```bash
python -m convergecode.run.generate target_circle_packing/README.md \
  --out target_circle_packing \
  --prompt-profile circle_packing \
  --target-file-path initial_program.py \
  --output-log-path outputs/run.log \
  --score-regex "SCORE:\s*([0-9]+(?:\.[0-9]+)?)" \
  --run-cmd "python evaluator.py initial_program.py > outputs/run.log 2>&1"
```

**Scoring**: `combined_score = (sum_radii / 2.635) × validity` where validity is 1.0 if all constraints are satisfied (no overlaps, all circles inside square).

---

### 3. Function Minimization (`target_function_minimization/`)

An optimization algorithm discovery problem: evolve an algorithm that finds the global minimum of a non-convex function.

**Problem**: Minimize the function:

```
f(x, y) = sin(x) × cos(y) + sin(x×y) + (x² + y²)/20
```

The global minimum is approximately at **(-1.704, 0.678)** with value **-1.519**.

**Files**:
- `initial_program.py` — the search algorithm to evolve (must define `run_search()` returning `(x, y, value)` or `(x, y)`)
- `evaluator.py` — runs multiple trials and computes score based on proximity to global minimum
- `run_eval.py` — convenience script to run evaluation

**Run command**:

```bash  
python -m convergecode.run.generate \
  target_function_minimization/README.md \
  --out target_function_minimization \
  --prompt-profile function_minimization \
  --target-file-path initial_program.py \
  --output-log-path outputs/run.log \
  --score-regex "COMBINED_SCORE:\s*([0-9]+(?:\.[0-9]+)?)" \
  --run-cmd "python run_eval.py initial_program.py > outputs/run.log 2>&1"
```

**Scoring**: Combined score based on:
- `value_score` — how close the found value is to -1.519
- `distance_score` — euclidean distance to the global minimum
- `reliability_score` — success rate across 10 trials
- Solution quality multiplier based on distance to global minimum

---

### 4. Cross-Coupled Optimization (`target_cross_coupled_optimization/`)

A power grid management problem with two cross-coupled objectives: surgery scheduling during outages AND crew dispatching.

**Problem**: Optimize C++ algorithms for:
1. **Surgery Scheduling**: Given hospital backup power capacity, schedule surgeries to maximize total points (surgery difficulty)
2. **Crew Dispatching**: Allocate repair crews across substations to minimize total customer-hours of interruption

The objectives are coupled: crew allocation affects hospital downtime, which affects how many surgeries can be performed.

**Files**:
- `initial_program.cpp` — the optimization algorithms to evolve (greedy baseline)
- `initial_program.h` — function declarations
- `main.cpp` — UI and evaluation mode entry point (not evolved)
- `support.hpp` — data structures: TicketDatabase, SurgeonDatabase
- `evaluator.py` — compiles C++ code and runs evaluation

**Run command**:

```bash
python -m convergecode.run.generate \
  target_cross_coupled_optimization/224_project.txt \
  --out target_cross_coupled_optimization \
  --prompt-profile power_grid \
  --target-file-path initial_program.cpp \
  --run-cmd "python evaluator.py initial_program.cpp > outputs/all_mazes_log.txt 2>&1" \
  --max-iters 8 \
  --sa-candidates 3
```

**Scoring**: Combined score (higher = better) based on:
- `points_score` (40%) — ratio of surgery points to baseline (389)
- `customer_score` (40%) — inverse ratio of customer-hours to baseline (414,334)
- `efficiency_score` (20%) — points per hour of backup energy used

**Initial baseline**: `combined_score ≈ 1.02`
