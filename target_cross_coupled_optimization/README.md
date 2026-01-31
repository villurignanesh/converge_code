# Cross-Coupled Optimization (ESE 224 Power Grid)

This example demonstrates how ConvergeCode can optimize C++ algorithms for power grid management with cross-coupled objectives: surgery scheduling during outages AND crew dispatching are interdependent.

## Prerequisites

- **g++** (C++17)
- **Python 3.10+**
- ConvergeCode installed from the repo root: `pip install -e .`
- `.env` with `OPENAI_API_KEY` (see main [README](../README.md))

## Problem Description

The power grid management system has two main optimization problems:

1. **Power Distribution (Surgery Scheduling)**: Given hospital backup power capacity, schedule surgeries to maximize total points (surgery difficulty) during an outage.

2. **Crew Dispatching**: Given a fixed number of repair crews, allocate them across substations to minimize total customer-hours of interruption.

## Initial Algorithm

The initial `initial_program.cpp` uses **greedy algorithms**:
- Power optimization: Greedy by density (points per hour)
- Crew dispatching: Greedy by marginal customer-hour reduction

**Initial metrics:**
- Total points: 389.0
- Customer-hours: 414,334.14

## File Structure

| File | Purpose |
|------|---------|
| `initial_program.cpp` | GREEDY optimization algorithms (to be evolved) |
| `initial_program.h` | Function declarations |
| `main.cpp` | UI, evaluation mode, entry point (not evolved) |
| `support.hpp` | Data structures: TicketDatabase, SurgeonDatabase |
| `evaluator.py` | Compiles C++ and runs evaluation |
| `kg.json` | Knowledge graph for the optimization domain |

## Running the Optimization

### Manual Evaluation

```bash
# Build and run with initial algorithm
g++ -std=c++17 initial_program.cpp main.cpp -o powergrid
./powergrid --eval
```

### With ConvergeCode

From the repo root:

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

## Optimization Goals

The evaluator scores programs on:

1. **Points Score** (40%): Ratio of total surgery points to baseline (389)
2. **Customer Score** (40%): Inverse ratio of customer-hours to baseline (414,334)
3. **Efficiency Score** (20%): Points per hour of backup energy used

Higher combined_score is better. The goal is to beat the greedy baseline.

## Potential Improvements

The EVOLVE-BLOCK in `initial_program.cpp` can be replaced with:

- **Dynamic Programming**: Optimal 0-1 knapsack for surgery scheduling
- **Min-Cost Max-Flow**: Network flow for crew allocation
- **Integer Linear Programming**: Exact optimization with constraints
- **Simulated Annealing/Local Search**: Meta-heuristic approaches
- **Better Heuristics**: Improved greedy with look-ahead

## Evaluation Output

The `--eval` mode outputs JSON:

```json
{
  "power": {
    "total_points": 389.0,
    "energy_used": 44.08,
    "surgeries_scheduled": 46,
    "jobs_total": 46
  },
  "crew": {
    "customer_hours": 414334.14,
    "assignments": {"EB": 1, "HD": 1, "OF": 1, "RL": 0, "TM": 0}
  }
}
```
