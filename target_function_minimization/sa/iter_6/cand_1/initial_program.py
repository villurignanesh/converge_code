# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single `search_algorithm(...)` that minimizes the provided
`evaluate_function(x, y)` over a bounded 2D domain.

Implementation: Simulated annealing (SA)
- Maintains `current` and `best` states
- Proposes bounded neighbor moves
- Accepts worse moves with probability exp((current-new)/T)
- Cooling schedule with minimum temperature
- Adaptive step size with stagnation handling

The loop is kept tight for performance.
"""

import numpy as np


def search_algorithm(
    iterations: int = 2000,
    bounds=(-5.0, 5.0),
    initial_temperature: float = 1.0,
    cooling_rate: float = 0.995,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.15,
    step_size_increase_threshold: int = 200,
):
    """Simulated annealing minimizer.

    Args:
        iterations: Number of SA steps.
        bounds: (low, high) bounds applied to both x and y.
        initial_temperature: Starting temperature.
        cooling_rate: Multiplicative cooling factor per iteration.
        min_temperature: Lower clamp for temperature.
        step_size_factor: Initial step size as a fraction of bounds range.
        step_size_increase_threshold: If no improvement for this many steps,
            slightly increase step size to encourage exploration.

    Returns:
        (best_x, best_y, best_value)
    """
    low = float(bounds[0])
    high = float(bounds[1])
    span = high - low

    # Local RNG to avoid any global np.random shadowing issues.
    rng = np.random.default_rng()

    # Initialize current state uniformly within bounds.
    cx = float(rng.uniform(low, high))
    cy = float(rng.uniform(low, high))
    cval = float(evaluate_function(cx, cy))

    bx, by, bval = cx, cy, cval

    # Step size controls neighbor proposal radius.
    step = float(step_size_factor) * span
    if step <= 0.0:
        step = 1e-3

    T = float(initial_temperature)
    if T <= 0.0:
        T = 1e-3

    no_improve = 0

    for i in range(int(iterations)):
        # Propose neighbor using normal perturbation.
        nx = cx + float(rng.normal(0.0, step))
        ny = cy + float(rng.normal(0.0, step))

        # Clamp to bounds (inline for tight loop).
        if nx < low:
            nx = low
        elif nx > high:
            nx = high
        if ny < low:
            ny = low
        elif ny > high:
            ny = high

        nval = float(evaluate_function(nx, ny))

        # Accept if better, else accept with SA probability.
        if nval <= cval:
            cx, cy, cval = nx, ny, nval
        else:
            # exp((current-new)/T)
            # Guard against tiny T; clamp below.
            denom = T if T > min_temperature else min_temperature
            if rng.random() < np.exp((cval - nval) / denom):
                cx, cy, cval = nx, ny, nval

        # Track best.
        if cval < bval:
            bx, by, bval = cx, cy, cval
            no_improve = 0
        else:
            no_improve += 1

        # Cooling schedule.
        T *= cooling_rate
        if T < min_temperature:
            T = min_temperature

        # Stagnation handling: increase step a bit when stuck.
        if no_improve >= step_size_increase_threshold:
            step *= 1.15
            # Keep step bounded relative to the search span.
            max_step = 0.5 * span
            if step > max_step:
                step = max_step
            no_improve = 0

        # Late-run convergence: gently shrink step size.
        # This is cheap and helps settle near minima.
        if i > (iterations * 3) // 4:
            step *= 0.999
            min_step = 1e-6 * span
            if step < min_step:
                step = min_step

    return bx, by, bval


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize"""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
