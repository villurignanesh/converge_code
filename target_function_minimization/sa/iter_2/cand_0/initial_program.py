# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single main entry-point, `search_algorithm(...)`, which
implements a lightweight Simulated Annealing optimizer for a 2D continuous
function. The optimizer calls `evaluate_function(x, y)` for scoring and returns
(best_x, best_y, best_value).

Key features:
- Maintains both `current` and `best` states
- Proposes bounded neighbor moves (clamped to `bounds`)
- Accepts worse moves with probability exp((current_value - new_value)/T)
- Cooling schedule with a minimum temperature clamp
- Stagnation handling: when stuck, increases exploration via step size growth
- Optional late-run step size shrink for convergence
"""

import numpy as np


def search_algorithm(
    iterations: int = 2000,
    bounds=(-5.0, 5.0),
    initial_temperature: float = 1.0,
    cooling_rate: float = 0.997,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.12,
    step_size_increase_threshold: int = 200,
):
    """Simulated annealing minimizer over a 2D bounded box.

    Args:
        iterations: Number of iterations.
        bounds: Tuple(min, max) shared for x and y.
        initial_temperature: Starting temperature for annealing.
        cooling_rate: Multiplicative cooling per iteration (0<rate<=1).
        min_temperature: Lower clamp for temperature.
        step_size_factor: Initial step size as a fraction of (max-min).
        step_size_increase_threshold: Number of non-improving steps before
            increasing step size to escape stagnation.

    Returns:
        (best_x, best_y, best_value)
    """
    bmin = float(bounds[0])
    bmax = float(bounds[1])
    span = bmax - bmin

    # Guard against degenerate bounds
    if span <= 0.0:
        x0 = bmin
        y0 = bmin
        v0 = evaluate_function(x0, y0)
        return x0, y0, v0

    # Initialize current state randomly in bounds
    rng = np.random
    cx = rng.uniform(bmin, bmax)
    cy = rng.uniform(bmin, bmax)
    cval = evaluate_function(cx, cy)

    bx = cx
    by = cy
    bval = cval

    # Initialize annealing params
    T = float(initial_temperature) if initial_temperature > 0.0 else 1.0
    step = float(step_size_factor) * span
    if step <= 0.0:
        step = 0.05 * span

    no_improve = 0

    # Late-run convergence: shrink step size after some fraction of iterations
    shrink_start = int(0.75 * iterations) if iterations > 0 else 0

    for i in range(iterations):
        # Propose a neighbor move; uniform step is fast and sufficient here.
        # Use a slightly larger range in early exploration, refined later.
        dx = (rng.random() * 2.0 - 1.0) * step
        dy = (rng.random() * 2.0 - 1.0) * step

        nx = cx + dx
        ny = cy + dy

        # Clamp to bounds to avoid invalid evaluations
        if nx < bmin:
            nx = bmin
        elif nx > bmax:
            nx = bmax

        if ny < bmin:
            ny = bmin
        elif ny > bmax:
            ny = bmax

        nval = evaluate_function(nx, ny)

        # Accept if better, otherwise accept with annealing probability
        if nval < cval:
            cx, cy, cval = nx, ny, nval
        else:
            # acceptance probability: exp((current - new) / T)
            # (higher when new is only slightly worse, or T is high)
            if T > min_temperature:
                if rng.random() < np.exp((cval - nval) / T):
                    cx, cy, cval = nx, ny, nval
            # If T is extremely small, essentially greedy

        # Track best
        if cval < bval:
            bx, by, bval = cx, cy, cval
            no_improve = 0
        else:
            no_improve += 1

        # Cooling schedule
        T *= cooling_rate
        if T < min_temperature:
            T = min_temperature

        # Stagnation handling: increase step size modestly to explore more
        if no_improve >= step_size_increase_threshold:
            # Increase step but keep it bounded to the search space
            step *= 1.15
            if step > 0.5 * span:
                step = 0.5 * span
            no_improve = 0

        # Late-run convergence: shrink step size gradually
        if i >= shrink_start:
            step *= 0.999
            # Avoid collapsing to zero step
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
