# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single main entrypoint `search_algorithm(...)` which
minimizes `evaluate_function(x, y)` over a bounded 2D domain.

The search is performed using a lightweight simulated annealing loop:
- Maintain `current` and `best` states
- Propose bounded neighbor moves with an adaptive step size
- Accept worse moves with a Boltzmann probability to escape local minima
- Cool temperature each iteration
- Handle stagnation by increasing exploration
"""

import numpy as np


def search_algorithm(
    iterations: int = 1000,
    bounds=(-5.0, 5.0),
    *,
    initial_temperature: float = 1.0,
    cooling_rate: float = 0.995,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.15,
    step_size_increase_threshold: int = 80,
):
    """Simulated annealing minimization over (x, y).

    Args:
        iterations: Number of iterations to run.
        bounds: Tuple(min, max) shared for x and y.
        initial_temperature: Starting temperature for annealing.
        cooling_rate: Multiplicative cooling per iteration.
        min_temperature: Lower clamp on temperature to avoid underflow.
        step_size_factor: Initial step size as factor of (max-min).
        step_size_increase_threshold: If no improvement for this many
            iterations, slightly increase step size to escape stagnation.

    Returns:
        (best_x, best_y, best_value)
    """
    b0 = float(bounds[0])
    b1 = float(bounds[1])
    if b1 < b0:
        b0, b1 = b1, b0
    span = b1 - b0

    # Initialize temperature and step size
    t = float(initial_temperature)
    if t <= 0.0:
        t = 1e-3
    cooling = float(cooling_rate)
    if not (0.0 < cooling < 1.0):
        cooling = 0.995

    step = float(step_size_factor) * span
    if step <= 0.0:
        step = 1e-3 * (span if span > 0.0 else 1.0)

    # Initial state
    cur_x = np.random.uniform(b0, b1)
    cur_y = np.random.uniform(b0, b1)
    cur_v = evaluate_function(cur_x, cur_y)

    best_x = cur_x
    best_y = cur_y
    best_v = cur_v

    no_improve = 0

    # Tight loop: avoid allocations; use local bindings
    rng = np.random
    exp = np.exp
    clip = np.clip
    eval_fn = evaluate_function

    # Late-run convergence: shrink after 75% iterations
    shrink_start = int(iterations * 0.75)

    for i in range(int(iterations)):
        # Propose a neighbor move (Gaussian step)
        nx = cur_x + rng.normal(0.0, step)
        ny = cur_y + rng.normal(0.0, step)

        # Clamp to bounds to avoid invalid evaluations
        nx = float(clip(nx, b0, b1))
        ny = float(clip(ny, b0, b1))

        nv = eval_fn(nx, ny)

        dv = nv - cur_v  # negative is improvement
        if dv <= 0.0:
            # Always accept improvements
            cur_x, cur_y, cur_v = nx, ny, nv
        else:
            # Accept worse moves with probability exp(-dv / t)
            # (written as exp((cur_v-nv)/t) per spec)
            tt = t if t > min_temperature else min_temperature
            if rng.random() < exp((-dv) / tt):
                cur_x, cur_y, cur_v = nx, ny, nv

        # Track best
        if cur_v < best_v:
            best_x, best_y, best_v = cur_x, cur_y, cur_v
            no_improve = 0
        else:
            no_improve += 1

        # Stagnation handling: slightly increase exploration when stuck
        if no_improve >= int(step_size_increase_threshold):
            step *= 1.15
            # Keep step size sane relative to domain
            if step > span:
                step = span
            no_improve = 0

        # Late-run convergence: gradually shrink step size
        if i >= shrink_start:
            step *= 0.999
            # Floor to a tiny fraction of the domain to avoid freezing
            min_step = 1e-6 * (span if span > 0.0 else 1.0)
            if step < min_step:
                step = min_step

        # Cooling schedule
        t *= cooling
        if t < min_temperature:
            t = min_temperature

    return best_x, best_y, best_v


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
