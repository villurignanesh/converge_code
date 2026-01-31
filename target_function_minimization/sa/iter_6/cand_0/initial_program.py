# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This module exposes a single `search_algorithm(...)` that performs simulated
annealing over a 2D continuous domain to minimize `evaluate_function(x, y)`.

Key properties:
- Maintains both `current` and `best` states.
- Proposes bounded neighbor moves (Gaussian perturbations).
- Accepts worse moves probabilistically to escape local minima.
- Uses a cooling schedule with a minimum temperature.
- Adapts `step_size` based on stagnation and late-run convergence.

The implementation intentionally keeps the inner loop tight.
"""

import numpy as np


def search_algorithm(
    iterations: int = 2000,
    bounds=(-5.0, 5.0),
    initial_temperature: float = 1.0,
    cooling_rate: float = 0.995,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.10,
    step_size_increase_threshold: int = 200,
):
    """Simulated annealing minimization for `evaluate_function`.

    Args:
        iterations: Number of SA steps.
        bounds: (min, max) bounds for both x and y.
        initial_temperature: Starting temperature.
        cooling_rate: Multiplicative cooling per iteration.
        min_temperature: Clamp for temperature to avoid underflow.
        step_size_factor: Initial step size as a fraction of bounds range.
        step_size_increase_threshold: If no best improvement for this many
            steps, slightly increase exploration.

    Returns:
        (best_x, best_y, best_value)
    """
    b0 = float(bounds[0])
    b1 = float(bounds[1])
    span = b1 - b0
    if span <= 0:
        raise ValueError("bounds must be (min, max) with max > min")

    # Local RNG to avoid any global np.random shadowing issues.
    rng = np.random.default_rng()

    # Initialize.
    x = rng.uniform(b0, b1)
    y = rng.uniform(b0, b1)
    cur_val = evaluate_function(x, y)

    best_x = x
    best_y = y
    best_val = cur_val

    # Step size is relative to the bounds range.
    step = max(1e-12, float(step_size_factor) * span)

    T = float(initial_temperature)
    if T <= 0.0:
        T = 1e-12

    no_improve = 0
    # Late-run convergence: gradually shrink steps near the end.
    shrink_start = int(iterations * 0.70)

    for i in range(int(iterations)):
        # Propose a bounded neighbor move.
        nx = x + rng.normal(0.0, step)
        ny = y + rng.normal(0.0, step)

        # Inline clamp (faster than calling a helper).
        if nx < b0:
            nx = b0
        elif nx > b1:
            nx = b1
        if ny < b0:
            ny = b0
        elif ny > b1:
            ny = b1

        new_val = evaluate_function(nx, ny)

        # Accept rule: always accept better; sometimes accept worse.
        delta = new_val - cur_val
        if delta <= 0.0:
            x, y, cur_val = nx, ny, new_val
        else:
            # Probability exp((current-new)/T) == exp(-delta/T)
            t = T if T > min_temperature else min_temperature
            if rng.random() < np.exp(-delta / t):
                x, y, cur_val = nx, ny, new_val

        # Track global best.
        if cur_val < best_val:
            best_val = cur_val
            best_x = x
            best_y = y
            no_improve = 0
        else:
            no_improve += 1

        # Stagnation handling: slightly increase exploration when stuck.
        if no_improve >= step_size_increase_threshold:
            step *= 1.10
            # Keep step size sane relative to bounds.
            max_step = 0.50 * span
            if step > max_step:
                step = max_step
            no_improve = 0

        # Late-run convergence: shrink step size to refine the minimum.
        if i >= shrink_start:
            step *= 0.999
            min_step = 1e-6 * span
            if step < min_step:
                step = min_step

        # Cooling schedule.
        T *= cooling_rate
        if T < min_temperature:
            T = min_temperature

    return best_x, best_y, best_val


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
