# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This module exposes a single entrypoint `search_algorithm(...)` implementing
simulated annealing (SA) to minimize `evaluate_function(x, y)`.

Key design goals:
- Avoid NumPy RNG usage (evaluation environment may shadow `np.random`).
- Keep the SA loop tight and low-overhead.
- Clamp all candidate points to bounds.
- Provide sensible hyperparameter defaults and simple stagnation handling.

The function returns (best_x, best_y, best_value).
"""

import math
import random as pyrandom


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def search_algorithm(
    iterations=2000,
    bounds=(-5.0, 5.0),
    initial_temperature=1.5,
    cooling_rate=0.997,
    min_temperature=1e-6,
    step_size_factor=0.08,
    step_size_increase_threshold=200,
    seed=None,
):
    """Minimize `evaluate_function(x, y)` using simulated annealing.

    Args:
        iterations: Total SA steps.
        bounds: Tuple (min, max) applied to both x and y.
        initial_temperature: Starting temperature.
        cooling_rate: Multiplicative cooling schedule per iteration.
        min_temperature: Lower bound for temperature.
        step_size_factor: Initial step size as fraction of bounds range.
        step_size_increase_threshold: If no improvement for this many steps,
            slightly increase step size to explore more.
        seed: Optional RNG seed for reproducibility.

    Returns:
        (best_x, best_y, best_value)
    """

    lo, hi = float(bounds[0]), float(bounds[1])
    if hi < lo:
        lo, hi = hi, lo

    rng = pyrandom.Random(seed)

    span = hi - lo
    # Initialize step size relative to the search space.
    step_size = max(1e-12, span * float(step_size_factor))

    # Initialize state uniformly in bounds.
    current_x = rng.uniform(lo, hi)
    current_y = rng.uniform(lo, hi)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    temperature = float(initial_temperature)
    no_improvement_count = 0

    # Local bindings for speed in the loop.
    clamp = _clamp
    exp = math.exp
    eval_fn = evaluate_function
    uniform = rng.uniform
    random01 = rng.random

    for i in range(int(iterations)):
        # Optionally shrink step size late in the run for convergence.
        # This is gentle so exploration isn't killed too early.
        if i > 0 and (i % 250 == 0):
            step_size *= 0.995
            if step_size < 1e-12:
                step_size = 1e-12

        # Propose a bounded neighbor move (uniform perturbation).
        nx = clamp(current_x + uniform(-step_size, step_size), lo, hi)
        ny = clamp(current_y + uniform(-step_size, step_size), lo, hi)
        new_value = eval_fn(nx, ny)

        delta = new_value - current_value

        # Accept if better, otherwise accept with SA probability.
        # Use exp((current-new)/T) == exp(-delta/T).
        if delta <= 0.0:
            accept = True
        else:
            t = temperature if temperature > min_temperature else min_temperature
            accept = (random01() < exp((-delta) / t))

        if accept:
            current_x, current_y, current_value = nx, ny, new_value

        # Track best solution found.
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: if stuck, slightly increase step size.
        if no_improvement_count >= step_size_increase_threshold:
            step_size *= 1.10
            # Keep step size within a reasonable range of the space.
            if step_size > span:
                step_size = span
            no_improvement_count = 0

        # Cool down.
        temperature *= cooling_rate
        if temperature < min_temperature:
            temperature = min_temperature

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize"""
    import numpy as np

    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
