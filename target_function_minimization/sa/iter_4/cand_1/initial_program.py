# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This module exposes a single optimization entrypoint:
- search_algorithm(...): simulated annealing over a bounded 2D domain.

The objective is defined in evaluate_function(x, y).

Notes:
- Uses Python's built-in `random` module for RNG to avoid environments where
  `np.random` may be overwritten.
- Keeps candidate points clamped within bounds.
"""

import math
import random as _rand
import numpy as np


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def search_algorithm(
    iterations=3000,
    bounds=(-5, 5),
    initial_temperature=1.0,
    cooling_rate=0.995,
    step_size_factor=0.08,
    step_size_increase_threshold=250,
    min_temperature=1e-6,
):
    """Simulated annealing search for the minimum of `evaluate_function`.

    Args:
        iterations: Number of proposals to evaluate.
        bounds: Tuple (min, max) applied to both x and y.
        initial_temperature: Starting temperature for annealing.
        cooling_rate: Multiplier applied each iteration to cool temperature.
        step_size_factor: Initial step size as a fraction of bounds range.
        step_size_increase_threshold: Iterations without improvement before
            slightly increasing step size to escape stagnation.
        min_temperature: Lower clamp for temperature.

    Returns:
        (best_x, best_y, best_value)
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    span = hi - lo

    # RNG: do not use np.random.* (may be overwritten in some environments)
    rand = _rand.random
    uniform = _rand.uniform

    # Initialize state
    current_x = uniform(lo, hi)
    current_y = uniform(lo, hi)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    # Hyperparameters / state
    temperature = float(initial_temperature)
    # Step size scales with bounds and is clamped to avoid overly tiny/huge moves
    step_size = max(1e-12, span * float(step_size_factor))
    max_step = span * 0.5

    no_improvement_count = 0

    for i in range(int(iterations)):
        # Propose a neighbor move (bounded)
        dx = uniform(-step_size, step_size)
        dy = uniform(-step_size, step_size)
        new_x = _clamp(current_x + dx, lo, hi)
        new_y = _clamp(current_y + dy, lo, hi)

        new_value = evaluate_function(new_x, new_y)

        # Accept if better, else accept with probability exp((cur-new)/T)
        if new_value <= current_value:
            accept = True
        else:
            t = temperature if temperature > min_temperature else min_temperature
            # If t is extremely small, acceptance probability becomes ~0
            accept_prob = math.exp((current_value - new_value) / t)
            accept = rand() < accept_prob

        if accept:
            current_x, current_y, current_value = new_x, new_y, new_value

        # Track best
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: increase exploration when stuck
        if no_improvement_count >= step_size_increase_threshold:
            step_size = min(max_step, step_size * 1.15)
            no_improvement_count = 0

        # Late-run convergence: gently shrink step size
        if i > (iterations * 0.7):
            step_size = max(span * 1e-4, step_size * 0.999)

        # Cooling schedule
        temperature *= cooling_rate
        if temperature < min_temperature:
            temperature = min_temperature

    return best_x, best_y, best_value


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
