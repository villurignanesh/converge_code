# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single public optimizer entrypoint:

    search_algorithm(...)

It performs bounded minimization of `evaluate_function(x, y)` using a tight
simulated annealing (SA) loop with:
- current and best states
- bounded neighbor proposals (clamped to `bounds`)
- Metropolis acceptance of worse moves to escape local minima
- geometric cooling schedule with a minimum temperature
- adaptive step size (expands when stagnating; can shrink late for convergence)

Notes:
- Avoids `np.random.*` because the environment may shadow `np.random`.
  Uses Python's built-in `random` module instead.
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
    iterations: int = 2000,
    bounds=(-5.0, 5.0),
    *,
    initial_temperature: float = 1.5,
    cooling_rate: float = 0.995,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.08,
    step_size_increase_threshold: int = 120,
):
    """Simulated annealing search for the minimum of `evaluate_function`.

    Args:
        iterations: Number of SA iterations.
        bounds: (min, max) bounds for both x and y.
        initial_temperature: Starting temperature for SA.
        cooling_rate: Geometric cooling multiplier applied each iteration.
        min_temperature: Lower clamp on temperature to avoid underflow.
        step_size_factor: Initial step size as a fraction of bounds range.
        step_size_increase_threshold: If no improvement for this many accepted
            moves, increase step size slightly to encourage exploration.

    Returns:
        (best_x, best_y, best_value)
    """

    lo, hi = float(bounds[0]), float(bounds[1])
    span = hi - lo
    if span <= 0:
        raise ValueError("bounds must be (min, max) with max > min")

    # RNG helpers (avoid any dependency on np.random which may be shadowed)
    u = _rand.uniform
    r = _rand.random

    # Initialize state
    current_x = u(lo, hi)
    current_y = u(lo, hi)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    temperature = float(initial_temperature)

    # Adaptive step size
    step_size = max(1e-12, abs(span) * float(step_size_factor))
    # Prevent excessively large initial jumps
    step_size = min(step_size, span)

    no_improvement_count = 0

    # Tight loop
    for i in range(int(iterations)):
        # Propose bounded neighbor
        nx = _clamp(current_x + u(-step_size, step_size), lo, hi)
        ny = _clamp(current_y + u(-step_size, step_size), lo, hi)

        new_value = evaluate_function(nx, ny)

        # Accept if better or with Metropolis criterion if worse
        dv = new_value - current_value
        if dv <= 0.0:
            accept = True
        else:
            t = temperature if temperature > min_temperature else min_temperature
            # exp(-dv/t) equivalent to exp((current-new)/t)
            accept = (r() < math.exp(-dv / t))

        if accept:
            current_x, current_y, current_value = nx, ny, new_value

            if new_value < best_value:
                best_x, best_y, best_value = nx, ny, new_value
                no_improvement_count = 0
            else:
                no_improvement_count += 1

        # Stagnation handling: increase exploration if stuck
        if no_improvement_count >= step_size_increase_threshold:
            step_size = min(span, step_size * 1.15)
            no_improvement_count = 0

        # Late-run convergence: gently shrink step size
        # (keep it simple and cheap; clamp to avoid freezing)
        if i > (iterations * 0.70):
            step_size = max(1e-10, step_size * 0.999)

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
