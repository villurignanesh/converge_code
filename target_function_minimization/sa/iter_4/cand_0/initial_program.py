# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve

This module provides a single entry-point search routine, `search_algorithm`,
which minimizes `evaluate_function(x, y)` over a bounded 2D domain.

The search uses simulated annealing (SA): it maintains a current state and a
best-so-far state, proposes bounded neighbor moves, and sometimes accepts worse
moves based on a temperature schedule to escape local minima.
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
    iterations=1000,
    bounds=(-5, 5),
    initial_temperature=1.0,
    cooling_rate=0.995,
    step_size_factor=0.2,
    step_size_increase_threshold=100,
    min_temperature=1e-6,
):
    """Minimize `evaluate_function(x, y)` using simulated annealing.

    Args:
        iterations: Number of SA iterations.
        bounds: Tuple (min, max) for both x and y.
        initial_temperature: Starting temperature for annealing.
        cooling_rate: Multiplicative cooling factor per iteration.
        step_size_factor: Initial step size as a fraction of (bounds range).
        step_size_increase_threshold: If no improvement for this many steps,
            slightly increase step size to encourage exploration.
        min_temperature: Lower clamp for temperature.

    Returns:
        (best_x, best_y, best_value)
    """
    lo, hi = bounds
    span = hi - lo

    # Use Python's random module to avoid any dependency on np.random.*,
    # which may be shadowed/overwritten in this environment.
    u = _rand.uniform
    r = _rand.random

    # Initialize current and best at a random point.
    current_x = u(lo, hi)
    current_y = u(lo, hi)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    temperature = float(initial_temperature) if initial_temperature > 0 else 1.0
    step_size = max(1e-12, float(step_size_factor) * span)

    no_improvement_count = 0

    # Tight loop: minimize overhead inside the iteration.
    for i in range(int(iterations)):
        # Propose a bounded neighbor move.
        nx = _clamp(current_x + u(-step_size, step_size), lo, hi)
        ny = _clamp(current_y + u(-step_size, step_size), lo, hi)
        new_value = evaluate_function(nx, ny)

        # Accept if better, or sometimes if worse (SA acceptance).
        dv = new_value - current_value
        if dv <= 0.0:
            accept = True
        else:
            t = temperature
            if t <= min_temperature:
                accept = False
            else:
                # exp((current-new)/T) == exp(-dv/T)
                accept = (r() < math.exp(-dv / t))

        if accept:
            current_x, current_y, current_value = nx, ny, new_value

        # Track best-so-far.
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: increase exploration when stuck.
        if step_size_increase_threshold and no_improvement_count >= step_size_increase_threshold:
            step_size = min(span, step_size * 1.05)
            no_improvement_count = 0

        # Late-run convergence: gently shrink step size.
        # (Keeps exploration early, improves refinement near the end.)
        if iterations > 0:
            frac_done = (i + 1) / float(iterations)
            if frac_done > 0.7:
                step_size = max(1e-12, step_size * 0.999)

        # Cooling schedule.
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
