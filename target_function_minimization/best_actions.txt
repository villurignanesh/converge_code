# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single entrypoint, `search_algorithm(...)`, which uses
simulated annealing (SA) to minimize `evaluate_function(x, y)`.

Key properties:
- No NumPy RNG usage (the evaluation environment may shadow `np.random`).
- Maintains both `current` and `best` states.
- Proposes bounded neighbor moves with adaptive step size.
- Accepts worse moves with exp((current-new)/T) to escape local minima.
- Cooling schedule with a minimum temperature clamp.
- Stagnation handling to increase exploration when stuck.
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
    initial_temperature=1.0,
    cooling_rate=0.995,
    step_size_factor=0.10,
    step_size_increase_threshold=200,
    min_temperature=1e-9,
    seed=None,
):
    """Simulated annealing minimization over a 2D bounded domain.

    Args:
        iterations: Number of SA iterations.
        bounds: (min, max) for both x and y.
        initial_temperature: Starting temperature.
        cooling_rate: Multiplicative cooling factor per iteration.
        step_size_factor: Initial step size as a fraction of (max-min).
        step_size_increase_threshold: If no improvement for this many steps,
            slightly increase step size to encourage exploration.
        min_temperature: Lower clamp for temperature.
        seed: Optional RNG seed.

    Returns:
        (best_x, best_y, best_value)
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    span = hi - lo

    rng = pyrandom.Random(seed)

    # Initialize at a random point
    current_x = rng.uniform(lo, hi)
    current_y = rng.uniform(lo, hi)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    temperature = float(initial_temperature)
    # Step size initialized from bounds range
    step_size = max(1e-12, float(step_size_factor) * span)

    no_improvement_count = 0

    for i in range(int(iterations)):
        # Propose neighbor using Gaussian perturbation
        nx = current_x + rng.gauss(0.0, step_size)
        ny = current_y + rng.gauss(0.0, step_size)

        # Clamp to bounds to avoid invalid evaluations
        nx = _clamp(nx, lo, hi)
        ny = _clamp(ny, lo, hi)

        new_value = evaluate_function(nx, ny)

        # Accept if improved; otherwise accept probabilistically
        # (for minimization): accept worse with exp((current-new)/T)
        delta = new_value - current_value
        accept = False
        if delta <= 0.0:
            accept = True
        else:
            t = temperature if temperature > min_temperature else min_temperature
            # Guard against overflow/underflow in exp
            p = math.exp(-delta / t) if t > 0.0 else 0.0
            if rng.random() < p:
                accept = True

        if accept:
            current_x, current_y, current_value = nx, ny, new_value

        # Track global best
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: increase exploration when stuck
        if no_improvement_count >= step_size_increase_threshold:
            step_size *= 1.10
            # Keep step size reasonable relative to domain
            if step_size > 0.5 * span:
                step_size = 0.5 * span
            no_improvement_count = 0

        # Optionally shrink step size late in the run for convergence
        # (simple schedule: gradually reduce over time)
        if iterations > 0:
            frac = (i + 1) / float(iterations)
            if frac > 0.70:
                step_size *= 0.999
                if step_size < 1e-12:
                    step_size = 1e-12

        # Cooling schedule
        temperature *= float(cooling_rate)
        if temperature < min_temperature:
            temperature = min_temperature

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize"""
    # Uses numpy trig functions in the environment; keep as-is.
    import numpy as np

    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
