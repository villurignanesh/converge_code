# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single entrypoint, `search_algorithm(...)`, which uses
simulated annealing (SA) to minimize `evaluate_function(x, y)`.

Key properties:
- No NumPy RNG usage (the evaluation environment may shadow `np.random`).
- Maintains both `current` and `best` states.
- Proposes bounded neighbor moves (mixture: local Gaussian + occasional uniform jump).
- Accepts worse moves with exp((current-new)/T) to escape local minima.
- Cooling schedule with a minimum temperature clamp.
- Stagnation handling via step-size increase and optional temperature reheat.
- Acceptance-rate tracking to adapt step size toward a target window.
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
    iterations=2500,
    bounds=(-5.0, 5.0),
    initial_temperature=12.0,
    cooling_rate=0.9985,
    step_size_factor=0.12,
    step_size_increase_threshold=140,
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
            increase step size (and optionally reheat) to encourage exploration.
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
    max_step = 0.75 * span

    no_improvement_count = 0

    # Acceptance-rate tracking to adapt step size (keep overhead low)
    window = 60
    accepted_in_window = 0
    tried_in_window = 0

    for i in range(int(iterations)):
        # Neighbor proposal: mostly local Gaussian; sometimes a wider uniform jump
        # to improve domain coverage early.
        if rng.random() < 0.18:
            nx = current_x + rng.uniform(-2.5 * step_size, 2.5 * step_size)
            ny = current_y + rng.uniform(-2.5 * step_size, 2.5 * step_size)
        else:
            nx = current_x + rng.gauss(0.0, step_size)
            ny = current_y + rng.gauss(0.0, step_size)

        # Clamp to bounds to avoid invalid evaluations
        nx = _clamp(nx, lo, hi)
        ny = _clamp(ny, lo, hi)

        new_value = evaluate_function(nx, ny)

        # Accept if improved; otherwise accept probabilistically.
        delta = new_value - current_value
        accept = False
        if delta <= 0.0:
            accept = True
        else:
            t = temperature if temperature > min_temperature else min_temperature
            # exp(-(new-current)/T)
            # Guard for extremely small t and large delta: exp(-big)->0
            p = math.exp(-delta / t) if t > 0.0 else 0.0
            if rng.random() < p:
                accept = True

        tried_in_window += 1
        if accept:
            current_x, current_y, current_value = nx, ny, new_value
            accepted_in_window += 1

        # Track global best (strict improvement)
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: increase exploration when stuck.
        if no_improvement_count >= step_size_increase_threshold:
            # Increase step size modestly and reheat a bit (capped)
            step_size *= 1.18
            if step_size > max_step:
                step_size = max_step
            # One-off reheat (bounded)
            temperature *= 2.0
            cap = max(float(initial_temperature), 1.0) * 4.0
            if temperature > cap:
                temperature = cap
            no_improvement_count = 0

        # Acceptance-rate driven step-size adaptation
        if tried_in_window >= window:
            acc_rate = accepted_in_window / float(tried_in_window)
            # Target acceptance in ~[0.25, 0.45]
            if acc_rate < 0.20:
                step_size *= 0.88  # too few accepts -> smaller steps
            elif acc_rate > 0.55:
                step_size *= 1.10  # too many accepts -> steps too small
            # Clamp
            if step_size < 1e-12:
                step_size = 1e-12
            elif step_size > max_step:
                step_size = max_step
            accepted_in_window = 0
            tried_in_window = 0

        # Late-stage convergence: shrink step size more noticeably
        if iterations > 0:
            frac = (i + 1) / float(iterations)
            if frac > 0.78:
                step_size *= 0.992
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
