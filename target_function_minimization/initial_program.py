# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single entrypoint, `search_algorithm(...)`, which uses
simulated annealing (SA) to minimize `evaluate_function(x, y)`.

Key properties:
- No NumPy RNG usage (the evaluation environment may shadow `np.random`).
- Maintains both `current` and `best` states.
- Proposes bounded neighbor moves (mixture of local Gaussian + occasional
  larger bounded-uniform jump) with adaptive step size.
- Accepts worse moves with exp((current-new)/T) to escape local minima.
- Cooling schedule with a minimum temperature clamp.
- Stagnation handling with step-size increase and optional temperature reheat.
- Optional late-stage step-size shrink for convergence.

The loop is kept tight to minimize overhead.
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
    initial_temperature=10.0,
    cooling_rate=0.9985,
    step_size_factor=0.12,
    step_size_increase_threshold=120,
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
            slightly increase step size (and optionally reheat) to encourage exploration.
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
    step_size = max(1e-12, float(step_size_factor) * span)

    no_improvement_count = 0

    # Acceptance-rate tracking to adapt step size toward a reasonable target.
    # Keep window small to reduce overhead.
    window = 50
    acc_count = 0
    prop_count = 0

    # Constants to avoid repeated attribute lookups in the loop.
    rrandom = rng.random
    runiform = rng.uniform
    rgauss = rng.gauss

    for i in range(int(iterations)):
        # --- Propose neighbor ---
        # Mostly local Gaussian move; occasionally do a larger bounded uniform jump
        # around current point to better cover the domain.
        if rrandom() < 0.20:
            # Bounded-uniform neighbor move (bigger exploration)
            dx = runiform(-step_size, step_size)
            dy = runiform(-step_size, step_size)
        else:
            dx = rgauss(0.0, step_size)
            dy = rgauss(0.0, step_size)

        nx = _clamp(current_x + dx, lo, hi)
        ny = _clamp(current_y + dy, lo, hi)

        new_value = evaluate_function(nx, ny)

        # --- Acceptance ---
        delta = new_value - current_value  # >0 means worse (minimization)
        accept = False
        if delta <= 0.0:
            accept = True
        else:
            t = temperature if temperature > min_temperature else min_temperature
            # Use exp(-(new-current)/T) = exp(-delta/T)
            p = math.exp(-delta / t) if t > 0.0 else 0.0
            if rrandom() < p:
                accept = True

        prop_count += 1
        if accept:
            current_x, current_y, current_value = nx, ny, new_value
            acc_count += 1

        # --- Track global best ---
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # --- Step-size adaptation (acceptance rate) ---
        if prop_count >= window:
            acc_rate = acc_count / float(prop_count)
            # Target moderate acceptance ~0.35 for balance
            if acc_rate < 0.22:
                step_size *= 0.90
            elif acc_rate > 0.55:
                step_size *= 1.10
            # Clamp step size
            if step_size < 1e-12:
                step_size = 1e-12
            elif step_size > 0.75 * span:
                step_size = 0.75 * span
            acc_count = 0
            prop_count = 0

        # --- Stagnation handling ---
        if no_improvement_count >= step_size_increase_threshold:
            # Increase exploration sooner when stuck
            step_size *= 1.25
            if step_size > 0.75 * span:
                step_size = 0.75 * span
            # One-off reheat to help escape deeper basins
            temperature *= 2.0
            if temperature < min_temperature:
                temperature = min_temperature
            no_improvement_count = 0

        # --- Late-stage convergence: shrink step size more aggressively ---
        if iterations > 0:
            frac = (i + 1) / float(iterations)
            if frac > 0.80:
                step_size *= 0.997
                if step_size < 1e-12:
                    step_size = 1e-12

        # --- Cooling schedule ---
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
