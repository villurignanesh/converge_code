# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single entrypoint, `search_algorithm(...)`, which uses
simulated annealing (SA) to minimize `evaluate_function(x, y)`.

Key properties:
- Maintains both `current` and `best` states.
- Proposes bounded neighbor moves with an adaptive step size.
- Accepts worse moves with exp((current-new)/T) to escape local minima.
- Cooling schedule with a minimum temperature clamp.
- Stagnation handling increases exploration and can optionally reheat.
- All candidate points are clamped within bounds.

The loop is written to be tight and avoid per-iteration overhead.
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

    best_x = current_x
    best_y = current_y
    best_value = current_value

    temperature = float(initial_temperature)
    # Step size initialized from bounds range
    step_size = float(step_size_factor) * span
    if step_size < 1e-12:
        step_size = 1e-12

    no_improvement_count = 0

    # Acceptance-rate based step-size adaptation
    window = 60
    accepted_in_window = 0
    tried_in_window = 0

    # Mixture proposal: mostly local Gaussian, sometimes bounded uniform jump
    p_jump = 0.18

    # Local references for speed
    clamp = _clamp
    exp = math.exp
    rand = rng.random
    gauss = rng.gauss
    uniform = rng.uniform
    evalf = evaluate_function

    for i in range(int(iterations)):
        # Propose neighbor
        if rand() < p_jump:
            # Larger exploration: bounded-uniform jump around current
            r = step_size * 3.0
            nx = current_x + uniform(-r, r)
            ny = current_y + uniform(-r, r)
        else:
            nx = current_x + gauss(0.0, step_size)
            ny = current_y + gauss(0.0, step_size)

        # Clamp to bounds to avoid invalid evaluations
        nx = clamp(nx, lo, hi)
        ny = clamp(ny, lo, hi)

        new_value = evalf(nx, ny)

        # Accept if improved; otherwise accept probabilistically
        delta = new_value - current_value
        accept = False
        if delta <= 0.0:
            accept = True
        else:
            t = temperature
            if t < min_temperature:
                t = min_temperature
            # exp(-delta/t) with simple guards
            p = exp(-delta / t) if t > 0.0 else 0.0
            if rand() < p:
                accept = True

        tried_in_window += 1
        if accept:
            current_x, current_y, current_value = nx, ny, new_value
            accepted_in_window += 1

        # Track global best
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Adjust step size using acceptance rate over a rolling window
        if tried_in_window >= window:
            acc_rate = accepted_in_window / float(tried_in_window)
            # Target ~0.35 acceptance. Too low => steps too big; too high => too small.
            if acc_rate < 0.22:
                step_size *= 0.85
            elif acc_rate > 0.55:
                step_size *= 1.12

            # Clamp step size
            if step_size < 1e-12:
                step_size = 1e-12
            elif step_size > 0.6 * span:
                step_size = 0.6 * span

            accepted_in_window = 0
            tried_in_window = 0

        # Stagnation handling: increase exploration sooner when stuck
        if no_improvement_count >= step_size_increase_threshold:
            step_size *= 1.18
            if step_size > 0.65 * span:
                step_size = 0.65 * span

            # One-off reheat to escape local minima (capped)
            temperature *= 2.2
            cap_t = initial_temperature * 3.0
            if temperature > cap_t:
                temperature = cap_t

            no_improvement_count = 0

        # Late-stage convergence: shrink step size more aggressively
        if iterations > 0:
            frac = (i + 1) / float(iterations)
            if frac > 0.78:
                step_size *= 0.996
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
