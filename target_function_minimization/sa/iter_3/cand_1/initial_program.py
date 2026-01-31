# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This module exposes a single `search_algorithm(...)` entrypoint implementing
simulated annealing over a bounded 2D domain.

Key design points:
- Keep `evaluate_function(x, y)` separate from the search.
- Maintain `current` and `best` states.
- Propose bounded neighbor moves and accept worse moves with a Boltzmann
  probability to escape local minima.
- Cooling schedule with clamped minimum temperature.
- Adaptive step size with stagnation handling.

The evaluator expects `run_search()` to return (x, y) or (x, y, value).
"""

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
    initial_temperature: float = 1.0,
    cooling_rate: float = 0.995,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.10,
    step_size_increase_threshold: int = 200,
):
    """Minimize `evaluate_function(x, y)` over a bounded 2D box using simulated annealing.

    Args:
        iterations: Number of SA iterations.
        bounds: Tuple (min, max) bounds applied to both x and y.
        initial_temperature: Starting temperature.
        cooling_rate: Multiplicative cooling factor per iteration.
        min_temperature: Lower bound on the temperature.
        step_size_factor: Initial step size as a fraction of (bounds_range).
        step_size_increase_threshold: If no improvement for this many steps,
            slightly increase step size to explore.

    Returns:
        (best_x, best_y, best_value)
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    span = hi - lo

    # Use a local RNG to avoid issues if np.random is shadowed.
    rng = np.random.default_rng()
    rand = rng.random
    uniform = rng.uniform

    # Initialize current state.
    current_x = uniform(lo, hi)
    current_y = uniform(lo, hi)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    # Step size: based on bounds range.
    step_size = max(1e-12, float(step_size_factor) * span)
    temperature = max(float(initial_temperature), min_temperature)

    no_improvement_count = 0

    for i in range(int(iterations)):
        # Optionally shrink step size late for convergence.
        # Keep this very cheap.
        if i > (iterations * 0.75):
            step_size *= 0.999
            if step_size < 1e-12:
                step_size = 1e-12

        # Neighbor proposal (bounded).
        nx = current_x + uniform(-step_size, step_size)
        ny = current_y + uniform(-step_size, step_size)
        nx = _clamp(nx, lo, hi)
        ny = _clamp(ny, lo, hi)

        new_value = evaluate_function(nx, ny)

        # Accept if better, otherwise accept with SA probability.
        dv = new_value - current_value
        if dv <= 0.0:
            current_x, current_y, current_value = nx, ny, new_value
        else:
            # exp((current-new)/T) == exp(-dv/T)
            t = temperature
            if t > min_temperature:
                if rand() < np.exp(-dv / t):
                    current_x, current_y, current_value = nx, ny, new_value

        # Track global best.
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: increase exploration slightly when stuck.
        if no_improvement_count >= step_size_increase_threshold:
            step_size *= 1.10
            # keep step size bounded to avoid thrashing
            max_step = 0.5 * span
            if step_size > max_step:
                step_size = max_step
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
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
