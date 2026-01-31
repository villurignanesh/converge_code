# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file is structured around a single `search_algorithm(...)` entrypoint that
optimizes `evaluate_function(x, y)` over a bounded 2D domain.

Implementation notes:
- Uses simulated annealing (SA) instead of pure random search.
- Maintains `current` and `best` states.
- Proposes bounded neighbor moves and accepts worse moves with the SA criterion
  to escape local minima.
- Includes a cooling schedule and adaptive step size with stagnation handling.
- Uses a local NumPy Generator RNG (`np.random.default_rng`) to avoid issues
  if `np.random` has been overwritten elsewhere.
"""

import numpy as np


def _clamp(v: float, lo: float, hi: float) -> float:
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
    step_size_increase_threshold: int = 250,
):
    """Simulated annealing search to minimize `evaluate_function(x, y)`.

    Args:
        iterations: Total iterations.
        bounds: (min, max) bounds for both x and y.
        initial_temperature: Starting temperature for SA.
        cooling_rate: Multiplicative temperature decay each iteration.
        min_temperature: Lower clamp for temperature.
        step_size_factor: Initial step size as a fraction of the bounds range.
        step_size_increase_threshold: When no improvement persists for this many
            steps, slightly increase exploration step size.

    Returns:
        (best_x, best_y, best_value)
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    span = hi - lo
    if span <= 0:
        raise ValueError("bounds must be (min, max) with max > min")

    # Local RNG (robust to environments where `np.random` was monkey-patched)
    rng = np.random.default_rng()
    rand = rng.random
    uniform = rng.uniform

    # Initialize
    current_x = float(uniform(lo, hi))
    current_y = float(uniform(lo, hi))
    current_value = float(evaluate_function(current_x, current_y))

    best_x, best_y, best_value = current_x, current_y, current_value

    temperature = float(initial_temperature)

    # Adaptive step size
    step_size = max(1e-12, float(step_size_factor) * span)
    max_step_size = 0.5 * span
    min_step_size = 1e-12

    no_improvement_count = 0

    for i in range(int(iterations)):
        # Propose a neighbor move (bounded)
        dx = (uniform(-1.0, 1.0)) * step_size
        dy = (uniform(-1.0, 1.0)) * step_size

        new_x = _clamp(current_x + dx, lo, hi)
        new_y = _clamp(current_y + dy, lo, hi)

        new_value = float(evaluate_function(new_x, new_y))

        # SA acceptance: accept improvements always; accept worse moves sometimes
        delta = new_value - current_value
        if delta <= 0.0:
            accept = True
        else:
            t = temperature if temperature > min_temperature else min_temperature
            # Accept with probability exp(-(delta)/t)
            accept = rand() < np.exp(-delta / t)

        if accept:
            current_x, current_y, current_value = new_x, new_y, new_value

        # Track best
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: increase exploration slightly when stuck
        if no_improvement_count >= step_size_increase_threshold:
            step_size = min(max_step_size, step_size * 1.15)
            no_improvement_count = 0

        # Optional convergence late: shrink step size in the last third
        if i > (iterations * 2) // 3:
            step_size = max(min_step_size, step_size * 0.999)

        # Cool down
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
