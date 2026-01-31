# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file is structured around a single `search_algorithm(...)` function that
calls a separate `evaluate_function(x, y)` and returns (best_x, best_y, best_value).

The search uses Simulated Annealing:
- Maintain `current` and `best` states
- Propose bounded neighbor moves
- Accept worse moves with probability exp((current_value - new_value) / temperature)
- Cool temperature each iteration with a clamp to `min_temperature`
- Adapt `step_size` based on stagnation and late-run convergence
"""

import numpy as np


def search_algorithm(
    iterations: int = 1000,
    bounds=(-5.0, 5.0),
    initial_temperature: float = 1.0,
    cooling_rate: float = 0.995,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.1,
    step_size_increase_threshold: int = 80,
):
    """Simulated annealing minimization over a 2D bounded domain.

    Args:
        iterations: Number of iterations to run.
        bounds: (min, max) bounds for both x and y.
        initial_temperature: Starting temperature for annealing.
        cooling_rate: Multiplicative cooling factor applied each iteration.
        min_temperature: Lower bound for temperature.
        step_size_factor: Initial step size as a fraction of (bounds_range).
        step_size_increase_threshold: If no improvement for this many steps,
            increase exploration by slightly increasing step size.

    Returns:
        (best_x, best_y, best_value)
    """
    b0, b1 = float(bounds[0]), float(bounds[1])
    if b1 < b0:
        b0, b1 = b1, b0
    span = b1 - b0
    if span <= 0:
        # Degenerate bounds; evaluate the only possible point.
        v = evaluate_function(b0, b0)
        return b0, b0, v

    # Use a local RNG to avoid issues if np.random is overwritten externally.
    rng = np.random.default_rng()
    rng_uniform = rng.uniform
    rng_random = rng.random

    def clamp(v: float) -> float:
        return b0 if v < b0 else (b1 if v > b1 else v)

    # Initialize
    current_x = rng_uniform(b0, b1)
    current_y = rng_uniform(b0, b1)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    temperature = float(initial_temperature) if initial_temperature > 0 else 1.0

    # Step size initialized from bounds range
    step_size = max(1e-12, float(step_size_factor) * span)
    min_step_size = 1e-12
    max_step_size = span

    no_improvement_count = 0

    for i in range(int(iterations)):
        # Propose a neighbor move; symmetric perturbation
        dx = (rng_random() * 2.0 - 1.0) * step_size
        dy = (rng_random() * 2.0 - 1.0) * step_size

        new_x = clamp(current_x + dx)
        new_y = clamp(current_y + dy)
        new_value = evaluate_function(new_x, new_y)

        # Accept if better, else probabilistically accept depending on temperature
        delta = new_value - current_value
        if delta <= 0.0:
            accept = True
        else:
            # Escape local minima by accepting worse moves with probability
            # exp((current_value - new_value) / temperature) = exp(-delta / T)
            t = temperature if temperature > min_temperature else min_temperature
            accept = rng_random() < np.exp(-delta / t)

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
            step_size = min(max_step_size, step_size * 1.15)
            no_improvement_count = 0

        # Optionally shrink step size late in the run for convergence
        # (very light touch to avoid over-shrinking too early)
        if i > (iterations * 0.7):
            step_size = max(min_step_size, step_size * 0.999)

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
