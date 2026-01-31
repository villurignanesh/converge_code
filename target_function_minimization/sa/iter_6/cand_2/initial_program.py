# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This module exposes a single entrypoint `search_algorithm(...)` which
optimizes `evaluate_function(x, y)` within given bounds.

The implementation uses simulated annealing (SA): it keeps a current state
and a best-so-far state, proposes local neighbor moves, and sometimes accepts
worse moves based on a temperature schedule to escape local minima.
"""

import numpy as np


def search_algorithm(
    iterations: int = 1500,
    bounds=(-5.0, 5.0),
    initial_temperature: float = 1.0,
    cooling_rate: float = 0.995,
    step_size_factor: float = 0.15,
    step_size_increase_threshold: int = 150,
    min_temperature: float = 1e-6,
):
    """Minimize `evaluate_function(x, y)` with simulated annealing.

    Args:
        iterations: Number of optimization steps.
        bounds: (min, max) bounds for both x and y.
        initial_temperature: Starting temperature for SA.
        cooling_rate: Multiplicative cooling factor applied each iteration.
        step_size_factor: Initial step size as a fraction of bounds range.
        step_size_increase_threshold: If no improvement for this many steps,
            slightly increase step size to encourage exploration.
        min_temperature: Lower clamp for temperature.

    Returns:
        (best_x, best_y, best_value)
    """

    b0, b1 = float(bounds[0]), float(bounds[1])
    if b1 < b0:
        b0, b1 = b1, b0
    span = b1 - b0

    # Use a local RNG to avoid any global np.random shadowing issues.
    rng = np.random.default_rng()

    # Initialize current and best at a random point.
    current_x = rng.uniform(b0, b1)
    current_y = rng.uniform(b0, b1)
    current_value = evaluate_function(current_x, current_y)

    best_x = current_x
    best_y = current_y
    best_value = current_value

    temperature = float(initial_temperature)
    # Initial step size based on bounds range; keep within sane limits.
    step_size = max(1e-12, float(step_size_factor) * span)

    no_improvement_count = 0

    # Tight loop: scalar math, inline clamp.
    for i in range(int(iterations)):
        # Propose a bounded neighbor move using Gaussian perturbation.
        nx = current_x + rng.normal(0.0, step_size)
        ny = current_y + rng.normal(0.0, step_size)

        # Clamp to bounds.
        if nx < b0:
            nx = b0
        elif nx > b1:
            nx = b1
        if ny < b0:
            ny = b0
        elif ny > b1:
            ny = b1

        new_value = evaluate_function(nx, ny)

        # SA acceptance: always accept improvements; sometimes accept worse.
        delta = new_value - current_value
        if delta <= 0.0:
            accept = True
        else:
            t = temperature
            if t < min_temperature:
                t = min_temperature
            # Accept with probability exp((current-new)/T) == exp(-delta/T)
            accept = rng.random() < np.exp(-delta / t)

        if accept:
            current_x, current_y, current_value = nx, ny, new_value

        # Track best.
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: slightly increase exploration if stuck.
        if no_improvement_count >= step_size_increase_threshold:
            step_size *= 1.05
            # Prevent runaway step sizes.
            max_step = span
            if step_size > max_step:
                step_size = max_step
            no_improvement_count = 0

        # Late-run convergence: slowly shrink step size.
        # (Keeps exploration early; finer search later.)
        if i > (iterations * 0.6):
            step_size *= 0.999
            min_step = span * 1e-6
            if step_size < min_step:
                step_size = min_step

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
