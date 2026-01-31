# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This module provides a single entry search routine, `search_algorithm(...)`,
which minimizes `evaluate_function(x, y)` over a bounded 2D domain.

The optimizer is Simulated Annealing (SA):
- Maintains a `current` state and a `best` state.
- Proposes bounded neighbor moves.
- Accepts worse moves with probability exp((current_value - new_value) / T)
  to help escape local minima.
- Uses a geometric cooling schedule with clamping to `min_temperature`.
- Adjusts `step_size` when stagnating (increase exploration), and optionally
  shrinks late in the run for convergence.

Returns:
    (best_x, best_y, best_value)
"""

import numpy as np


def search_algorithm(
    iterations: int = 1000,
    bounds=(-5.0, 5.0),
    initial_temperature: float = 1.0,
    cooling_rate: float = 0.995,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.15,
    step_size_increase_threshold: int = 75,
):
    """Simulated annealing minimization over (x, y) within `bounds`.

    Args:
        iterations: Number of SA iterations.
        bounds: Tuple (min, max) for both x and y.
        initial_temperature: Starting temperature for SA.
        cooling_rate: Multiplicative cooling per iteration.
        min_temperature: Lower clamp for temperature.
        step_size_factor: Initial step size as a fraction of (max-min).
        step_size_increase_threshold: If no best improvement for this many
            steps, increase `step_size` slightly to encourage exploration.

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    bmin = float(bounds[0])
    bmax = float(bounds[1])
    span = bmax - bmin

    # Initialize
    cx = np.random.uniform(bmin, bmax)
    cy = np.random.uniform(bmin, bmax)
    cval = evaluate_function(cx, cy)

    bx = cx
    by = cy
    bval = cval

    # Hyperparameters / state
    temperature = float(initial_temperature)
    if temperature <= 0.0:
        temperature = 1.0

    step_size = float(step_size_factor) * span
    if step_size <= 0.0:
        step_size = 0.1 * span

    no_improvement_count = 0
    # Late-run convergence: shrink step size after this fraction of iterations.
    shrink_start = int(0.75 * iterations) if iterations > 0 else 0

    for i in range(iterations):
        # Propose neighbor move (uniform in a square neighborhood)
        dx = (np.random.random() * 2.0 - 1.0) * step_size
        dy = (np.random.random() * 2.0 - 1.0) * step_size
        nx = cx + dx
        ny = cy + dy

        # Clamp to bounds to avoid invalid evaluations
        if nx < bmin:
            nx = bmin
        elif nx > bmax:
            nx = bmax
        if ny < bmin:
            ny = bmin
        elif ny > bmax:
            ny = bmax

        nval = evaluate_function(nx, ny)

        # Accept if better, else probabilistically accept
        if nval <= cval:
            cx, cy, cval = nx, ny, nval
        else:
            # Guard against underflow/zero temperature
            t = temperature if temperature > min_temperature else min_temperature
            # Probability of accepting a worse move
            if np.random.random() < np.exp((cval - nval) / t):
                cx, cy, cval = nx, ny, nval

        # Track global best
        if cval < bval:
            bx, by, bval = cx, cy, cval
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: slightly increase step size to explore
        if no_improvement_count >= step_size_increase_threshold:
            step_size *= 1.15
            # Keep step size within a reasonable fraction of the domain span
            max_step = 0.5 * span
            if step_size > max_step:
                step_size = max_step
            no_improvement_count = 0

        # Optional late-run shrink for convergence
        if i >= shrink_start and iterations > 0:
            step_size *= 0.999
            min_step = 1e-6 * span
            if step_size < min_step:
                step_size = min_step

        # Cooling schedule
        temperature *= cooling_rate
        if temperature < min_temperature:
            temperature = min_temperature

    return bx, by, bval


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
