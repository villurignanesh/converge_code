# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single entrypoint `search_algorithm(...)` implementing
simulated annealing (SA) for 2D continuous minimization.

Design goals:
- Keep the main loop tight.
- Separate objective evaluation into `evaluate_function(x, y)`.
- Maintain `current` and `best` states.
- Propose bounded neighbor moves (clamped to `bounds`).
- Accept worse moves via Metropolis criterion to escape local minima.
- Cooling schedule with `temperature *= cooling_rate`, clamped by `min_temperature`.
- Adaptive `step_size`:
  * Initialized from bounds via `step_size_factor`.
  * Mild acceptance-rate control.
  * Stagnation handling that increases exploration; optional restarts.
"""

import numpy as np


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def search_algorithm(
    iterations: int = 3000,
    bounds=(-5.0, 5.0),
    initial_temperature: float = 6.0,
    cooling_rate: float = 0.9985,
    min_temperature: float = 1e-6,
    step_size_factor: float = 0.12,
    step_size_increase_threshold: int = 200,
    restart_every_stagnations: int = 3,
    seed=None,
):
    """Simulated annealing minimizer.

    Args:
        iterations: Total SA iterations.
        bounds: Tuple (min, max) applied to both x and y.
        initial_temperature: Starting temperature for Metropolis acceptance.
        cooling_rate: Multiplicative decay per iteration.
        min_temperature: Lower clamp for temperature.
        step_size_factor: Initial step size as fraction of bounds range.
        step_size_increase_threshold: If no best improvement for this many
            iterations, increase step_size to explore.
        restart_every_stagnations: Perform a random restart of `current` after
            this many stagnation events (best is preserved). Set 0 to disable.
        seed: Optional RNG seed.

    Returns:
        (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)

    lo, hi = float(bounds[0]), float(bounds[1])
    span = hi - lo

    # Initialize step size from bounds.
    step = max(1e-12, float(step_size_factor) * span)
    step_min = 1e-12
    step_max = span

    # Initialize current and best.
    cx = rng.uniform(lo, hi)
    cy = rng.uniform(lo, hi)
    cval = evaluate_function(cx, cy)

    bx, by, bval = cx, cy, cval

    T = float(initial_temperature)
    if T <= 0.0:
        T = 1.0

    # Counters for adaptivity.
    no_improve = 0
    stagnation_events = 0

    # Acceptance-rate control window.
    win = 50
    acc = 0
    tried = 0

    # Local bindings for speed.
    evalf = evaluate_function
    exp = np.exp
    uni = rng.random
    normal = rng.normal

    for i in range(int(iterations)):
        # Propose a neighbor using Gaussian perturbation.
        # Scale step slightly with temperature for coarse-to-fine behavior.
        # (clamped to avoid collapsing too early)
        temp_scale = T / initial_temperature
        local_step = step * (0.25 + 0.75 * temp_scale)

        nx = cx + normal(0.0, local_step)
        ny = cy + normal(0.0, local_step)

        # Clamp to bounds.
        nx = _clamp(nx, lo, hi)
        ny = _clamp(ny, lo, hi)

        nval = evalf(nx, ny)

        d = nval - cval  # minimize
        accept = False
        if d <= 0.0:
            accept = True
        else:
            # Metropolis acceptance (avoid division by 0 via min_temperature clamp).
            if uni() < exp(-d / (T if T > min_temperature else min_temperature)):
                accept = True

        if accept:
            cx, cy, cval = nx, ny, nval
            acc += 1

        tried += 1

        # Track best found.
        if cval < bval:
            bx, by, bval = cx, cy, cval
            no_improve = 0
        else:
            no_improve += 1

        # Cooling.
        T *= cooling_rate
        if T < min_temperature:
            T = min_temperature

        # Adapt step size based on recent acceptance rate.
        if tried >= win:
            rate = acc / tried
            # Target a moderate acceptance rate.
            if rate > 0.55:
                step *= 1.08
            elif rate < 0.25:
                step *= 0.92
            # Clamp step.
            if step < step_min:
                step = step_min
            elif step > step_max:
                step = step_max
            acc = 0
            tried = 0

        # Stagnation handling: increase exploration if best hasn't improved.
        if no_improve >= step_size_increase_threshold:
            step *= 1.25
            if step > step_max:
                step = step_max
            no_improve = 0
            stagnation_events += 1

            # Optional random restart of current to escape deep local traps.
            if restart_every_stagnations and stagnation_events % int(restart_every_stagnations) == 0:
                cx = rng.uniform(lo, hi)
                cy = rng.uniform(lo, hi)
                cval = evalf(cx, cy)

        # Late-run convergence: gently shrink step when temperature is low.
        # Keep it mild to avoid premature convergence.
        if i > (iterations * 0.75) and T <= (initial_temperature * 0.05):
            step *= 0.999
            if step < step_min:
                step = step_min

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
