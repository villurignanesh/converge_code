# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This module exposes a single entrypoint, `search_algorithm(...)`, which performs
continuous minimization in a bounded 2D box using Simulated Annealing (SA).

Key characteristics:
- Separate objective: `evaluate_function(x, y)`
- SA keeps `current` and `best` states
- Neighbor proposals are bounded and clamped to `bounds`
- Metropolis acceptance allows escaping local minima
- Cooling schedule with a minimum temperature
- Adaptive step sizing driven by recent acceptance rate + stagnation handling
- Optional lightweight random restarts when stagnating
"""

import numpy as np


def search_algorithm(
    iterations: int = 2000,
    bounds=(-5.0, 5.0),
    initial_temperature: float = 6.0,
    cooling_rate: float = 0.999,
    step_size_factor: float = 0.12,
    step_size_increase_threshold: int = 250,
    min_temperature: float = 1e-6,
    restart_on_stagnation: bool = True,
    stagnation_restarts_every: int = 2,
    seed=None,
):
    """Simulated annealing minimization over a bounded 2D domain.

    Args:
        iterations: Number of SA iterations.
        bounds: Tuple (min, max) for both x and y.
        initial_temperature: Starting temperature.
        cooling_rate: Multiplicative cooling factor per iteration.
        step_size_factor: Initial step size as fraction of (bounds_range).
        step_size_increase_threshold: Iterations without best improvement before
            triggering a brief exploration boost.
        min_temperature: Lower clamp for temperature.
        restart_on_stagnation: If True, occasionally random-restart current state
            when stagnating (best is preserved).
        stagnation_restarts_every: Restart current every N stagnation boosts.
        seed: Optional RNG seed.

    Returns:
        (best_x, best_y, best_value)
    """
    rng = np.random.default_rng(seed)

    b0, b1 = float(bounds[0]), float(bounds[1])
    if b1 < b0:
        b0, b1 = b1, b0
    span = b1 - b0
    if span <= 0.0:
        # Degenerate bounds: evaluate exactly at the only point.
        x0 = b0
        y0 = b0
        v0 = evaluate_function(x0, y0)
        return x0, y0, v0

    # --- helpers (localized for speed) ---
    def clamp(v: float) -> float:
        if v < b0:
            return b0
        if v > b1:
            return b1
        return v

    # --- initialization ---
    current_x = rng.uniform(b0, b1)
    current_y = rng.uniform(b0, b1)
    current_value = evaluate_function(current_x, current_y)

    best_x = current_x
    best_y = current_y
    best_value = current_value

    temperature = float(initial_temperature)
    if temperature <= 0.0:
        temperature = 1.0

    # Step-size initialization from bounds range.
    step_size = max(1e-12, step_size_factor * span)

    # Adaptive controls.
    no_improvement_count = 0
    stagnation_events = 0

    # Acceptance-rate adaptation window.
    window = 50
    accepted_in_window = 0
    tried_in_window = 0

    # Small constants to avoid repeated global lookups.
    cool = float(cooling_rate)
    min_temp = float(min_temperature)

    for i in range(int(iterations)):
        # Temperature schedule (clamped).
        temperature *= cool
        if temperature < min_temp:
            temperature = min_temp

        # Tie step size to temperature to encourage convergence late,
        # while not collapsing it too quickly.
        # Range: ~[0.25, 1.0] of base depending on T.
        t_scale = 0.25 + 0.75 * (temperature / (temperature + 1.0))
        local_step = step_size * t_scale

        # Propose a bounded neighbor (uniform perturbation).
        dx = rng.uniform(-local_step, local_step)
        dy = rng.uniform(-local_step, local_step)
        new_x = clamp(current_x + dx)
        new_y = clamp(current_y + dy)
        new_value = evaluate_function(new_x, new_y)

        # Metropolis acceptance for minimization.
        delta = new_value - current_value
        accept = False
        if delta <= 0.0:
            accept = True
        else:
            # Accept worse moves with probability exp(-(delta)/T)
            # (equivalent to exp((current-new)/T)).
            # For stability when T is tiny, this will underflow to 0, which is fine.
            if rng.random() < np.exp(-delta / temperature):
                accept = True

        tried_in_window += 1
        if accept:
            current_x, current_y, current_value = new_x, new_y, new_value
            accepted_in_window += 1

        # Track global best (stagnation based on best improvement).
        if current_value < best_value:
            best_value = current_value
            best_x, best_y = current_x, current_y
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # --- adaptive step size (acceptance-rate control) ---
        # Adjust every `window` iterations to keep acceptance in a useful band.
        if tried_in_window >= window:
            acc_rate = accepted_in_window / tried_in_window
            # Target acceptance roughly 0.25–0.45 for 2D SA.
            if acc_rate > 0.55:
                step_size *= 1.08
            elif acc_rate < 0.20:
                step_size *= 0.92
            # Keep step size reasonable within bounds.
            if step_size < 1e-12:
                step_size = 1e-12
            elif step_size > span:
                step_size = span
            accepted_in_window = 0
            tried_in_window = 0

        # --- stagnation handling / exploration boosts ---
        if no_improvement_count >= step_size_increase_threshold:
            no_improvement_count = 0
            stagnation_events += 1

            # Briefly increase exploration.
            step_size *= 1.35
            if step_size > span:
                step_size = span

            # Optionally random-restart current state sometimes; keep best.
            if restart_on_stagnation and (stagnation_events % int(stagnation_restarts_every) == 0):
                current_x = rng.uniform(b0, b1)
                current_y = rng.uniform(b0, b1)
                current_value = evaluate_function(current_x, current_y)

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
