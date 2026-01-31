# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This file exposes a single entry-point `search_algorithm(...)` that performs
continuous optimization over (x, y) within provided bounds.

The implementation uses Simulated Annealing (SA):
- Maintain current and best states
- Propose bounded neighbor moves
- Accept worse moves with a Metropolis criterion to escape local minima
- Cool temperature gradually
- Adapt step size using both stagnation and acceptance-rate feedback
- Optional light random restarts when stuck
"""

import numpy as np


def evaluate_function(x, y):
    """The complex function we're trying to minimize."""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def search_algorithm(
    iterations=4000,
    bounds=(-5.0, 5.0),
    initial_temperature=6.0,
    cooling_rate=0.9985,
    step_size_factor=0.12,
    step_size_increase_threshold=220,
):
    """Simulated annealing search for the minimum of `evaluate_function`.

    Args:
        iterations: Number of SA iterations.
        bounds: Tuple (min, max) shared for both x and y.
        initial_temperature: Starting temperature for SA.
        cooling_rate: Temperature multiplier per iteration.
        step_size_factor: Initial step size as a fraction of (bounds range).
        step_size_increase_threshold: Iterations without best improvement before
            briefly increasing exploration.

    Returns:
        (best_x, best_y, best_value)
    """
    low, high = float(bounds[0]), float(bounds[1])
    span = high - low

    # Clamp helper (faster than np.clip for scalars in tight loops)
    def _clamp(v):
        if v < low:
            return low
        if v > high:
            return high
        return v

    # Initialize state
    current_x = np.random.uniform(low, high)
    current_y = np.random.uniform(low, high)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    # SA hyperparameters
    temperature = float(initial_temperature)
    min_temperature = 1e-6

    # Step size and adaptation
    step_size = max(1e-12, float(step_size_factor) * span)
    min_step = 1e-9 * span
    max_step = 0.75 * span

    no_improvement_count = 0
    accepted_window = 0
    proposed_window = 0
    window = 50  # acceptance-rate adjustment window

    stagnation_events = 0

    for it in range(int(iterations)):
        # Propose a neighbor (normal perturbation)
        # Slightly shrink proposals with temperature for convergence,
        # but keep a floor so we can still move at low T.
        temp_scale = temperature / (temperature + 1.0)
        proposal_scale = step_size * (0.35 + 0.65 * temp_scale)

        new_x = _clamp(current_x + np.random.normal(0.0, proposal_scale))
        new_y = _clamp(current_y + np.random.normal(0.0, proposal_scale))

        new_value = evaluate_function(new_x, new_y)

        # Accept rule (minimization)
        delta = new_value - current_value
        accept = False
        if delta <= 0.0:
            accept = True
        else:
            # exp(-(delta)/T) == exp((current - new)/T)
            t = temperature
            if t > min_temperature:
                if np.random.random() < np.exp(-delta / t):
                    accept = True

        proposed_window += 1
        if accept:
            current_x, current_y, current_value = new_x, new_y, new_value
            accepted_window += 1

        # Track best
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Cooling
        temperature *= cooling_rate
        if temperature < min_temperature:
            temperature = min_temperature

        # Acceptance-rate based step size control (keeps exploration balanced)
        if proposed_window >= window:
            acc_rate = accepted_window / proposed_window
            # Target a moderate acceptance rate; adjust gently
            if acc_rate > 0.55:
                step_size *= 1.08
            elif acc_rate < 0.20:
                step_size *= 0.92
            # Clamp
            if step_size < min_step:
                step_size = min_step
            elif step_size > max_step:
                step_size = max_step
            accepted_window = 0
            proposed_window = 0

        # Stagnation handling: boost exploration briefly; occasional restart
        if no_improvement_count >= step_size_increase_threshold:
            step_size *= 1.25
            if step_size > max_step:
                step_size = max_step
            no_improvement_count = 0
            stagnation_events += 1

            # Light random restart every few stagnations (keep best)
            if (stagnation_events % 3) == 0:
                current_x = np.random.uniform(low, high)
                current_y = np.random.uniform(low, high)
                current_value = evaluate_function(current_x, current_y)

        # Late-run convergence: as temperature becomes tiny, reduce step size
        # slowly to refine the minimum.
        if it > (iterations * 0.75) and temperature <= (initial_temperature * 0.05):
            step_size *= 0.999
            if step_size < min_step:
                step_size = min_step

    return best_x, best_y, best_value


# EVOLVE-BLOCK-END


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
