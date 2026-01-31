# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve.

This module exposes a single entrypoint `search_algorithm(...)` that performs
2D continuous minimization within provided bounds.

The optimizer uses simulated annealing (SA):
- Maintain a `current` state and a `best` state.
- Propose bounded neighbor moves.
- Accept improvements always; accept worse moves with probability
  exp((current_value - new_value) / temperature).
- Cool temperature each iteration with a multiplicative schedule.
- Adapt step size: increase exploration when stagnating, optionally shrink
  late in the run for convergence.

Implementation notes:
- Avoid NumPy RNG usage inside `search_algorithm` because `np.random` may be
  shadowed in the evaluation environment.
- Use Python's `random.Random` for all randomness and `math.exp` for exponent.
"""

import math
import numpy as np
import random as pyrandom


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def search_algorithm(
    iterations=2000,
    bounds=(-5.0, 5.0),
    initial_temperature=1.0,
    cooling_rate=0.995,
    step_size_factor=0.1,
    step_size_increase_threshold=200,
    min_temperature=1e-8,
    seed=None,
):
    """Simulated annealing search for the minimum of `evaluate_function`.

    Args:
        iterations: Total SA iterations.
        bounds: Tuple (min, max) used for both x and y.
        initial_temperature: Starting temperature for SA.
        cooling_rate: Multiplicative cooling factor per iteration.
        step_size_factor: Initial step size as a fraction of (bounds range).
        step_size_increase_threshold: If no improvement for this many steps,
            slightly increase step size to escape stagnation.
        min_temperature: Lower clamp for temperature to avoid underflow.
        seed: Optional RNG seed for reproducibility.

    Returns:
        (best_x, best_y, best_value)
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    if hi < lo:
        lo, hi = hi, lo
    span = hi - lo
    if span <= 0.0:
        # Degenerate bounds: evaluate once.
        x0 = lo
        y0 = lo
        v0 = evaluate_function(x0, y0)
        return x0, y0, v0

    rng = pyrandom.Random(seed)

    # Initialize at a random point within bounds.
    current_x = rng.uniform(lo, hi)
    current_y = rng.uniform(lo, hi)
    current_value = evaluate_function(current_x, current_y)

    best_x, best_y, best_value = current_x, current_y, current_value

    temperature = float(initial_temperature) if initial_temperature > 0 else 1e-6
    temperature = max(temperature, min_temperature)

    # Step size based on bounds span.
    step_size = max(span * float(step_size_factor), 1e-12)

    no_improvement_count = 0

    # Keep the loop tight: localize frequently used names.
    exp = math.exp
    clamp = _clamp
    eval_fn = evaluate_function

    for i in range(int(iterations)):
        # Optional late-run convergence: shrink step size.
        # Start shrinking after ~70% of iterations.
        if i > (iterations * 0.7):
            step_size *= 0.9995
            if step_size < 1e-12:
                step_size = 1e-12

        # Propose a neighbor using a Gaussian perturbation.
        # Using gauss keeps proposals local but still allows occasional jumps.
        new_x = clamp(current_x + rng.gauss(0.0, step_size), lo, hi)
        new_y = clamp(current_y + rng.gauss(0.0, step_size), lo, hi)

        new_value = eval_fn(new_x, new_y)

        # Minimize: smaller is better.
        delta = new_value - current_value
        if delta <= 0.0:
            # Always accept improvements.
            current_x, current_y, current_value = new_x, new_y, new_value
        else:
            # Accept worse moves with Boltzmann probability.
            # exp(-(delta)/T) == exp((current - new)/T)
            t = temperature
            # Avoid overflow/underflow in extreme cases.
            accept_prob = exp(-delta / t) if t > 0.0 else 0.0
            if rng.random() < accept_prob:
                current_x, current_y, current_value = new_x, new_y, new_value

        # Track best.
        if current_value < best_value:
            best_x, best_y, best_value = current_x, current_y, current_value
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Stagnation handling: increase exploration if stuck.
        if no_improvement_count >= step_size_increase_threshold:
            step_size *= 1.15
            # Don't exceed the search space too aggressively.
            if step_size > span:
                step_size = span
            no_improvement_count = 0

        # Cool temperature.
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
