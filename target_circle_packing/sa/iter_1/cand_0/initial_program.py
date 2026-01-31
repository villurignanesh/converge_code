# EVOLVE-BLOCK-START
"""Simple circle packing for n=26 circles in a unit square.

The initial program uses a simple constructive approach with a central 
circle and two concentric rings.

Goal: maximize sum(radii) subject to:
  - circles inside [0,1]^2
  - no overlaps between circles
"""

import numpy as np


def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    centers = np.zeros((n, 2))
    radii = np.zeros(n)
    
    # Initial attempt
    # Place a large circle in the center
    centers[0] = [0.5, 0.5]
    
    # Place 8 circles around it in a ring
    for i in range(8):
        angle = 2 * np.pi * i / 8
        centers[i + 1] = [0.5 + 0.3 * np.cos(angle), 0.5 + 0.3 * np.sin(angle)]
    
    # Place 17 more circles in an outer ring
    for i in range(17):
        angle = 2 * np.pi * i / 17
        centers[i + 9] = [0.5 + 0.7 * np.cos(angle), 0.5 + 0.7 * np.sin(angle)]
    
    # Assign fixed radii based on ring
    # Center circle
    radii[0] = 0.08
    
    # Inner ring (8 circles)
    for i in range(1, 9):
        radii[i] = 0.075
    
    # Outer ring (17 circles) - small since they're at the boundary
    for i in range(9, 26):
        radii[i] = 0.01646
    
    # Clip centers to stay inside [r, 1-r]
    for i in range(n):
        r = radii[i]
        centers[i, 0] = np.clip(centers[i, 0], r, 1 - r)
        centers[i, 1] = np.clip(centers[i, 1], r, 1 - r)
    
    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii


# EVOLVE-BLOCK-END


def run_packing():
    """Run the circle packing constructor for n=26"""
    centers, radii, sum_radii = construct_packing()
    return centers, radii, sum_radii


def visualize(centers, radii):
    """Visualize the circle packing"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    for i, (center, radius) in enumerate(zip(centers, radii)):
        circle = Circle(center, radius, alpha=0.5)
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center", fontsize=6)

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.savefig("circle_packing.png")
    plt.close()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii}")
    visualize(centers, radii)
