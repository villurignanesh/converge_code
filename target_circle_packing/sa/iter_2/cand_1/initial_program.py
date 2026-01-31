# EVOLVE-BLOCK-START
"""Deterministic circle packing for n=26 circles in a unit square.

Refactored into a modular, testable pipeline:
  1) Radii decision variables with bounds; objective=maximize sum(r).
  2) Fast greedy initializer (largest-first) using candidate positions from
     corners, edges, and tangencies to already placed circles.
  3) Local optimization (iterative relaxation) with smooth penalties for
     overlaps and boundary violations; projected updates; deterministic.
  4) Multi-start with fixed seeds; keep best.

Returns (centers, radii, sum_radii).

No visualization side effects inside construct_packing.
"""

import numpy as np


# ----------------------------- Geometry utilities -----------------------------

def _clip_centers_to_square(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Project centers to satisfy in-square constraints (hard projection)."""
    c = np.array(centers, dtype=float, copy=True)
    r = radii.reshape(-1, 1)
    c = np.clip(c, r, 1.0 - r)
    return c


def _pairwise_deltas(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dx, dy, dist) pairwise for centers with safe diagonal."""
    d = centers[:, None, :] - centers[None, :, :]
    dx = d[:, :, 0]
    dy = d[:, :, 1]
    dist = np.sqrt(dx * dx + dy * dy) + 1e-12
    np.fill_diagonal(dist, 1.0)  # avoid self issues
    return dx, dy, dist


def _constraint_violations(centers: np.ndarray, radii: np.ndarray) -> tuple[float, float]:
    """Return (overlap_violation, boundary_violation) as L1 magnitudes."""
    n = len(radii)
    _, _, dist = _pairwise_deltas(centers)
    rr = radii[:, None] + radii[None, :]
    ov = np.maximum(0.0, rr - dist)
    # count only i<j
    overlap_v = float(np.sum(np.triu(ov, 1)))

    # boundary: center must be in [r, 1-r]
    left = np.maximum(0.0, radii - centers[:, 0])
    right = np.maximum(0.0, centers[:, 0] + radii - 1.0)
    bottom = np.maximum(0.0, radii - centers[:, 1])
    top = np.maximum(0.0, centers[:, 1] + radii - 1.0)
    bound_v = float(np.sum(left + right + bottom + top))

    # sanity for n=26
    _ = n
    return overlap_v, bound_v


# -------------------------- Candidate position generation ----------------------

def _candidate_positions(existing_centers: np.ndarray, existing_radii: np.ndarray, r_new: float) -> np.ndarray:
    """Generate candidate positions for a circle of radius r_new.

    Deterministic set:
      - corners and edge midpoints (inset by r_new)
      - tangency positions to each existing circle: (x±(r_i+r_new), y) and (x, y±(...))
      - tangency positions to pairs of existing circles (circle-circle intersections)

    Returned candidates are clipped to [r_new,1-r_new]^2.
    """
    r = float(r_new)
    if existing_centers.size == 0:
        base = np.array(
            [
                [0.5, 0.5],
                [r, r],
                [1 - r, r],
                [r, 1 - r],
                [1 - r, 1 - r],
            ],
            dtype=float,
        )
        return _clip_centers_to_square(base, np.full((len(base),), r))

    C = existing_centers
    R = existing_radii

    candidates = []
    # corners + edge midpoints
    candidates.extend(
        [
            (r, r),
            (1 - r, r),
            (r, 1 - r),
            (1 - r, 1 - r),
            (0.5, r),
            (0.5, 1 - r),
            (r, 0.5),
            (1 - r, 0.5),
            (0.5, 0.5),
        ]
    )

    # tangency to single circles along axes
    for (x, y), ri in zip(C, R):
        d = float(ri + r)
        candidates.extend([(x + d, y), (x - d, y), (x, y + d), (x, y - d)])

    # tangency to pairs: intersection points of circles centered at ci,cj with radii (ri+r), (rj+r)
    m = len(R)
    for i in range(m):
        ci = C[i]
        rai = float(R[i] + r)
        for j in range(i + 1, m):
            cj = C[j]
            raj = float(R[j] + r)
            v = cj - ci
            d = float(np.hypot(v[0], v[1]))
            if d < 1e-10:
                continue
            # intersection existence
            if d > rai + raj or d < abs(rai - raj):
                continue
            # compute intersection points
            a = (rai * rai - raj * raj + d * d) / (2.0 * d)
            h2 = max(0.0, rai * rai - a * a)
            h = float(np.sqrt(h2))
            p = ci + (a / d) * v
            perp = np.array([-v[1], v[0]]) / d
            p1 = p + h * perp
            p2 = p - h * perp
            candidates.append((float(p1[0]), float(p1[1])))
            candidates.append((float(p2[0]), float(p2[1])))

    cand = np.array(candidates, dtype=float)
    cand = _clip_centers_to_square(cand, np.full((len(cand),), r))

    # deterministic dedup (grid rounding)
    key = np.round(cand * 10000.0).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    cand = cand[np.sort(idx)]
    return cand


def _min_clearance_to_existing(pos: np.ndarray, centers: np.ndarray, radii: np.ndarray, r_new: float) -> float:
    """Return minimal signed clearance (>=0 feasible) of pos with radius r_new.

    clearance = min(
      distance to square boundary minus r_new,
      min_j distance(pos, cj) - (r_new + rj)
    )
    """
    x, y = float(pos[0]), float(pos[1])
    r = float(r_new)
    boundary = min(x - r, 1.0 - r - x, y - r, 1.0 - r - y)
    if centers.size == 0:
        return float(boundary)
    d = np.sqrt(np.sum((centers - pos[None, :]) ** 2, axis=1))
    clearance = float(np.min(d - (radii + r)))
    return float(min(boundary, clearance))


# ------------------------------- Initializer ----------------------------------

def _greedy_place_largest_first(radii: np.ndarray) -> np.ndarray:
    """Greedy placement in descending radii order.

    Places each circle at candidate with maximal clearance; if still infeasible,
    accepts best (repairable) candidate.

    Returns centers in original index order.
    """
    n = len(radii)
    order = np.argsort(-radii)  # largest first
    centers = np.zeros((n, 2), dtype=float)
    placed = 0

    for k, idx in enumerate(order):
        r = float(radii[idx])
        existing_idx = order[:k]
        existing_centers = centers[existing_idx] if placed > 0 else np.zeros((0, 2), dtype=float)
        existing_radii = radii[existing_idx] if placed > 0 else np.zeros((0,), dtype=float)

        cand = _candidate_positions(existing_centers, existing_radii, r)
        # score candidates by clearance then by lexicographic tie-breaker
        best_pos = None
        best_cl = -1e9
        for p in cand:
            cl = _min_clearance_to_existing(p, existing_centers, existing_radii, r)
            if (cl > best_cl + 1e-15) or (abs(cl - best_cl) <= 1e-15 and best_pos is not None and (p[0] < best_pos[0] - 1e-15 or (abs(p[0] - best_pos[0]) <= 1e-15 and p[1] < best_pos[1] - 1e-15))):
                best_cl = cl
                best_pos = p
        if best_pos is None:
            best_pos = np.array([0.5, 0.5], dtype=float)

        centers[idx] = best_pos
        placed += 1

    return centers


# ------------------------------ Local optimizer --------------------------------

def _penalty_objective(centers: np.ndarray, radii: np.ndarray, w_overlap: float, w_bound: float) -> float:
    """Minimize: penalty - sum(radii) (i.e., maximize sum with penalties)."""
    dx, dy, dist = _pairwise_deltas(centers)
    rr = radii[:, None] + radii[None, :]
    ov = np.maximum(0.0, rr - dist)
    overlap_pen = np.sum(np.triu(ov * ov, 1))

    # boundary violations
    left = np.maximum(0.0, radii - centers[:, 0])
    right = np.maximum(0.0, centers[:, 0] + radii - 1.0)
    bottom = np.maximum(0.0, radii - centers[:, 1])
    top = np.maximum(0.0, centers[:, 1] + radii - 1.0)
    bound_pen = np.sum(left * left + right * right + bottom * bottom + top * top)

    return float(w_overlap * overlap_pen + w_bound * bound_pen - np.sum(radii))


def _relax_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int,
    step_c: float,
    step_r: float,
    w_overlap: float,
    w_bound: float,
    plateau_patience: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative relaxation with projected steps.

    - Repel overlapping circles.
    - Push circles away from walls if violating.
    - Increase radii when feasible; decrease slightly if needed.

    Deterministic, uses vectorized pairwise computations.
    """
    n = len(radii)
    c = np.array(centers, dtype=float, copy=True)
    r = np.array(radii, dtype=float, copy=True)

    best_val = _penalty_objective(c, r, w_overlap=w_overlap, w_bound=w_bound)
    best_c = c.copy()
    best_r = r.copy()
    no_improve = 0

    for t in range(iters):
        dx, dy, dist = _pairwise_deltas(c)
        rr = r[:, None] + r[None, :]
        ov = rr - dist
        mask = ov > 0.0
        np.fill_diagonal(mask, False)

        # Forces on centers from overlaps: move apart along direction
        # f_ij on i is proportional to ov_ij * (ci - cj)/dist
        invd = 1.0 / dist
        fx = (ov * mask) * dx * invd
        fy = (ov * mask) * dy * invd
        # Sum forces; subtract because dx=ci-cj already gives repulsion direction
        grad_c = np.stack([np.sum(fx, axis=1), np.sum(fy, axis=1)], axis=1)

        # Wall violation gradients: push inward
        gx = np.zeros(n, dtype=float)
        gy = np.zeros(n, dtype=float)
        left = r - c[:, 0]
        right = c[:, 0] + r - 1.0
        bottom = r - c[:, 1]
        top = c[:, 1] + r - 1.0
        gx += np.where(left > 0.0, -left, 0.0)
        gx += np.where(right > 0.0, right, 0.0)
        gy += np.where(bottom > 0.0, -bottom, 0.0)
        gy += np.where(top > 0.0, top, 0.0)
        grad_c += (w_bound / max(w_overlap, 1e-12)) * np.stack([gx, gy], axis=1)

        # Update centers
        c = c - step_c * grad_c
        c = _clip_centers_to_square(c, r)

        # Update radii:
        # Encourage growth by step_r, but also reduce based on overlap amount and wall violation.
        # Compute per-circle overlap pressure and wall pressure.
        ov_pos = np.maximum(0.0, ov)
        np.fill_diagonal(ov_pos, 0.0)
        overlap_pressure = np.sum(ov_pos, axis=1)
        wall_pressure = np.maximum(0.0, left) + np.maximum(0.0, right) + np.maximum(0.0, bottom) + np.maximum(0.0, top)

        # grow, but shrink where pressured
        r = r + step_r - 0.35 * step_r * overlap_pressure - 0.25 * step_r * wall_pressure
        r = np.clip(r, r_min, r_max)
        c = _clip_centers_to_square(c, r)

        # Occasionally do a stronger overlap repair pass by shrinking slightly if needed
        if (t + 1) % 25 == 0:
            _, _, dist2 = _pairwise_deltas(c)
            rr2 = r[:, None] + r[None, :]
            ov2 = np.maximum(0.0, rr2 - dist2)
            np.fill_diagonal(ov2, 0.0)
            press = np.sum(ov2, axis=1)
            r = np.clip(r - 0.15 * press, r_min, r_max)
            c = _clip_centers_to_square(c, r)

        # Sanity
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
            break

        val = _penalty_objective(c, r, w_overlap=w_overlap, w_bound=w_bound)
        if val < best_val - 1e-10:
            best_val = val
            best_c = c.copy()
            best_r = r.copy()
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= plateau_patience:
            break

    return best_c, best_r


# ------------------------------- Radii generation ------------------------------

def _initial_radii(n: int, scheme: str, r_min: float, r_max: float, rng: np.random.Generator) -> np.ndarray:
    """Deterministic radii initialization within bounds.

    scheme:
      - "equal": all equal
      - "two_tier": a few larger, rest smaller
      - "jitter": equal with small deterministic jitter
    """
    if scheme == "equal":
        r0 = 0.05
        r = np.full(n, r0, dtype=float)
    elif scheme == "two_tier":
        # 6 larger, 20 smaller
        r = np.full(n, 0.042, dtype=float)
        r[:6] = 0.062
    elif scheme == "jitter":
        r0 = 0.048
        r = np.full(n, r0, dtype=float)
        jitter = (rng.random(n) - 0.5) * 0.006
        r = r + jitter
    else:
        raise ValueError("unknown scheme")

    return np.clip(r, r_min, r_max)


# -------------------------------- Main constructor -----------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26

    # Explicit parameters
    r_min = 0.002
    r_max = 0.20

    restarts = 6
    schemes = ["two_tier", "equal", "jitter"]

    # Optimizer parameters
    iters = 450
    step_c = 0.12
    step_r = 0.0032
    w_overlap = 220.0
    w_bound = 260.0
    plateau_patience = 90

    best_centers = None
    best_radii = None
    best_score = -1e9

    for s in range(restarts):
        rng = np.random.default_rng(12345 + 97 * s)
        scheme = schemes[s % len(schemes)]
        radii = _initial_radii(n, scheme=scheme, r_min=r_min, r_max=r_max, rng=rng)

        # Permute radii deterministically for variety
        perm = np.arange(n)
        if scheme == "jitter":
            perm = np.argsort(rng.random(n))
            radii = radii[perm]

        centers = _greedy_place_largest_first(radii)

        # Local optimization
        centers2, radii2 = _relax_optimize(
            centers,
            radii,
            r_min=r_min,
            r_max=r_max,
            iters=iters,
            step_c=step_c,
            step_r=step_r,
            w_overlap=w_overlap,
            w_bound=w_bound,
            plateau_patience=plateau_patience,
        )

        # Hard project (safety)
        centers2 = _clip_centers_to_square(centers2, radii2)

        # Feasibility check; if slightly infeasible, shrink uniformly a tiny bit
        ov_v, bd_v = _constraint_violations(centers2, radii2)
        if ov_v > 1e-9 or bd_v > 1e-9:
            shrink = 1.0
            for _ in range(12):
                if ov_v <= 1e-9 and bd_v <= 1e-9:
                    break
                shrink *= 0.985
                radii2 = np.clip(radii2 * shrink, r_min, r_max)
                centers2 = _clip_centers_to_square(centers2, radii2)
                ov_v, bd_v = _constraint_violations(centers2, radii2)

        # Undo permutation if applied
        if scheme == "jitter":
            inv = np.empty(n, dtype=int)
            inv[perm] = np.arange(n)
            centers2 = centers2[inv]
            radii2 = radii2[inv]

        # Sanity checks
        if not (centers2.shape == (n, 2) and radii2.shape == (n,)):
            continue
        if not (np.all(np.isfinite(centers2)) and np.all(np.isfinite(radii2))):
            continue
        if np.any(radii2 < r_min - 1e-12) or np.any(radii2 > r_max + 1e-12):
            continue

        score = float(np.sum(radii2))

        # Prefer feasible solutions; if infeasible, discount score
        ov_v, bd_v = _constraint_violations(centers2, radii2)
        if ov_v > 1e-9 or bd_v > 1e-9:
            score = score - 10.0 * (ov_v + bd_v)

        if score > best_score:
            best_score = score
            best_centers = centers2
            best_radii = radii2

    # Final fallback (should not happen)
    if best_centers is None:
        best_radii = np.full(n, 0.02, dtype=float)
        best_centers = _greedy_place_largest_first(best_radii)
        best_centers = _clip_centers_to_square(best_centers, best_radii)

    # Final gentle feasibility repair: small uniform shrink if needed
    ov_v, bd_v = _constraint_violations(best_centers, best_radii)
    if ov_v > 1e-9 or bd_v > 1e-9:
        shrink = 1.0
        for _ in range(25):
            if ov_v <= 1e-9 and bd_v <= 1e-9:
                break
            shrink *= 0.99
            best_radii = np.clip(best_radii * shrink, r_min, r_max)
            best_centers = _clip_centers_to_square(best_centers, best_radii)
            ov_v, bd_v = _constraint_violations(best_centers, best_radii)

    sum_radii = float(np.sum(best_radii))
    return best_centers, best_radii, sum_radii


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
