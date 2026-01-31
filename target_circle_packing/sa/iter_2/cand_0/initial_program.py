# EVOLVE-BLOCK-START
"""Deterministic circle packing for n=26 circles in a unit square.

Goal: maximize sum(radii) subject to:
  - circles inside [0,1]^2
  - no overlaps between circles

This module implements a deterministic, modular pipeline:
  (1) generate radii (decision variables) with bounds
  (2) greedy largest-first placement using candidate positions
  (3) local improvement via iterative relaxation with smooth penalties
  (4) multi-start with fixed seeds; keep best

Only numpy is used; the constructor is pure (no side effects).
"""

import numpy as np


# ----------------------------
# Geometry / constraint utils
# ----------------------------

def _clip_centers_to_square(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Project centers to satisfy in-square constraints for current radii."""
    c = centers.copy()
    lo = radii
    hi = 1.0 - radii
    c[:, 0] = np.clip(c[:, 0], lo, hi)
    c[:, 1] = np.clip(c[:, 1], lo, hi)
    return c


def _pairwise_deltas(centers: np.ndarray):
    dx = centers[:, 0][:, None] - centers[:, 0][None, :]
    dy = centers[:, 1][:, None] - centers[:, 1][None, :]
    return dx, dy


def _overlap_matrix(centers: np.ndarray, radii: np.ndarray, eps: float = 1e-12):
    """Return pairwise overlap amount (positive means overlap)."""
    dx, dy = _pairwise_deltas(centers)
    d2 = dx * dx + dy * dy
    d = np.sqrt(d2 + eps)
    rr = radii[:, None] + radii[None, :]
    ov = rr - d
    np.fill_diagonal(ov, 0.0)
    return ov, d, dx, dy


def _total_violation(centers: np.ndarray, radii: np.ndarray) -> float:
    """Scalar constraint violation: boundary + pair overlaps."""
    # boundary
    bx = np.maximum(0.0, radii - centers[:, 0]) + np.maximum(0.0, centers[:, 0] - (1.0 - radii))
    by = np.maximum(0.0, radii - centers[:, 1]) + np.maximum(0.0, centers[:, 1] - (1.0 - radii))
    b = float(np.sum(bx + by))

    ov, _, _, _ = _overlap_matrix(centers, radii)
    # count each pair once
    pair = float(np.sum(np.maximum(0.0, np.triu(ov, 1))))
    return b + pair


def _sanity_check(centers: np.ndarray, radii: np.ndarray):
    if centers.shape != (26, 2) or radii.shape != (26,):
        raise ValueError("Invalid shapes")
    if not (np.isfinite(centers).all() and np.isfinite(radii).all()):
        raise ValueError("Non-finite values")
    if (radii < 0).any():
        raise ValueError("Negative radii")


# ----------------------------
# Radii generation
# ----------------------------

def _generate_radii(n: int, tier: str = "two_tier") -> np.ndarray:
    """Deterministic radii initialization with reasonable baseline."""
    if tier == "equal":
        r = np.full(n, 0.050, dtype=float)
        return r

    # Two-tier: a few larger circles + many medium circles
    # (Chosen for constructive placement feasibility and good sum.)
    r = np.empty(n, dtype=float)
    # 6 larger, 20 smaller
    r[:6] = 0.065
    r[6:] = 0.050
    return r


# ----------------------------
# Candidate generation / greedy placement
# ----------------------------

def _candidate_positions(existing_c: np.ndarray, existing_r: np.ndarray, r_new: float):
    """Generate candidate centers for a new circle of radius r_new.

    Candidates include:
      - corners and edge-touching positions
      - tangencies to existing circles combined with boundary tangency
      - tangencies to pairs of existing circles (two solutions)
    """
    cand = []

    # Boundary-touching primitives
    xs = [r_new, 1.0 - r_new]
    ys = [r_new, 1.0 - r_new]
    # corners
    for x in xs:
        for y in ys:
            cand.append((x, y))
    # edge mid-ish anchors
    for x in np.linspace(r_new, 1.0 - r_new, 5):
        cand.append((x, r_new))
        cand.append((x, 1.0 - r_new))
    for y in np.linspace(r_new, 1.0 - r_new, 5):
        cand.append((r_new, y))
        cand.append((1.0 - r_new, y))

    m = len(existing_r)
    if m == 0:
        # center
        cand.append((0.5, 0.5))
        return np.array(cand, dtype=float)

    # Tangent to one circle + one wall
    for i in range(m):
        xi, yi = existing_c[i]
        Ri = existing_r[i] + r_new
        # x = r_new
        x = r_new
        dx = x - xi
        disc = Ri * Ri - dx * dx
        if disc >= 0:
            t = np.sqrt(disc)
            cand.append((x, yi + t))
            cand.append((x, yi - t))
        # x = 1-r_new
        x = 1.0 - r_new
        dx = x - xi
        disc = Ri * Ri - dx * dx
        if disc >= 0:
            t = np.sqrt(disc)
            cand.append((x, yi + t))
            cand.append((x, yi - t))
        # y = r_new
        y = r_new
        dy = y - yi
        disc = Ri * Ri - dy * dy
        if disc >= 0:
            t = np.sqrt(disc)
            cand.append((xi + t, y))
            cand.append((xi - t, y))
        # y = 1-r_new
        y = 1.0 - r_new
        dy = y - yi
        disc = Ri * Ri - dy * dy
        if disc >= 0:
            t = np.sqrt(disc)
            cand.append((xi + t, y))
            cand.append((xi - t, y))

    # Tangent to two circles (standard circle-circle intersection)
    for i in range(m):
        x1, y1 = existing_c[i]
        R1 = existing_r[i] + r_new
        for j in range(i + 1, m):
            x2, y2 = existing_c[j]
            R2 = existing_r[j] + r_new
            dx = x2 - x1
            dy = y2 - y1
            d2 = dx * dx + dy * dy
            if d2 <= 1e-14:
                continue
            d = np.sqrt(d2)
            # check intersection
            if d > R1 + R2 or d < abs(R1 - R2):
                continue
            a = (R1 * R1 - R2 * R2 + d2) / (2.0 * d)
            h2 = R1 * R1 - a * a
            if h2 < -1e-12:
                continue
            h = np.sqrt(max(0.0, h2))
            xm = x1 + a * dx / d
            ym = y1 + a * dy / d
            rx = -dy * (h / d)
            ry = dx * (h / d)
            cand.append((xm + rx, ym + ry))
            cand.append((xm - rx, ym - ry))

    return np.array(cand, dtype=float)


def _feasible_at(c: np.ndarray, r: float, centers: np.ndarray, radii: np.ndarray, tol: float = 1e-9) -> bool:
    x, y = float(c[0]), float(c[1])
    if not (r <= x <= 1.0 - r and r <= y <= 1.0 - r):
        return False
    if centers.shape[0] == 0:
        return True
    dx = centers[:, 0] - x
    dy = centers[:, 1] - y
    d2 = dx * dx + dy * dy
    rr = radii + r
    return bool(np.all(d2 >= (rr - tol) * (rr - tol)))


def _greedy_place(radii: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Largest-first greedy placement using candidate positions.

    Deterministic tie-breaking via lexicographic candidate order.
    Uses a small jittered fallback scan (seeded) if no candidate feasible.
    """
    n = radii.shape[0]
    order = np.argsort(-radii)  # largest first
    centers = np.zeros((n, 2), dtype=float)
    placed = []

    for k, idx in enumerate(order):
        r = float(radii[idx])
        if k == 0:
            centers[idx] = np.array([0.5, 0.5], dtype=float)
            placed.append(idx)
            continue

        ex_idx = np.array(placed, dtype=int)
        ex_c = centers[ex_idx]
        ex_r = radii[ex_idx]

        cand = _candidate_positions(ex_c, ex_r, r)
        # clip candidates to square bounds for this r
        cand[:, 0] = np.clip(cand[:, 0], r, 1.0 - r)
        cand[:, 1] = np.clip(cand[:, 1], r, 1.0 - r)

        # Evaluate candidates by maximizing clearance (min gap)
        best = None
        best_key = None
        for p in cand:
            if not _feasible_at(p, r, ex_c, ex_r):
                continue
            dx = ex_c[:, 0] - p[0]
            dy = ex_c[:, 1] - p[1]
            d = np.sqrt(dx * dx + dy * dy)
            gap = d - (ex_r + r)
            clearance = float(np.min(gap)) if gap.size else 0.0
            # deterministic tiebreak: larger clearance, then smaller x,y
            key = (-clearance, float(p[0]), float(p[1]))
            if best_key is None or key < best_key:
                best_key = key
                best = p.copy()

        if best is None:
            # Fallback: deterministic jittered random scan (seeded)
            # Try points on a coarse grid plus jitter.
            grid = 9
            xs = np.linspace(r, 1.0 - r, grid)
            ys = np.linspace(r, 1.0 - r, grid)
            pts = np.array([(x, y) for x in xs for y in ys], dtype=float)
            jitter = (rng.normal(scale=0.01, size=pts.shape)).astype(float)
            pts = np.clip(pts + jitter, r, 1.0 - r)
            found = None
            best_clear = -1e9
            for p in pts:
                if not _feasible_at(p, r, ex_c, ex_r):
                    continue
                dx = ex_c[:, 0] - p[0]
                dy = ex_c[:, 1] - p[1]
                d = np.sqrt(dx * dx + dy * dy)
                gap = d - (ex_r + r)
                clearance = float(np.min(gap))
                if clearance > best_clear:
                    best_clear = clearance
                    found = p.copy()
            best = found if found is not None else np.array([0.5, 0.5], dtype=float)
            best[0] = float(np.clip(best[0], r, 1.0 - r))
            best[1] = float(np.clip(best[1], r, 1.0 - r))

        centers[idx] = best
        placed.append(idx)

    return centers


# ----------------------------
# Local relaxation optimizer
# ----------------------------

def _relax_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    iters: int = 450,
    step_c: float = 0.020,
    step_r: float = 0.0025,
    penalty_ov: float = 4.0,
    penalty_b: float = 2.5,
    r_bounds=(0.0, 0.12),
    plateau_window: int = 40,
    tol_plateau: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Increase radii while resolving overlaps via soft-penalty gradient steps."""
    n = radii.shape[0]
    c = centers.copy().astype(float)
    r = radii.copy().astype(float)

    best = (c.copy(), r.copy(), float(np.sum(r)))
    hist = []

    eps = 1e-12
    for t in range(iters):
        # Project centers to bounds for current radii
        c = _clip_centers_to_square(c, r)

        ov, d, dx, dy = _overlap_matrix(c, r, eps=eps)
        mask = ov > 0.0

        # Forces to resolve overlaps
        # For each pair i,j with overlap, apply repulsion along the line
        inv_d = 1.0 / (d + 1e-9)
        # components of unit vectors
        ux = dx * inv_d
        uy = dy * inv_d
        # pairwise push magnitude
        push = penalty_ov * ov * mask
        np.fill_diagonal(push, 0.0)

        # net force on i: sum_j push_ij * u_ij
        fx = np.sum(push * ux, axis=1)
        fy = np.sum(push * uy, axis=1)

        # Boundary penalty pushes centers inside
        # Left: x < r => push right; Right: x > 1-r => push left
        bx_left = np.maximum(0.0, r - c[:, 0])
        bx_right = np.maximum(0.0, c[:, 0] - (1.0 - r))
        by_bot = np.maximum(0.0, r - c[:, 1])
        by_top = np.maximum(0.0, c[:, 1] - (1.0 - r))

        fx += penalty_b * (bx_left - bx_right)
        fy += penalty_b * (by_bot - by_top)

        # Update centers
        c[:, 0] += step_c * fx
        c[:, 1] += step_c * fy
        c = _clip_centers_to_square(c, r)

        # Update radii: try to increase where safe; decrease where violating
        # Overlap-based radius gradient: for i, sum overlaps with neighbors
        ov_pos = np.maximum(0.0, ov)
        g_ov_r = np.sum(ov_pos, axis=1)
        # Boundary-based radius gradient: if near/over boundary, reduce radius
        g_b_r = (
            np.maximum(0.0, r - c[:, 0])
            + np.maximum(0.0, c[:, 0] - (1.0 - r))
            + np.maximum(0.0, r - c[:, 1])
            + np.maximum(0.0, c[:, 1] - (1.0 - r))
        )

        # Want to maximize sum(r): baseline +1, counteracted by penalties
        dr = step_r * (1.0 - 2.2 * penalty_ov * g_ov_r - 2.0 * penalty_b * g_b_r)
        r = np.clip(r + dr, r_bounds[0], r_bounds[1])

        # Re-project centers again after radius change
        c = _clip_centers_to_square(c, r)

        score = float(np.sum(r))
        viol = _total_violation(c, r)
        # Keep best feasible-ish state; prefer lower violation, then higher score
        best_c, best_r, best_s = best
        best_v = _total_violation(best_c, best_r)
        if (viol < best_v - 1e-12) or (abs(viol - best_v) < 1e-12 and score > best_s):
            best = (c.copy(), r.copy(), score)

        # plateau detection on augmented objective
        aug = score - 10.0 * viol
        hist.append(aug)
        if len(hist) >= plateau_window:
            w = hist[-plateau_window:]
            if max(w) - min(w) < tol_plateau:
                break

        # mild step decay
        if (t + 1) % 120 == 0:
            step_c *= 0.85
            step_r *= 0.90

    return best[0], best[1]


# ----------------------------
# Orchestration (multi-start)
# ----------------------------

def _solve_one(seed: int, radii_mode: str) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n = 26

    radii = _generate_radii(n, tier=radii_mode)
    # small deterministic seed-dependent shuffle of radii to vary assignments
    perm = np.arange(n)
    rng.shuffle(perm)
    radii = radii[perm]

    centers = _greedy_place(radii, rng)
    centers = _clip_centers_to_square(centers, radii)

    centers2, radii2 = _relax_optimize(
        centers,
        radii,
        iters=520,
        step_c=0.020,
        step_r=0.0028,
        penalty_ov=4.2,
        penalty_b=2.8,
        r_bounds=(0.0, 0.13),
        plateau_window=45,
        tol_plateau=5e-8,
    )

    # Final cleanup: if tiny residual overlaps, shrink radii slightly
    # (keeps deterministic and fast)
    for _ in range(6):
        ov, _, _, _ = _overlap_matrix(centers2, radii2)
        max_ov = float(np.max(ov))
        if max_ov <= 1e-9:
            break
        # shrink proportional to overlap accumulation
        radii2 = np.clip(radii2 - 0.55 * np.sum(np.maximum(0.0, ov), axis=1) / max(1.0, n - 1), 0.0, 0.13)
        centers2 = _clip_centers_to_square(centers2, radii2)

    sum_r = float(np.sum(radii2))

    # unpermute to stable index order (perm was applied to radii only)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(n)
    centers2 = centers2[inv]
    radii2 = radii2[inv]

    return centers2, radii2, sum_r


def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    # Deterministic multi-start
    candidates = []
    for seed, mode in [
        (0, "two_tier"),
        (1, "two_tier"),
        (2, "equal"),
        (3, "two_tier"),
    ]:
        c, r, s = _solve_one(seed=seed, radii_mode=mode)
        # Prefer feasibility first, then score
        viol = _total_violation(c, r)
        candidates.append((viol, -s, c, r))

    candidates.sort(key=lambda x: (x[0], x[1]))
    viol, negs, centers, radii = candidates[0]

    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    centers = _clip_centers_to_square(centers, radii)

    # If still infeasible, do a final conservative shrink to guarantee validity
    # (Typically small/no effect when already feasible)
    for _ in range(10):
        ov, _, _, _ = _overlap_matrix(centers, radii)
        max_ov = float(np.max(ov))
        if max_ov <= 1e-10:
            break
        radii = np.maximum(0.0, radii - 0.6 * np.sum(np.maximum(0.0, ov), axis=1) / 25.0)
        centers = _clip_centers_to_square(centers, radii)

    _sanity_check(centers, radii)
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
