# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Refactored into a deterministic, modular pipeline:
  (1) Radii are decision variables with bounds; objective is maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges and
      tangencies to already placed circles.
  (3) Local improvement loop that increases radii and relaxes centers while
      enforcing constraints via projection + overlap-repair.
  (4) Multi-start with fixed seeds; keep best.

No side effects; visualization remains outside this block.
"""

import numpy as np


# ------------------------- Geometry / constraint utils -------------------------

def _clip_centers_to_square(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Project centers to stay within [r, 1-r]^2."""
    c = centers.copy()
    c[:, 0] = np.clip(c[:, 0], radii, 1.0 - radii)
    c[:, 1] = np.clip(c[:, 1], radii, 1.0 - radii)
    return c


def _pairwise_deltas(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dx, dy, d2 matrices for centers."""
    dx = centers[:, 0:1] - centers[None, :, 0]
    dy = centers[:, 1:2] - centers[None, :, 1]
    d2 = dx * dx + dy * dy
    return dx, dy, d2


def _overlap_matrix(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Overlap amount matrix (positive means overlapping); diagonal is 0."""
    dx, dy, d2 = _pairwise_deltas(centers)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    req = radii[:, None] + radii[None, :]
    ov = req - dist
    np.fill_diagonal(ov, 0.0)
    return ov


def _total_violation(centers: np.ndarray, radii: np.ndarray) -> float:
    """Scalar constraint violation: overlaps + boundary."""
    ov = _overlap_matrix(centers, radii)
    overlap_v = float(np.sum(np.maximum(ov, 0.0)))
    # Boundary violation (should be 0 if clipped)
    left = np.maximum(radii - centers[:, 0], 0.0)
    right = np.maximum(centers[:, 0] + radii - 1.0, 0.0)
    bot = np.maximum(radii - centers[:, 1], 0.0)
    top = np.maximum(centers[:, 1] + radii - 1.0, 0.0)
    bound_v = float(np.sum(left + right + bot + top))
    return overlap_v + bound_v


def _max_radius_at_point(p: np.ndarray, centers: np.ndarray, radii: np.ndarray, placed: int) -> float:
    """Max feasible radius at point p given already placed circles [0, placed)."""
    x, y = float(p[0]), float(p[1])
    # boundary
    rb = min(x, 1.0 - x, y, 1.0 - y)
    if placed <= 0:
        return rb
    d = np.linalg.norm(centers[:placed] - p[None, :], axis=1)
    ro = float(np.min(d - radii[:placed]))
    return min(rb, ro)


def _per_circle_radius_cap(centers: np.ndarray, radii: np.ndarray, r_max: float) -> np.ndarray:
    """Compute per-circle maximum feasible radius given current centers and other radii.

    cap_i = min(boundary_clearance_i, min_j(d_ij - r_j)).
    """
    c = centers
    r = radii
    rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])

    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    np.fill_diagonal(dist, np.inf)
    cap_nb = np.min(dist - r[None, :], axis=1)
    cap = np.minimum(rb, cap_nb)
    cap = np.clip(cap, 0.0, r_max)
    return cap


# ------------------------- Candidate generation -------------------------

def _circle_line_candidates(r: float, grid_k: int = 7) -> list[tuple[float, float]]:
    """Deterministic candidates on boundary inset by radius r."""
    pts: list[tuple[float, float]] = []
    xs = np.linspace(r, 1.0 - r, grid_k)
    ys = np.linspace(r, 1.0 - r, grid_k)
    # corners
    pts.extend([(r, r), (r, 1.0 - r), (1.0 - r, r), (1.0 - r, 1.0 - r)])
    # edges
    for x in xs:
        pts.append((x, r))
        pts.append((x, 1.0 - r))
    for y in ys:
        pts.append((r, y))
        pts.append((1.0 - r, y))
    # center
    pts.append((0.5, 0.5))
    # de-dup while preserving order
    seen = set()
    out = []
    for a, b in pts:
        key = (round(a, 12), round(b, 12))
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


def _tangent_candidates_to_two(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, r: float) -> list[np.ndarray]:
    """Circle-circle tangency candidates: center at distance (r1+r) from c1 and (r2+r) from c2."""
    d = c2 - c1
    dist = float(np.hypot(d[0], d[1]))
    if dist <= 1e-12:
        return []
    R1 = r1 + r
    R2 = r2 + r
    # intersection of two circles (c1, R1), (c2, R2)
    a = (R1 * R1 - R2 * R2 + dist * dist) / (2.0 * dist)
    h2 = R1 * R1 - a * a
    if h2 < -1e-12:
        return []
    h = float(np.sqrt(max(h2, 0.0)))
    ex = d / dist
    p = c1 + a * ex
    ey = np.array([-ex[1], ex[0]])
    p1 = p + h * ey
    p2 = p - h * ey
    if h <= 1e-14:
        return [p1]
    return [p1, p2]


def _interior_lattice_candidates(r: float, grid_k: int) -> list[np.ndarray]:
    """A small interior lattice to reduce boundary bias."""
    if grid_k < 2:
        return []
    xs = np.linspace(r, 1.0 - r, grid_k)
    ys = np.linspace(r, 1.0 - r, grid_k)
    pts: list[np.ndarray] = []
    # exclude boundary lines (already covered by edge candidates)
    for i in range(1, grid_k - 1):
        for j in range(1, grid_k - 1):
            pts.append(np.array([xs[i], ys[j]], dtype=float))
    return pts


def _knn_pairs(centers: np.ndarray, placed: int, k: int) -> list[tuple[int, int]]:
    """Deterministic k-NN pair list among first `placed` circles."""
    if placed < 2:
        return []
    C = centers[:placed]
    dx = C[:, 0:1] - C[None, :, 0]
    dy = C[:, 1:2] - C[None, :, 1]
    d2 = dx * dx + dy * dy
    np.fill_diagonal(d2, np.inf)

    pairs: list[tuple[int, int]] = []
    kk = max(1, min(k, placed - 1))
    for i in range(placed):
        nn = np.argpartition(d2[i], kk)[:kk]
        for j in nn:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            if a != b:
                pairs.append((a, b))

    # unique, stable order
    seen = set()
    out: list[tuple[int, int]] = []
    for a, b in pairs:
        if (a, b) not in seen:
            seen.add((a, b))
            out.append((a, b))
    return out


def _generate_candidates_for_radius(r: float, centers: np.ndarray, radii: np.ndarray, placed: int) -> np.ndarray:
    """Generate candidate center positions for a circle of radius r."""
    pts: list[np.ndarray] = []

    # Boundary/grid candidates (multiple grid densities)
    for x, y in _circle_line_candidates(r, grid_k=7):
        pts.append(np.array([x, y], dtype=float))
    for x, y in _circle_line_candidates(r, grid_k=11):
        pts.append(np.array([x, y], dtype=float))

    # Small interior lattice points
    pts.extend(_interior_lattice_candidates(r, grid_k=6))

    # Tangency to one circle + direction offsets
    if placed > 0:
        offs = np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
             [1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]],
            dtype=float,
        )
        offs /= np.linalg.norm(offs, axis=1, keepdims=True)
        for j in range(placed):
            cj = centers[j]
            dj = radii[j] + r
            for v in offs:
                pts.append(cj + dj * v)

    # Tangency to two circles (expanded with k-NN pairs)
    if placed >= 2:
        pair_list: list[tuple[int, int]] = []

        # Always include some structured pairs
        for k in range(1, placed):
            pair_list.append((0, k))
        for k in range(placed - 1):
            pair_list.append((k, k + 1))
        for a in range(min(placed, 10)):
            for b in range(a + 2, min(placed, a + 8)):
                pair_list.append((a, b))

        # Add k-NN based pairs to target tight gaps
        pair_list.extend(_knn_pairs(centers, placed, k=min(6, placed - 1)))

        # unique and cap
        seen = set()
        uniq: list[tuple[int, int]] = []
        max_pairs = min(140, placed * (placed - 1) // 2)
        for a, b in pair_list:
            if a > b:
                a, b = b, a
            if (a, b) not in seen:
                seen.add((a, b))
                uniq.append((a, b))
            if len(uniq) >= max_pairs:
                break

        for a, b in uniq:
            for p in _tangent_candidates_to_two(centers[a], radii[a], centers[b], radii[b], r):
                pts.append(p)

    if not pts:
        return np.empty((0, 2), dtype=float)

    P = np.vstack(pts)

    # Project into feasible square bounds for this radius
    P[:, 0] = np.clip(P[:, 0], r, 1.0 - r)
    P[:, 1] = np.clip(P[:, 1], r, 1.0 - r)

    # De-dup via rounding
    Pr = np.round(P, 10)
    _, idx = np.unique(Pr, axis=0, return_index=True)
    P = P[np.sort(idx)]

    return P


# ------------------------- Greedy constructive placement -------------------------

def _greedy_place(centers: np.ndarray, radii: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place circles in given order; radii are treated as targets but may be reduced.

    Returns (centers, radii) with circles placed in original index positions.
    """
    n = len(radii)
    c = np.zeros((n, 2), dtype=float)
    r = radii.copy()

    placed = 0
    for _, idx in enumerate(order):
        rt = float(r[idx])
        P = _generate_candidates_for_radius(rt, c, r, placed)
        best_p = None
        best_rad = -1.0

        if P.shape[0] == 0:
            P = np.array([[0.5, 0.5]], dtype=float)

        for p in P:
            rr = _max_radius_at_point(p, c, r, placed)
            if rr > best_rad + 1e-14:
                best_rad = rr
                best_p = p

        if best_p is None:
            best_p = np.array([0.5, 0.5], dtype=float)
            best_rad = _max_radius_at_point(best_p, c, r, placed)

        r_use = float(np.clip(min(rt, best_rad), 0.0, 0.5))
        c[idx] = best_p
        r[idx] = r_use
        placed += 1

    c = _clip_centers_to_square(c, r)
    return c, r


# ------------------------- Local improvement / repair -------------------------

def _relax_centers(centers: np.ndarray, radii: np.ndarray, iters: int = 240, step: float = 0.12) -> np.ndarray:
    """Iteratively push overlapping circles apart and clip to square."""
    c = centers.copy()
    r = radii

    for _ in range(iters):
        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        req = r[:, None] + r[None, :]
        ov = req - dist
        np.fill_diagonal(ov, 0.0)
        m = ov > 0.0
        if not np.any(m):
            break

        # Avoid dist==0 warnings by zeroing contributions on near-zero distances
        m0 = dist <= 1e-12
        if np.any(m0):
            dist = dist.copy()
            dist[m0] = 1.0

        ux = dx / dist
        uy = dy / dist

        # Any remaining non-finite values are neutralized
        ux[~np.isfinite(ux)] = 0.0
        uy[~np.isfinite(uy)] = 0.0

        # Force magnitude proportional to overlap
        fx = np.sum(ux * ov * m, axis=1)
        fy = np.sum(uy * ov * m, axis=1)
        F = np.stack([fx, fy], axis=1)

        # Normalize update to prevent huge jumps
        norm = np.linalg.norm(F, axis=1)
        scale = np.where(norm > 1e-12, 1.0 / norm, 0.0)
        upd = F * (step * scale[:, None])

        c = c + upd
        c = _clip_centers_to_square(c, r)

    return c


def _inflate_radii_with_projection(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 220,
    growth: float = 0.0025,
) -> np.ndarray:
    """Increase radii, projecting back to feasibility by per-circle caps."""
    c = centers
    r = radii.copy()

    for _ in range(iters):
        r_try = np.minimum(r + growth, r_max)

        # Apply per-circle feasible cap computed against r_try (a bit conservative)
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)
        cap_nb = np.min(dist - r_try[None, :], axis=1)
        cap = np.minimum(rb, cap_nb)

        r_new = np.minimum(r_try, cap)
        r_new = np.clip(r_new, r_min, r_max)

        if float(np.sum(r_new) - np.sum(r)) < 1e-10:
            break
        r = r_new

    return r


def _local_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    outer_iters: int = 14,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate center relaxation and radius inflation with plateau-escape jitter."""
    if rng is None:
        rng = np.random.default_rng(0)

    c = _clip_centers_to_square(centers, radii)
    r = radii.copy()

    best_score = -1.0
    plateau = 0
    for k in range(outer_iters):
        c = _relax_centers(c, r, iters=200, step=0.10 if k < 6 else 0.07)
        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=240, growth=0.0028 if k < 6 else 0.0018)

        # Per-circle feasibility tightening after inflation (avoid global deflation later)
        cap = _per_circle_radius_cap(c, r2, r_max=r_max)
        r2 = np.clip(np.minimum(r2, cap), r_min, r_max)

        c2 = _relax_centers(c, r2, iters=120, step=0.06)
        c2 = _clip_centers_to_square(c2, r2)

        if _total_violation(c2, r2) > 1e-10:
            c2 = _relax_centers(c2, r2, iters=260, step=0.09)
            c2 = _clip_centers_to_square(c2, r2)

        c, r = c2, r2

        score = float(np.sum(r))
        if score > best_score + 1e-9:
            best_score = score
            plateau = 0
        else:
            plateau += 1

            # Deterministic plateau escape: tiny jitter, then repair
            if plateau >= 2:
                j = (rng.standard_normal(size=c.shape) * 0.0025).astype(float)
                c = _clip_centers_to_square(c + j, r)
                c = _relax_centers(c, r, iters=160, step=0.08)
                cap = _per_circle_radius_cap(c, r, r_max=r_max)
                r = np.clip(np.minimum(r, cap), r_min, r_max)

            if plateau >= 4:
                break

    return c, r


# ------------------------- Radii generator -------------------------

def _initial_radii(n: int, rng: np.random.Generator, r_min: float, r_max: float, mode: str) -> np.ndarray:
    """Deterministic-ish radii seeds (decision variables)."""
    if mode == "equal":
        return np.full(n, 0.085, dtype=float)
    if mode == "two_tier":
        r = np.full(n, 0.078, dtype=float)
        big_idx = np.array([0, 1, 2, 3, 4, 5], dtype=int)
        r[big_idx] = 0.105
        return r
    if mode == "jitter":
        base = 0.082
        jit = rng.normal(0.0, 0.010, size=n)
        r = base + jit
        return np.clip(r, r_min, r_max)
    return np.full(n, 0.08, dtype=float)


# ------------------------- Main constructor -------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    r_min = 0.004
    r_max = 0.22

    # Multi-start but deterministic: fixed seeds and modes
    seeds = [0, 1, 2, 3, 4, 5]
    modes = ["equal", "two_tier", "jitter"]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = -1.0

    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)
            order = np.argsort(-r0)
            c1, r1 = _greedy_place(np.zeros((n, 2), dtype=float), r0, order)

            # Local improvement (seed-threaded)
            c2, r2 = _local_optimize(c1, r1, r_min, r_max, outer_iters=16, rng=rng)

            # Sanity checks
            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final feasibility touch
            c2 = _relax_centers(c2, r2, iters=260, step=0.08)
            c2 = _clip_centers_to_square(c2, r2)

            # Tighten by per-circle caps (prefer this over global deflation)
            cap = _per_circle_radius_cap(c2, r2, r_max=r_max)
            r2 = np.clip(np.minimum(r2, cap), r_min, r_max)

            # If any residual overlap remains, apply a very small uniform deflation
            viol = _total_violation(c2, r2)
            if viol > 1e-8:
                dx, dy, d2 = _pairwise_deltas(c2)
                dist = np.sqrt(np.maximum(d2, 1e-18))
                np.fill_diagonal(dist, np.inf)
                denom = r2[:, None] + r2[None, :]
                alpha = float(np.min(dist / np.maximum(denom, 1e-18)))
                alpha = min(1.0, max(0.0, alpha * 0.9998))
                if np.isfinite(alpha) and alpha > 0.0:
                    r2 = np.clip(r2 * alpha, r_min, r_max)
                    c2 = _clip_centers_to_square(c2, r2)

            score = float(np.sum(r2))
            if score > best_score:
                best_score = score
                best_c, best_r = c2.copy(), r2.copy()

    sum_radii = float(np.sum(best_r))
    return best_c, best_r, sum_radii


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
