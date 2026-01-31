# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Refactored into a deterministic, modular pipeline:
  (1) Radii are decision variables with bounds; objective is maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges and
      tangencies to already placed circles.
  (3) Local improvement loop that increases radii and relaxes centers while
      enforcing constraints via projection + overlap-repair.
  (4) Multi-start with fixed seeds; keep best.

Improvements vs previous iteration:
  - Avoid RuntimeWarning in _relax_centers by guarding dist==0 explicitly.
  - Expand candidate generation:
      * multiple edge grids (7 and 11)
      * small interior lattice points
      * tangency-to-two using k-nearest-neighbor pairs (by center distance)
  - Plateau escape: deterministic jitter + re-relax + re-inflate.
  - Tighter per-circle radius capping after inflation to reduce late global deflation.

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


def _per_circle_radius_caps(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Compute per-circle max feasible radius given current configuration.

    cap_i = min(boundary_clearance_i, min_j (d_ij - r_j)).
    """
    c = centers
    r = radii
    rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    np.fill_diagonal(dist, np.inf)
    ro = np.min(dist - r[None, :], axis=1)
    return np.minimum(rb, ro)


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
    # de-dup
    seen = set()
    out: list[tuple[float, float]] = []
    for a, b in pts:
        key = (round(a, 12), round(b, 12))
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


def _interior_lattice_candidates(r: float, k: int = 5) -> list[tuple[float, float]]:
    """Small interior lattice points to reduce boundary bias."""
    # Keep inset from boundary by r.
    # Use k points per axis; omit the exact boundary.
    if k < 3:
        k = 3
    xs = np.linspace(r, 1.0 - r, k)
    ys = np.linspace(r, 1.0 - r, k)
    pts: list[tuple[float, float]] = []
    for i in range(1, k - 1):
        for j in range(1, k - 1):
            pts.append((float(xs[i]), float(ys[j])))
    # a couple of offset centers
    pts.append((0.5, 0.5))
    pts.append((0.5, 0.5 + 0.12))
    pts.append((0.5 + 0.12, 0.5))
    return pts


def _tangent_candidates_to_two(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, r: float) -> list[np.ndarray]:
    """Circle-circle tangency candidates: center at distance (r1+r) from c1 and (r2+r) from c2."""
    d = c2 - c1
    dist = float(np.hypot(d[0], d[1]))
    if dist <= 1e-12:
        return []
    R1 = r1 + r
    R2 = r2 + r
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


def _knn_pairs(centers: np.ndarray, placed: int, k: int = 6, max_pairs: int = 120) -> list[tuple[int, int]]:
    """Deterministic kNN pair list among first `placed` circles."""
    if placed < 2:
        return []
    C = centers[:placed]
    dx, dy, d2 = _pairwise_deltas(C)
    np.fill_diagonal(d2, np.inf)
    pairs: list[tuple[int, int]] = []
    # For each i, take k nearest j>i
    for i in range(placed):
        js = np.argpartition(d2[i], min(k, placed - 1))[: min(k, placed - 1)]
        # sort by distance for determinism
        js = js[np.argsort(d2[i, js])]
        for j in js:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            if a != b:
                pairs.append((a, b))
    # unique and deterministic order
    seen = set()
    uniq: list[tuple[int, int]] = []
    for a, b in pairs:
        if (a, b) not in seen:
            seen.add((a, b))
            uniq.append((a, b))
        if len(uniq) >= max_pairs:
            break
    return uniq


def _generate_candidates_for_radius(r: float, centers: np.ndarray, radii: np.ndarray, placed: int) -> np.ndarray:
    """Generate candidate center positions for a circle of radius r."""
    pts: list[np.ndarray] = []

    # Boundary/grid candidates (multiple resolutions)
    for x, y in _circle_line_candidates(r, grid_k=7):
        pts.append(np.array([x, y], dtype=float))
    for x, y in _circle_line_candidates(r, grid_k=11):
        pts.append(np.array([x, y], dtype=float))

    # Interior lattice
    for x, y in _interior_lattice_candidates(r, k=5):
        pts.append(np.array([x, y], dtype=float))

    # Tangency-ish to one circle (fast offsets)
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

    # Tangency to two circles using kNN pairs
    if placed >= 2:
        pairs = _knn_pairs(centers, placed, k=6, max_pairs=140)
        for a, b in pairs:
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
    for idx in order:
        rt = float(r[idx])
        P = _generate_candidates_for_radius(rt, c, r, placed)
        if P.shape[0] == 0:
            P = np.array([[0.5, 0.5]], dtype=float)

        best_p = None
        best_rad = -1.0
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
        dist = np.sqrt(np.maximum(d2, 0.0))
        req = r[:, None] + r[None, :]
        ov = req - dist
        np.fill_diagonal(ov, 0.0)
        m = ov > 0.0
        if not np.any(m):
            break

        # Guard division by zero: where dist is too small, set direction to 0
        m0 = dist <= 1e-12
        dist_safe = dist.copy()
        dist_safe[m0] = 1.0

        ux = dx / dist_safe
        uy = dy / dist_safe
        ux[m0] = 0.0
        uy[m0] = 0.0

        fx = np.sum(ux * ov * m, axis=1)
        fy = np.sum(uy * ov * m, axis=1)
        F = np.stack([fx, fy], axis=1)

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
    """Increase radii, projecting back to feasibility by reducing if needed."""
    c = centers
    r = radii.copy()

    for _ in range(iters):
        r_try = np.minimum(r + growth, r_max)

        # Boundary cap
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        # Overlap cap using r_try on both sides (conservative)
        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)
        cap_from_others = np.min(dist - r_try[None, :], axis=1)
        r_new = np.minimum(r_try, cap_from_others)

        # Extra per-circle cap computed from current r_new (tighten earlier to avoid end deflation)
        r_new = np.clip(r_new, r_min, r_max)
        cap2 = _per_circle_radius_caps(c, r_new)
        r_new = np.minimum(r_new, cap2)
        r_new = np.clip(r_new, r_min, r_max)

        if float(np.sum(r_new) - np.sum(r)) < 1e-10:
            break
        r = r_new

    return r


def _jitter_centers_deterministic(
    centers: np.ndarray,
    radii: np.ndarray,
    rng: np.random.Generator,
    scale: float = 0.004,
) -> np.ndarray:
    """Small deterministic jitter to escape plateaus, then clip."""
    c = centers.copy()
    # jitter proportional to available clearance to boundary
    rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
    amp = np.minimum(scale, 0.35 * np.maximum(rb - radii, 0.0))
    j = rng.normal(0.0, 1.0, size=c.shape)
    jn = np.linalg.norm(j, axis=1, keepdims=True)
    j = np.where(jn > 1e-12, j / jn, 0.0)
    c = c + j * amp[:, None]
    c = _clip_centers_to_square(c, radii)
    return c


def _local_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    rng: np.random.Generator,
    outer_iters: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate center relaxation and radius inflation."""
    c = _clip_centers_to_square(centers, radii)
    r = radii.copy()

    best_score = -1.0
    plateau = 0

    for k in range(outer_iters):
        c = _relax_centers(c, r, iters=200, step=0.10 if k < 6 else 0.07)
        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=240, growth=0.0028 if k < 6 else 0.0018)
        c2 = _relax_centers(c, r2, iters=120, step=0.06)
        c2 = _clip_centers_to_square(c2, r2)

        if _total_violation(c2, r2) > 1e-9:
            c2 = _relax_centers(c2, r2, iters=260, step=0.09)
            c2 = _clip_centers_to_square(c2, r2)

        # Tighten radii immediately based on caps (helps prevent end global shrink)
        caps = _per_circle_radius_caps(c2, r2)
        r2 = np.minimum(r2, caps)
        r2 = np.clip(r2, r_min, r_max)

        c, r = c2, r2

        score = float(np.sum(r))
        if score > best_score + 1e-9:
            best_score = score
            plateau = 0
        else:
            plateau += 1

        # Plateau escape: jitter then quick relax+inflate (deterministic via rng)
        if plateau >= 2 and k + 1 < outer_iters:
            c = _jitter_centers_deterministic(c, r, rng, scale=0.0035)
            c = _relax_centers(c, r, iters=140, step=0.085)
            r = _inflate_radii_with_projection(c, r, r_min, r_max, iters=140, growth=0.0016)
            c = _relax_centers(c, r, iters=120, step=0.06)
            c = _clip_centers_to_square(c, r)
            caps = _per_circle_radius_caps(c, r)
            r = np.minimum(r, caps)
            r = np.clip(r, r_min, r_max)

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

            c2, r2 = _local_optimize(c1, r1, r_min, r_max, rng=rng, outer_iters=16)

            # Sanity checks
            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final feasibility touch
            c2 = _relax_centers(c2, r2, iters=260, step=0.08)
            c2 = _clip_centers_to_square(c2, r2)
            caps = _per_circle_radius_caps(c2, r2)
            r2 = np.minimum(r2, caps)
            r2 = np.clip(r2, r_min, r_max)

            # If any residual overlap, compute a conservative uniform scaling (rare)
            viol = _total_violation(c2, r2)
            if viol > 1e-8:
                dx, dy, d2 = _pairwise_deltas(c2)
                dist = np.sqrt(np.maximum(d2, 1e-18))
                np.fill_diagonal(dist, np.inf)
                denom = r2[:, None] + r2[None, :]
                alpha = float(np.min(dist / np.maximum(denom, 1e-18)))
                alpha = min(1.0, max(0.0, alpha * 0.9995))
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
