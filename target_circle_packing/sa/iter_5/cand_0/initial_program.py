# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Radii seeds (decision variables) with bounds; objective maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges,
      circle tangencies (2-circle), plus wall+tangency candidates.
  (3) Local improvement: alternate overlap-relaxation of centers and projected
      radius inflation; includes mild wall-repulsion to reduce wasted slack.
  (4) Multi-start with fixed seeds; keep the best.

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
    dx = centers[:, 0:1] - centers[None, :, 0]
    dy = centers[:, 1:2] - centers[None, :, 1]
    d2 = dx * dx + dy * dy
    return dx, dy, d2


def _overlap_matrix(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    dx, dy, d2 = _pairwise_deltas(centers)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    req = radii[:, None] + radii[None, :]
    ov = req - dist
    np.fill_diagonal(ov, 0.0)
    return ov


def _total_violation(centers: np.ndarray, radii: np.ndarray) -> float:
    ov = _overlap_matrix(centers, radii)
    overlap_v = float(np.sum(np.maximum(ov, 0.0)))
    left = np.maximum(radii - centers[:, 0], 0.0)
    right = np.maximum(centers[:, 0] + radii - 1.0, 0.0)
    bot = np.maximum(radii - centers[:, 1], 0.0)
    top = np.maximum(centers[:, 1] + radii - 1.0, 0.0)
    bound_v = float(np.sum(left + right + bot + top))
    return overlap_v + bound_v


def _max_radius_at_point(p: np.ndarray, centers: np.ndarray, radii: np.ndarray, placed: int) -> float:
    x, y = float(p[0]), float(p[1])
    rb = min(x, 1.0 - x, y, 1.0 - y)
    if placed <= 0:
        return rb
    d = np.linalg.norm(centers[:placed] - p[None, :], axis=1)
    ro = float(np.min(d - radii[:placed]))
    return min(rb, ro)


def _boundary_slack_at_point(p: np.ndarray, r: float) -> float:
    """How much slack remains to nearest wall when placing radius r at p."""
    return float(min(p[0] - r, 1.0 - r - p[0], p[1] - r, 1.0 - r - p[1]))


def _nearest_k_clearances(p: np.ndarray, centers: np.ndarray, radii: np.ndarray, placed: int, k: int = 6) -> float:
    """Sum of clearances to k nearest placed circles (positive = room, negative = overlap)."""
    if placed <= 0:
        return 0.0
    d = np.linalg.norm(centers[:placed] - p[None, :], axis=1)
    clr = d - radii[:placed]
    if placed <= k:
        return float(np.sum(clr))
    idx = np.argpartition(clr, k)[:k]
    return float(np.sum(clr[idx]))


# ------------------------- Candidate generation -------------------------

def _circle_line_candidates(r: float, grid_k: int = 7) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    xs = np.linspace(r, 1.0 - r, grid_k)
    ys = np.linspace(r, 1.0 - r, grid_k)
    pts.extend([(r, r), (r, 1.0 - r), (1.0 - r, r), (1.0 - r, 1.0 - r)])
    for x in xs:
        pts.append((x, r))
        pts.append((x, 1.0 - r))
    for y in ys:
        pts.append((r, y))
        pts.append((1.0 - r, y))
    pts.append((0.5, 0.5))
    seen = set()
    out = []
    for a, b in pts:
        key = (round(a, 12), round(b, 12))
        if key not in seen:
            seen.add(key)
            out.append((a, b))
    return out


def _tangent_candidates_to_two(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, r: float) -> list[np.ndarray]:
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


def _wall_circle_tangency_candidates(c: np.ndarray, rc: float, r: float) -> list[np.ndarray]:
    """Candidates tangent to one wall and one existing circle.

    For each wall (x=r, x=1-r, y=r, y=1-r), solve intersection with circle
    centered at c of radius (rc+r).
    """
    R = rc + r
    out: list[np.ndarray] = []
    cx, cy = float(c[0]), float(c[1])

    # x = r
    x = r
    dx = x - cx
    t2 = R * R - dx * dx
    if t2 >= -1e-12:
        t = float(np.sqrt(max(t2, 0.0)))
        out.append(np.array([x, cy + t]))
        out.append(np.array([x, cy - t]))

    # x = 1-r
    x = 1.0 - r
    dx = x - cx
    t2 = R * R - dx * dx
    if t2 >= -1e-12:
        t = float(np.sqrt(max(t2, 0.0)))
        out.append(np.array([x, cy + t]))
        out.append(np.array([x, cy - t]))

    # y = r
    y = r
    dy = y - cy
    t2 = R * R - dy * dy
    if t2 >= -1e-12:
        t = float(np.sqrt(max(t2, 0.0)))
        out.append(np.array([cx + t, y]))
        out.append(np.array([cx - t, y]))

    # y = 1-r
    y = 1.0 - r
    dy = y - cy
    t2 = R * R - dy * dy
    if t2 >= -1e-12:
        t = float(np.sqrt(max(t2, 0.0)))
        out.append(np.array([cx + t, y]))
        out.append(np.array([cx - t, y]))

    return out


def _generate_candidates_for_radius(r: float, centers: np.ndarray, radii: np.ndarray, placed: int) -> np.ndarray:
    pts: list[np.ndarray] = []

    # Boundary/grid candidates
    for x, y in _circle_line_candidates(r, grid_k=7):
        pts.append(np.array([x, y], dtype=float))

    if placed > 0:
        # Quick offsets around existing circles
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

        # Wall + circle tangency candidates
        for j in range(placed):
            for p in _wall_circle_tangency_candidates(centers[j], float(radii[j]), r):
                pts.append(p)

    # Tangency to two circles
    if placed >= 2:
        pair_list = []
        max_pairs = min(140, placed * (placed - 1) // 2)

        # include adjacent by insertion order and some anchor pairs
        for k in range(1, placed):
            pair_list.append((0, k))
        for k in range(placed - 1):
            pair_list.append((k, k + 1))

        # include pairs among larger/earlier circles
        for a in range(min(placed, 14)):
            for b in range(a + 1, min(placed, a + 11)):
                pair_list.append((a, b))

        seen = set()
        uniq = []
        for a, b in pair_list:
            if a > b:
                a, b = b, a
            if (a, b) not in seen:
                seen.add((a, b))
                uniq.append((a, b))
            if len(uniq) >= max_pairs:
                break
        for a, b in uniq:
            for p in _tangent_candidates_to_two(centers[a], float(radii[a]), centers[b], float(radii[b]), r):
                pts.append(p)

    if not pts:
        return np.empty((0, 2), dtype=float)

    P = np.vstack(pts)
    P[:, 0] = np.clip(P[:, 0], r, 1.0 - r)
    P[:, 1] = np.clip(P[:, 1], r, 1.0 - r)

    Pr = np.round(P, 10)
    _, idx = np.unique(Pr, axis=0, return_index=True)
    return P[np.sort(idx)]


# ------------------------- Greedy constructive placement -------------------------

def _greedy_place(radii: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place circles in given order; radii are targets but may be reduced."""
    n = len(radii)
    c = np.zeros((n, 2), dtype=float)
    r = radii.copy()

    placed = 0
    for _, idx in enumerate(order):
        rt = float(r[idx])
        P = _generate_candidates_for_radius(rt, c, r, placed)
        if P.shape[0] == 0:
            P = np.array([[0.5, 0.5]], dtype=float)

        best_p = None
        best_score = -1e30

        # lookahead-style scoring: prioritize feasible max radius, penalize blocking
        for p in P:
            rr = _max_radius_at_point(p, c, r, placed)
            slack = _boundary_slack_at_point(p, rt)
            near = _nearest_k_clearances(p, c, r, placed, k=6)

            # Main term: achievable radius. Secondary: keep some wall slack and neighbor clearance.
            score = 10.0 * rr + 0.12 * slack + 0.02 * near
            if score > best_score:
                best_score = score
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

def _relax_centers(
    centers: np.ndarray,
    radii: np.ndarray,
    iters: int = 240,
    step: float = 0.12,
    wall_push: float = 0.015,
) -> np.ndarray:
    """Iteratively push overlapping circles apart, plus mild wall repulsion.

    wall_push pushes away from walls when there is slack; it reduces the tendency
    to waste area by drifting into corners unless forced.
    """
    c = centers.copy()
    r = radii

    for _ in range(iters):
        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        req = r[:, None] + r[None, :]
        ov = req - dist
        np.fill_diagonal(ov, 0.0)
        m = ov > 0.0

        # overlap forces
        ux = dx / dist
        uy = dy / dist
        ux[~np.isfinite(ux)] = 0.0
        uy[~np.isfinite(uy)] = 0.0
        fx = np.sum(ux * ov * m, axis=1)
        fy = np.sum(uy * ov * m, axis=1)
        F = np.stack([fx, fy], axis=1)

        # wall repulsion (smooth, small)
        if wall_push > 0.0:
            # distance from each wall for the center minus radius
            dl = c[:, 0] - r
            dr = (1.0 - r) - c[:, 0]
            db = c[:, 1] - r
            dt = (1.0 - r) - c[:, 1]

            # push away from closer wall if slack exists
            # Using 1/(d+eps) differences yields gentle center preference.
            eps = 1e-6
            wx = (1.0 / (dl + eps)) - (1.0 / (dr + eps))
            wy = (1.0 / (db + eps)) - (1.0 / (dt + eps))
            W = np.stack([wx, wy], axis=1)
            # damp for circles already tight to walls (d ~ 0)
            damp = np.minimum.reduce([dl, dr, db, dt])
            damp = np.clip(damp, 0.0, 0.25) / 0.25
            F = F + wall_push * W * damp[:, None]

        if not np.any(m) and wall_push <= 0.0:
            break

        norm = np.linalg.norm(F, axis=1)
        scale = np.zeros_like(norm)
        mask = norm > 1e-12
        scale[mask] = 1.0 / norm[mask]
        upd = F * (step * scale[:, None])

        c = c + upd
        c = _clip_centers_to_square(c, r)

        if not np.any(m):
            # even if no overlaps, allow a few wall-push settling iterations
            if wall_push <= 0.0:
                break
            wall_push *= 0.985
            if wall_push < 1e-4:
                break

    return c


def _inflate_radii_with_projection(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 220,
    growth: float = 0.0025,
) -> np.ndarray:
    """Increase radii, projecting back to feasibility by capping by boundaries and neighbors."""
    c = centers
    r = radii.copy()

    for _ in range(iters):
        r_try = np.minimum(r + growth, r_max)

        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)

        cap = np.min(dist - r_try[None, :], axis=1)
        r_new = np.minimum(r_try, cap)
        r_new = np.clip(r_new, r_min, r_max)

        if float(np.sum(r_new) - np.sum(r)) < 1e-10:
            break
        r = r_new

    return r


def _uniform_inflate_then_project(centers: np.ndarray, radii: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    """Try to scale radii up uniformly while keeping centers fixed."""
    c = centers
    r = radii.copy()

    eps = 0.012
    for _ in range(22):
        r_try = np.clip(r * (1.0 + eps), r_min, r_max)
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)
        cap = np.min(dist - r_try[None, :], axis=1)
        r_proj = np.minimum(r_try, cap)
        r_proj = np.clip(r_proj, r_min, r_max)

        if _total_violation(c, r_proj) <= 1e-9 and float(np.sum(r_proj) - np.sum(r)) > 1e-12:
            r = r_proj
        else:
            eps *= 0.5
            if eps < 1e-5:
                break

    return r


def _swap_similar_radii_centers(centers: np.ndarray, radii: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Deterministic-rng swap of a few pairs with similar radii to escape deadlocks."""
    c = centers.copy()
    r = radii
    idx = np.argsort(r)
    # swap among nearby radii ranks
    for _ in range(3):
        a = int(rng.integers(4, len(r) - 1))
        i = int(idx[a])
        j = int(idx[a - 1])
        c[[i, j]] = c[[j, i]]
    return c


def _jitter_centers(centers: np.ndarray, radii: np.ndarray, rng: np.random.Generator, scale: float = 0.01) -> np.ndarray:
    c = centers.copy()
    jit = rng.normal(0.0, scale, size=c.shape)
    c = c + jit
    c = _clip_centers_to_square(c, radii)
    return c


def _local_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    outer_iters: int = 14,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    c = _clip_centers_to_square(centers, radii)
    r = radii.copy()

    best_score = float(np.sum(r))
    plateau = 0

    for k in range(outer_iters):
        # occasional deterministic escape
        if rng is not None and k in (5, 10):
            c = _swap_similar_radii_centers(c, r, rng)
            c = _jitter_centers(c, r, rng, scale=0.006 if k == 5 else 0.004)

        c = _relax_centers(c, r, iters=210, step=0.10 if k < 6 else 0.075, wall_push=0.018)
        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=280, growth=0.0032 if k < 6 else 0.0021)
        c2 = _relax_centers(c, r2, iters=160, step=0.065, wall_push=0.014)
        c2 = _clip_centers_to_square(c2, r2)

        if _total_violation(c2, r2) > 1e-9:
            c2 = _relax_centers(c2, r2, iters=360, step=0.085, wall_push=0.012)
            c2 = _clip_centers_to_square(c2, r2)

        c, r = c2, r2

        score = float(np.sum(r))
        if score > best_score + 2e-10:
            best_score = score
            plateau = 0
        else:
            plateau += 1
            if plateau >= 4:
                break

    r = _uniform_inflate_then_project(c, r, r_min, r_max)
    c = _clip_centers_to_square(c, r)
    return c, r


# ------------------------- Radii generator -------------------------

def _ramp_radii(n: int, r_min: float, r_max: float, a: float, b: float, p: float) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)
    # larger first (t=0) -> smaller (t=1)
    rr = a * (1.0 - t) ** p + b
    rr = np.clip(rr, r_min, r_max)
    # sort descending to enforce strong size gradient
    rr = np.sort(rr)[::-1]
    return rr


def _few_large_many_medium(n: int, r_min: float, r_max: float, big: int, med: int, r_big: float, r_med: float, r_small: float) -> np.ndarray:
    r = np.full(n, r_small, dtype=float)
    r[:big] = r_big
    r[big:big + med] = r_med
    r = np.clip(r, r_min, r_max)
    r = np.sort(r)[::-1]
    return r


def _initial_radii(n: int, rng: np.random.Generator, r_min: float, r_max: float, mode: str) -> np.ndarray:
    if mode == "equal":
        return np.full(n, 0.085, dtype=float)

    if mode == "two_tier":
        r = np.full(n, 0.076, dtype=float)
        r[:7] = 0.112
        return np.clip(np.sort(r)[::-1], r_min, r_max)

    if mode == "three_tier":
        r = np.full(n, 0.071, dtype=float)
        r[:4] = 0.145
        r[4:12] = 0.095
        return np.clip(np.sort(r)[::-1], r_min, r_max)

    if mode == "ramp1":
        return _ramp_radii(n, r_min, r_max, a=0.135, b=0.026, p=1.9)

    if mode == "ramp2":
        return _ramp_radii(n, r_min, r_max, a=0.160, b=0.018, p=2.6)

    if mode == "few_large":
        return _few_large_many_medium(n, r_min, r_max, big=3, med=10, r_big=0.18, r_med=0.095, r_small=0.045)

    if mode == "few_large2":
        return _few_large_many_medium(n, r_min, r_max, big=4, med=9, r_big=0.165, r_med=0.102, r_small=0.040)

    if mode == "jitter_ramp":
        base = _ramp_radii(n, r_min, r_max, a=0.145, b=0.024, p=2.2)
        jit = rng.normal(0.0, 0.006, size=n)
        r = np.clip(base + jit, r_min, r_max)
        return np.sort(r)[::-1]

    if mode == "jitter":
        base = 0.082
        jit = rng.normal(0.0, 0.012, size=n)
        r = np.clip(base + jit, r_min, r_max)
        return np.sort(r)[::-1]

    return np.full(n, 0.08, dtype=float)


# ------------------------- Main constructor -------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    r_min = 0.004
    r_max = 0.22

    # Deterministic multi-start (moderate count)
    seeds = list(range(24))
    modes = [
        "ramp1",
        "ramp2",
        "few_large",
        "few_large2",
        "three_tier",
        "two_tier",
        "jitter_ramp",
        "jitter",
        "equal",
    ]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = -1.0

    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)

            # Place strictly largest-first; only shuffle within small-equal bins
            # to diversify without destroying size gradient.
            base_order = np.argsort(-r0, kind="mergesort")
            order = base_order.copy()
            # shuffle within bins where radii are very close
            i = 0
            while i < n:
                j = i + 1
                while j < n and abs(r0[order[j]] - r0[order[i]]) < 2e-3:
                    j += 1
                if j - i > 1:
                    sub = order[i:j].copy()
                    rng.shuffle(sub)
                    order[i:j] = sub
                i = j

            c1, r1 = _greedy_place(r0, order)
            c2, r2 = _local_optimize(c1, r1, r_min, r_max, outer_iters=16, rng=rng)

            # Sanity checks
            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final relax + uniform inflate
            c2 = _relax_centers(c2, r2, iters=340, step=0.082, wall_push=0.012)
            c2 = _clip_centers_to_square(c2, r2)
            r2 = _uniform_inflate_then_project(c2, r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # If residual overlap, do a tiny targeted deflation factor
            viol = _total_violation(c2, r2)
            if viol > 1e-8:
                dx, dy, d2 = _pairwise_deltas(c2)
                dist = np.sqrt(np.maximum(d2, 1e-18))
                np.fill_diagonal(dist, np.inf)
                denom = r2[:, None] + r2[None, :]
                alpha = float(np.min(dist / np.maximum(denom, 1e-18)))
                alpha = min(1.0, max(0.0, alpha * 0.9996))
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
