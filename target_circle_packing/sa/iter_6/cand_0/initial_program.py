# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Radii seeds (decision variables) with bounds; objective maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges,
      circle tangencies (2-circle), plus wall+tangency candidates.
  (3) Local improvement: overlap-relaxation of centers + penalty-based radius
      growth (no global min-cap that crushes all radii).
  (4) Multi-start with fixed seeds and deterministic threading.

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


def _sanity(c: np.ndarray, r: np.ndarray) -> bool:
    return (
        isinstance(c, np.ndarray)
        and isinstance(r, np.ndarray)
        and c.shape == (26, 2)
        and r.shape == (26,)
        and np.all(np.isfinite(c))
        and np.all(np.isfinite(r))
        and np.all(r >= 0.0)
    )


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
    """Candidates tangent to one wall and one existing circle."""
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

    for x, y in _circle_line_candidates(r, grid_k=7):
        pts.append(np.array([x, y], dtype=float))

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

        for j in range(placed):
            for p in _wall_circle_tangency_candidates(centers[j], float(radii[j]), r):
                pts.append(p)

    if placed >= 2:
        pair_list = []
        max_pairs = min(120, placed * (placed - 1) // 2)
        for k in range(1, placed):
            pair_list.append((0, k))
        for k in range(placed - 1):
            pair_list.append((k, k + 1))
        for a in range(min(placed, 12)):
            for b in range(a + 2, min(placed, a + 9)):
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
        best_rad = -1.0
        best_wall_margin = -1.0

        for p in P:
            rr = _max_radius_at_point(p, c, r, placed)
            wall_margin = min(p[0] - rt, 1.0 - rt - p[0], p[1] - rt, 1.0 - rt - p[1])
            if (rr > best_rad + 1e-14) or (abs(rr - best_rad) <= 1e-14 and wall_margin > best_wall_margin):
                best_rad = rr
                best_wall_margin = wall_margin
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

def _relax_centers(centers: np.ndarray, radii: np.ndarray, iters: int = 260, step: float = 0.11) -> np.ndarray:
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

        ux = dx / dist
        uy = dy / dist
        ux[~np.isfinite(ux)] = 0.0
        uy[~np.isfinite(uy)] = 0.0

        fx = np.sum(ux * ov * m, axis=1)
        fy = np.sum(uy * ov * m, axis=1)
        F = np.stack([fx, fy], axis=1)

        norm = np.linalg.norm(F, axis=1)
        scale = np.zeros_like(norm)
        mask = norm > 1e-12
        scale[mask] = 1.0 / norm[mask]
        upd = F * (step * scale[:, None])

        c = c + upd
        c = _clip_centers_to_square(c, r)

    return c


def _limit_radii_by_geometry(centers: np.ndarray, radii: np.ndarray, r_max: float) -> np.ndarray:
    """Hard-cap radii by wall clearance and (conservatively) neighbor clearance.

    IMPORTANT: this is a cap only, not a min-over-neighbors projection step used as
    an update. It is used to keep intermediate steps numerically reasonable.
    """
    c = centers
    r = radii.copy()

    rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
    r = np.minimum(r, rb)
    r = np.minimum(r, r_max)

    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    np.fill_diagonal(dist, np.inf)

    # For each i, neighbor-based cap: r_i <= min_j (d_ij - r_j)
    cap_nb = np.min(dist - r[None, :], axis=1)
    r = np.minimum(r, cap_nb)
    return r


def _radius_ascent_with_penalty(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 420,
    lr: float = 0.008,
    overlap_w: float = 1.7,
    bound_w: float = 2.2,
    smooth: float = 1e-3,
) -> np.ndarray:
    """Increase sum(r) while softly penalizing overlaps and boundary violations.

    This avoids a global min-cap projection that can collapse all radii.
    Update is per-circle and only reduces growth when that circle is responsible
    for violations.
    """
    c = centers
    r = np.clip(radii.copy(), r_min, r_max)

    for _ in range(iters):
        # Objective gradient for sum(r) is +1 for all components.
        g = np.ones_like(r)

        # Boundary penalties (hinge-like, smoothed)
        # v_left = max(r - x, 0) ; dv/dr = 1 when active
        x = c[:, 0]
        y = c[:, 1]
        v_left = r - x
        v_right = r - (1.0 - x)
        v_bot = r - y
        v_top = r - (1.0 - y)
        act = (v_left > 0.0).astype(float) + (v_right > 0.0).astype(float) + (v_bot > 0.0).astype(float) + (v_top > 0.0).astype(float)
        g -= bound_w * act

        # Pairwise overlap penalties
        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        req = r[:, None] + r[None, :]
        ov = req - dist  # positive => overlap
        np.fill_diagonal(ov, 0.0)

        # Smooth-ish hinge: p = max(ov,0)
        p = np.maximum(ov, 0.0)

        # d/d r_i sum_{j!=i} overlap_w * p_ij^2  => 2*overlap_w*sum_j p_ij
        g -= (2.0 * overlap_w) * np.sum(p, axis=1)

        # Small regularizer to prevent runaway step when infeasible
        # (keeps things stable near dense contact)
        g = g / (1.0 + smooth * np.abs(g))

        r_new = r + lr * g
        r_new = np.clip(r_new, r_min, r_max)

        # Apply a gentle hard-cap by walls; don't neighbor-cap here (can crush).
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_new = np.minimum(r_new, rb)
        r_new = np.clip(r_new, r_min, r_max)

        if float(np.sum(r_new) - np.sum(r)) < 1e-12:
            # allow a few more steps if we are still violating heavily
            if _total_violation(c, r_new) < 1e-8:
                r = r_new
                break
        r = r_new

    # Final conservative cap to remove obvious overflows (still no global shrink)
    r = np.clip(r, r_min, r_max)
    r = np.minimum(r, np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]]))
    r = np.clip(r, r_min, r_max)
    return r


def _targeted_overlap_deflate(centers: np.ndarray, radii: np.ndarray, r_min: float, iters: int = 80) -> np.ndarray:
    """If overlaps remain, deflate only circles involved in overlaps.

    This replaces the prior global alpha scaling (which could collapse score).
    """
    c = centers
    r = radii.copy()

    for _ in range(iters):
        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        req = r[:, None] + r[None, :]
        ov = req - dist
        np.fill_diagonal(ov, 0.0)
        m = ov > 0.0
        if not np.any(m):
            break

        # per-circle overlap amount
        ov_i = np.sum(np.maximum(ov, 0.0), axis=1)
        if float(np.max(ov_i)) <= 1e-12:
            break

        # shrink proportional to how much each circle overlaps
        # clamp shrink so we don't crater radii
        shrink = np.clip(0.25 * ov_i, 0.0, 0.02)
        r = np.maximum(r - shrink, r_min)

        # also ensure within walls
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r = np.minimum(r, rb)
        r = np.maximum(r, r_min)

    return r


def _uniform_scale_feasible(centers: np.ndarray, radii: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    """Maximize a uniform scale factor on current radius profile (centers fixed).

    Uses a short deterministic binary search on s.
    """
    c = centers
    r0 = np.clip(radii.copy(), r_min, r_max)

    # Upper bound from walls
    rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
    s_hi = float(np.min(np.where(r0 > 1e-18, rb / r0, np.inf)))
    s_hi = min(s_hi, 1.5)

    if not np.isfinite(s_hi) or s_hi <= 1.0:
        return r0

    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    np.fill_diagonal(dist, np.inf)

    def feasible(s: float) -> bool:
        r = np.clip(r0 * s, r_min, r_max)
        # wall
        if np.any(r > rb + 1e-12):
            return False
        # overlaps
        req = r[:, None] + r[None, :]
        return bool(np.all(dist + 1e-12 >= req))

    s_lo = 1.0
    for _ in range(34):
        sm = 0.5 * (s_lo + s_hi)
        if feasible(sm):
            s_lo = sm
        else:
            s_hi = sm

    r = np.clip(r0 * s_lo, r_min, r_max)
    r = np.minimum(r, rb)
    return np.clip(r, r_min, r_max)


def _local_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    outer_iters: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    c = _clip_centers_to_square(centers, radii)
    r = np.clip(radii.copy(), r_min, r_max)

    best_score = float(np.sum(r))
    plateau = 0

    for k in range(outer_iters):
        # Repair centers first (cheap)
        c = _relax_centers(c, r, iters=220, step=0.105 if k < 6 else 0.075)
        c = _clip_centers_to_square(c, r)

        # Grow radii via penalized ascent (no crushing projection)
        r2 = _radius_ascent_with_penalty(
            c,
            r,
            r_min,
            r_max,
            iters=380 if k < 6 else 260,
            lr=0.010 if k < 6 else 0.007,
            overlap_w=1.55 if k < 6 else 1.85,
            bound_w=2.25,
        )

        # Fix any overlaps by moving, then (if needed) targeted deflate
        c2 = _relax_centers(c, r2, iters=210, step=0.075)
        c2 = _clip_centers_to_square(c2, r2)
        r3 = _targeted_overlap_deflate(c2, r2, r_min=r_min, iters=60)
        c2 = _clip_centers_to_square(c2, r3)

        # Optional uniform scaling on this profile (often helps late)
        r3 = _uniform_scale_feasible(c2, r3, r_min=r_min, r_max=r_max)
        c2 = _clip_centers_to_square(c2, r3)

        # If still slight violation, relax centers a bit more
        if _total_violation(c2, r3) > 1e-8:
            c2 = _relax_centers(c2, r3, iters=260, step=0.085)
            c2 = _clip_centers_to_square(c2, r3)
            r3 = _targeted_overlap_deflate(c2, r3, r_min=r_min, iters=60)
            c2 = _clip_centers_to_square(c2, r3)

        c, r = c2, np.clip(r3, r_min, r_max)

        score = float(np.sum(r))
        if score > best_score + 1e-10:
            best_score = score
            plateau = 0
        else:
            plateau += 1
            if plateau >= 4:
                break

    return c, r


# ------------------------- Radii generator -------------------------

def _initial_radii(n: int, rng: np.random.Generator, r_min: float, r_max: float, mode: str) -> np.ndarray:
    if mode == "equal":
        return np.full(n, 0.085, dtype=float)
    if mode == "two_tier":
        r = np.full(n, 0.078, dtype=float)
        big_idx = np.array([0, 1, 2, 3, 4, 5], dtype=int)
        r[big_idx] = 0.105
        return np.clip(r, r_min, r_max)
    if mode == "three_tier":
        r = np.full(n, 0.074, dtype=float)
        r[:4] = 0.112
        r[4:10] = 0.092
        return np.clip(r, r_min, r_max)
    if mode == "jitter":
        base = 0.082
        jit = rng.normal(0.0, 0.010, size=n)
        r = base + jit
        return np.clip(r, r_min, r_max)
    if mode == "jitter_hi":
        base = 0.084
        jit = rng.normal(0.0, 0.012, size=n)
        r = base + jit
        return np.clip(r, r_min, r_max)
    return np.full(n, 0.08, dtype=float)


# ------------------------- Main constructor -------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    r_min = 0.004
    r_max = 0.22

    seeds = list(range(18))
    modes = ["equal", "two_tier", "three_tier", "jitter", "jitter_hi"]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = -1.0

    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)

            perm = np.arange(n)
            rng.shuffle(perm)
            order = perm[np.argsort(-r0[perm], kind="mergesort")]

            c1, r1 = _greedy_place(r0, order)

            # Post-greedy: allow additional growth/repair
            c2, r2 = _local_optimize(c1, r1, r_min, r_max, outer_iters=18)

            # Final deterministic cleanup
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)
            c2 = _relax_centers(c2, r2, iters=360, step=0.082)
            c2 = _clip_centers_to_square(c2, r2)
            r2 = _uniform_scale_feasible(c2, r2, r_min=r_min, r_max=r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # If small residual violations remain, fix without global collapse
            if _total_violation(c2, r2) > 1e-8:
                c2 = _relax_centers(c2, r2, iters=420, step=0.09)
                c2 = _clip_centers_to_square(c2, r2)
                r2 = _targeted_overlap_deflate(c2, r2, r_min=r_min, iters=120)
                c2 = _clip_centers_to_square(c2, r2)

            if not _sanity(c2, r2):
                continue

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
