# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Generate radii seeds (decision variables) with bounds; objective maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges,
      circle tangencies (2-circle), plus wall+tangency candidates.
  (3) Local improvement: overlap-relaxation of centers + smooth penalty optimization
      on centers (and optionally radii) with projected feasibility.
  (4) Multi-start with fixed seeds; keep the best.

Key fix vs previous collapse:
  - Remove global min(alpha) deflation that can shrink all radii due to one tight pair.
  - Avoid per-circle cap computed against r_try of all circles (can crush radii globally).
  - Use targeted pairwise backoff only for overlapping neighbors.

No side effects; visualization remains outside this block.
"""

from __future__ import annotations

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
        max_pairs = min(140, placed * (placed - 1) // 2)
        for k in range(1, placed):
            pair_list.append((0, k))
        for k in range(placed - 1):
            pair_list.append((k, k + 1))
        for a in range(min(placed, 14)):
            for b in range(a + 2, min(placed, a + 10)):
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
    for idx in order:
        rt = float(r[idx])
        P = _generate_candidates_for_radius(rt, c, r, placed)
        if P.shape[0] == 0:
            P = np.array([[0.5, 0.5]], dtype=float)

        best_p = None
        best_rad = -1.0
        best_wall_margin = -1e9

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

def _relax_centers(centers: np.ndarray, radii: np.ndarray, iters: int = 240, step: float = 0.10) -> np.ndarray:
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

        # Force proportional to overlap magnitude, normalized per-circle to limit big jumps
        fx = np.sum(ux * ov * m, axis=1)
        fy = np.sum(uy * ov * m, axis=1)
        F = np.stack([fx, fy], axis=1)

        norm = np.linalg.norm(F, axis=1)
        scale = np.ones_like(norm)
        mask = norm > 1e-12
        scale[mask] = 1.0 / norm[mask]
        upd = F * (step * scale[:, None])

        c = c + upd
        c = _clip_centers_to_square(c, r)

    return c


def _targeted_deflate_overlaps(r: np.ndarray, centers: np.ndarray, r_min: float, rate: float = 0.25) -> np.ndarray:
    """Deflate only circles that participate in overlaps; avoids global collapse."""
    r_new = r.copy()
    ov = _overlap_matrix(centers, r_new)
    m = ov > 0.0
    if not np.any(m):
        return r_new

    # For each i, compute a suggested reduction proportional to its worst overlap.
    worst = np.max(np.maximum(ov, 0.0), axis=1)
    # Reduce radii where overlap is present.
    dr = rate * worst
    r_new = np.maximum(r_min, r_new - dr)
    return r_new


def _inflate_radii_incremental(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 260,
    growth: float = 0.0026,
    backoff: float = 0.55,
) -> np.ndarray:
    """Increase radii with boundary cap + targeted pairwise backoff for overlaps.

    This avoids the previous 'min over all j' projection which can crush r_i due
    to one close neighbor; instead grow, then fix only offending overlaps.
    """
    c = centers
    r = radii.copy()

    for _ in range(iters):
        r_prev = r
        r = np.minimum(r + growth, r_max)

        # boundary cap
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r = np.minimum(r, rb)
        r = np.maximum(r, r_min)

        ov = _overlap_matrix(c, r)
        m = ov > 0.0
        if np.any(m):
            # distribute overlap reduction to both circles; sum over neighbors
            red = 0.5 * backoff * np.sum(np.maximum(ov, 0.0) * m, axis=1)
            r = np.maximum(r_min, r - red)

        if float(np.sum(r) - np.sum(r_prev)) < 1e-12 and not np.any(m):
            break

    return r


def _uniform_inflate_feasible(centers: np.ndarray, radii: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    """Binary-search a uniform scale factor s to inflate radii feasibly with fixed centers."""
    c = centers
    r0 = np.clip(radii, r_min, r_max)

    # boundary upper bound
    rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
    s_hi = float(np.min(np.where(r0 > 1e-18, rb / r0, 1.0)))
    s_hi = max(1.0, min(s_hi, 2.0))

    # pairwise upper bound
    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    denom = r0[:, None] + r0[None, :]
    np.fill_diagonal(dist, np.inf)
    np.fill_diagonal(denom, 1.0)
    s_pair = float(np.min(dist / np.maximum(denom, 1e-18)))
    if np.isfinite(s_pair):
        s_hi = min(s_hi, max(1.0, s_pair))

    # If already infeasible, don't inflate.
    if _total_violation(c, r0) > 1e-8:
        return r0

    lo, hi = 1.0, s_hi
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        r_mid = np.clip(r0 * mid, r_min, r_max)
        # check boundary quickly
        if np.any(r_mid - rb > 1e-12):
            hi = mid
            continue
        if _total_violation(c, r_mid) <= 1e-10:
            lo = mid
        else:
            hi = mid

    return np.clip(r0 * lo, r_min, r_max)


def _penalty_objective_and_grad(centers: np.ndarray, radii: np.ndarray, w_overlap: float, w_wall: float) -> tuple[float, np.ndarray]:
    """Smooth penalty objective for center optimization.

    E = w_overlap * sum_{i<j} relu(req - dist)^2 + w_wall * sum_i wall_violation^2
    Returns (E, grad_centers).
    """
    c = centers
    r = radii
    n = len(r)

    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    req = r[:, None] + r[None, :]
    ov = req - dist
    np.fill_diagonal(ov, 0.0)

    pos = np.maximum(ov, 0.0)
    # objective overlap part, count each pair once
    E_ov = 0.5 * w_overlap * float(np.sum(pos * pos))

    # grad overlap: d/dc_i sum_j relu(ov_ij)^2 = sum_j 2*relu(ov_ij)*d(ov_ij)/dc_i
    # ov_ij = req - dist_ij ; d(-dist)/dc_i = -(c_i-c_j)/dist = -dx/dist, -dy/dist
    invd = 1.0 / dist
    invd[~np.isfinite(invd)] = 0.0
    gx = -2.0 * w_overlap * np.sum(pos * dx * invd, axis=1)
    gy = -2.0 * w_overlap * np.sum(pos * dy * invd, axis=1)
    grad = np.stack([gx, gy], axis=1)

    # wall penalties (soft quadratic)
    x, y = c[:, 0], c[:, 1]
    vL = np.maximum(r - x, 0.0)
    vR = np.maximum(x + r - 1.0, 0.0)
    vB = np.maximum(r - y, 0.0)
    vT = np.maximum(y + r - 1.0, 0.0)
    E_wall = w_wall * float(np.sum(vL * vL + vR * vR + vB * vB + vT * vT))

    # grad walls
    grad[:, 0] += w_wall * (-2.0 * vL + 2.0 * vR)
    grad[:, 1] += w_wall * (-2.0 * vB + 2.0 * vT)

    return E_ov + E_wall, grad


def _optimize_centers_penalty(
    centers: np.ndarray,
    radii: np.ndarray,
    iters: int = 220,
    step: float = 0.035,
    w_overlap: float = 22.0,
    w_wall: float = 18.0,
) -> np.ndarray:
    """Projected gradient descent on smooth penalty objective."""
    c = centers.copy()
    r = radii

    prevE = None
    plateau = 0
    for _ in range(iters):
        E, g = _penalty_objective_and_grad(c, r, w_overlap=w_overlap, w_wall=w_wall)
        if prevE is not None and abs(prevE - E) < 1e-12:
            plateau += 1
            if plateau >= 25:
                break
        else:
            plateau = 0
        prevE = E

        # normalized step to be stable
        gn = np.linalg.norm(g, axis=1)
        scale = np.ones_like(gn)
        m = gn > 1e-12
        scale[m] = 1.0 / gn[m]
        c = c - step * (g * scale[:, None])
        c = _clip_centers_to_square(c, r)

    return c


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
    best_c, best_r = c.copy(), r.copy()
    plateau = 0

    for k in range(outer_iters):
        # phase 1: cheap overlap resolution
        c = _relax_centers(c, r, iters=220, step=0.10 if k < 6 else 0.075)

        # phase 2: smooth penalty polish
        c = _optimize_centers_penalty(
            c,
            r,
            iters=200 if k < 8 else 140,
            step=0.040 if k < 6 else 0.030,
            w_overlap=24.0,
            w_wall=16.0,
        )

        # phase 3: inflate radii with targeted overlap backoff
        r = _inflate_radii_incremental(c, r, r_min, r_max, iters=260, growth=0.0028 if k < 6 else 0.0020)
        c = _clip_centers_to_square(c, r)

        # If overlaps persist, fix centers and gently deflate only offenders
        viol = _total_violation(c, r)
        if viol > 1e-8:
            c = _relax_centers(c, r, iters=320, step=0.085)
            c = _clip_centers_to_square(c, r)
            if _total_violation(c, r) > 1e-8:
                r = _targeted_deflate_overlaps(r, c, r_min=r_min, rate=0.28)
                c = _clip_centers_to_square(c, r)

        score = float(np.sum(r))
        if score > best_score + 1e-10 and _total_violation(c, r) <= 5e-8:
            best_score = score
            best_c, best_r = c.copy(), r.copy()
            plateau = 0
        else:
            plateau += 1
            if plateau >= 5:
                break

    c, r = best_c, best_r

    # final: uniform inflate with feasibility check (no global deflation)
    if _total_violation(c, r) <= 1e-9:
        r = _uniform_inflate_feasible(c, r, r_min, r_max)
        c = _clip_centers_to_square(c, r)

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

    # Deterministic multi-start; modest budget
    seeds = list(range(16))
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

            # allow some early center repair before deeper optimize
            c1 = _relax_centers(c1, r1, iters=260, step=0.10)
            c1 = _clip_centers_to_square(c1, r1)

            c2, r2 = _local_optimize(c1, r1, r_min, r_max, outer_iters=18)

            # Sanity checks
            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final feasibility touch-up without global shrink
            if _total_violation(c2, r2) > 1e-8:
                c2 = _relax_centers(c2, r2, iters=420, step=0.085)
                c2 = _clip_centers_to_square(c2, r2)
                if _total_violation(c2, r2) > 1e-8:
                    r2 = _targeted_deflate_overlaps(r2, c2, r_min=r_min, rate=0.22)
                    c2 = _clip_centers_to_square(c2, r2)

            # Prefer feasible (or near-feasible) higher sums
            score = float(np.sum(r2))
            viol = _total_violation(c2, r2)
            # soft feasibility preference
            merit = score - 10.0 * viol
            best_merit = best_score - 10.0 * _total_violation(best_c, best_r)
            if merit > best_merit + 1e-12:
                best_score = score
                best_c, best_r = c2.copy(), r2.copy()

    # Ensure final shapes and consistency
    best_r = np.clip(best_r, r_min, r_max)
    best_c = _clip_centers_to_square(best_c, best_r)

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
