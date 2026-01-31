# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Radii seeds (decision variables) with bounds; objective maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges,
      circle tangencies (2-circle), plus wall+tangency candidates.
  (3) Local improvement: overlap-relaxation of centers + projected radius
      inflation + light wall repulsion; occasional deterministic jitter and
      swap moves to escape deadlocks.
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


def _feasible_point_for_radius(p: np.ndarray, r: float) -> bool:
    return (r <= p[0] <= 1.0 - r) and (r <= p[1] <= 1.0 - r)


def _k_nearest_indices(p: np.ndarray, centers: np.ndarray, placed: int, k: int = 6) -> np.ndarray:
    if placed <= 0:
        return np.empty((0,), dtype=int)
    d2 = np.sum((centers[:placed] - p[None, :]) ** 2, axis=1)
    if placed <= k:
        return np.argsort(d2)
    # argpartition for speed
    idx = np.argpartition(d2, kth=k - 1)[:k]
    return idx[np.argsort(d2[idx])]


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


def _tangent_candidates_to_three(
    c1: np.ndarray,
    r1: float,
    c2: np.ndarray,
    r2: float,
    c3: np.ndarray,
    r3: float,
    r: float,
) -> list[np.ndarray]:
    """Candidates tangent to three existing circles via circle-circle intersection.

    Solve for point p such that |p-c1|=r1+r and |p-c2|=r2+r, then filter by |p-c3|≈r3+r.
    """
    R1 = r1 + r
    R2 = r2 + r
    d = c2 - c1
    dist = float(np.hypot(d[0], d[1]))
    if dist <= 1e-12:
        return []
    a = (R1 * R1 - R2 * R2 + dist * dist) / (2.0 * dist)
    h2 = R1 * R1 - a * a
    if h2 < -1e-12:
        return []
    h = float(np.sqrt(max(h2, 0.0)))
    ex = d / dist
    p0 = c1 + a * ex
    ey = np.array([-ex[1], ex[0]])
    cand = [p0 + h * ey]
    if h > 1e-14:
        cand.append(p0 - h * ey)

    out: list[np.ndarray] = []
    R3 = r3 + r
    for p in cand:
        if abs(float(np.hypot(p[0] - c3[0], p[1] - c3[1])) - R3) <= 2e-3:
            out.append(p)
    return out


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


def _generate_candidates_for_radius(
    r: float,
    centers: np.ndarray,
    radii: np.ndarray,
    placed: int,
    rng: np.random.Generator,
) -> np.ndarray:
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
        pair_list: list[tuple[int, int]] = []
        max_pairs = min(140, placed * (placed - 1) // 2)

        # Prefer close pairs (approx) by sampling a few anchors
        anchors = list(range(min(placed, 10)))
        for a in anchors:
            # nearest neighbors to a
            d2 = np.sum((centers[:placed] - centers[a][None, :]) ** 2, axis=1)
            nn = np.argsort(d2)[: min(placed, 8)]
            for b in nn:
                if a != int(b):
                    pair_list.append((a, int(b)))

        # plus some consecutive/structure pairs
        for k in range(1, placed):
            pair_list.append((0, k))
        for k in range(placed - 1):
            pair_list.append((k, k + 1))

        seen = set()
        uniq = []
        for a, b in pair_list:
            if a == b:
                continue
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

    # Limited 3-circle tangency candidates (small but helpful diversity)
    if placed >= 3:
        # pick a few small triangles among nearest neighborhoods
        tri_budget = 20
        for _ in range(tri_budget):
            a = int(rng.integers(0, placed))
            # choose b,c among nearest to a
            d2 = np.sum((centers[:placed] - centers[a][None, :]) ** 2, axis=1)
            nn = np.argsort(d2)[: min(placed, 7)]
            if len(nn) < 3:
                continue
            b = int(nn[int(rng.integers(1, len(nn)))])
            c = int(nn[int(rng.integers(1, len(nn)))])
            if len({a, b, c}) < 3:
                continue
            for p in _tangent_candidates_to_three(
                centers[a], float(radii[a]),
                centers[b], float(radii[b]),
                centers[c], float(radii[c]),
                r,
            ):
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

def _candidate_score(
    p: np.ndarray,
    rt: float,
    centers: np.ndarray,
    radii: np.ndarray,
    placed: int,
    knn: int = 6,
) -> tuple[float, float, float]:
    """Score candidate point for placing circle of target radius rt.

    Primary: achievable radius at p.
    Secondary: lookahead clearance (sum of positive slack to neighbors/walls).
    Tertiary: wall margin (prefer interior unless needed).
    """
    rr = _max_radius_at_point(p, centers, radii, placed)
    ruse = min(rt, rr)
    # wall slack for this ruse
    wall_slack = min(p[0] - ruse, 1.0 - ruse - p[0], p[1] - ruse, 1.0 - ruse - p[1])

    if placed <= 0:
        return rr, wall_slack, wall_slack

    nn = _k_nearest_indices(p, centers, placed, k=knn)
    d = np.linalg.norm(centers[nn] - p[None, :], axis=1)
    slack = d - (radii[nn] + ruse)
    lookahead = float(np.sum(np.maximum(slack, 0.0))) - 2.5 * float(np.sum(np.maximum(-slack, 0.0)))

    return rr, lookahead, wall_slack


def _greedy_place(radii: np.ndarray, order: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Place circles in given order; radii are targets but may be reduced."""
    n = len(radii)
    c = np.zeros((n, 2), dtype=float)
    r = radii.copy()

    placed = 0
    for idx in order:
        rt = float(r[idx])
        P = _generate_candidates_for_radius(rt, c, r, placed, rng)
        if P.shape[0] == 0:
            P = np.array([[0.5, 0.5]], dtype=float)

        best_p = None
        best_tuple = (-1.0, -1e30, -1e30)

        for p in P:
            t = _candidate_score(p, rt, c, r, placed, knn=6)
            if t > best_tuple:
                best_tuple = t
                best_p = p

        if best_p is None:
            best_p = np.array([0.5, 0.5], dtype=float)
            best_rad = _max_radius_at_point(best_p, c, r, placed)
        else:
            best_rad = best_tuple[0]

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
    wall_repulse: float = 0.015,
) -> np.ndarray:
    """Iteratively push overlapping circles apart and clip to square.

    Adds mild wall repulsion to reduce corner/edge slack unless tangent.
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
        any_ov = bool(np.any(m))

        ux = dx / dist
        uy = dy / dist
        ux[~np.isfinite(ux)] = 0.0
        uy[~np.isfinite(uy)] = 0.0

        fx = np.sum(ux * ov * m, axis=1)
        fy = np.sum(uy * ov * m, axis=1)
        F = np.stack([fx, fy], axis=1)

        # Wall repulsion (push away from walls unless close to opposite wall)
        if wall_repulse > 0.0:
            # distances from walls for centers (ignoring radius); repulsion grows as distance shrinks
            dl = np.maximum(c[:, 0] - r, 1e-6)
            dr = np.maximum(1.0 - r - c[:, 0], 1e-6)
            db = np.maximum(c[:, 1] - r, 1e-6)
            dt = np.maximum(1.0 - r - c[:, 1], 1e-6)
            # prefer interior: repulse magnitude ~ 1/d^2
            wx = (1.0 / (dl * dl) - 1.0 / (dr * dr))
            wy = (1.0 / (db * db) - 1.0 / (dt * dt))
            F[:, 0] += wall_repulse * wx
            F[:, 1] += wall_repulse * wy

        if not any_ov and wall_repulse <= 0.0:
            break

        norm = np.linalg.norm(F, axis=1)
        if float(np.max(norm)) < 1e-10:
            break
        scale = np.zeros_like(norm)
        mask = norm > 1e-12
        scale[mask] = 1.0 / norm[mask]
        upd = F * (step * scale[:, None])

        c = c + upd
        c = _clip_centers_to_square(c, r)

        if not any_ov and wall_repulse > 0.0:
            # if overlap-free, a few iterations are enough
            if _ > 20:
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


def _swap_similar_radii_positions(
    centers: np.ndarray,
    radii: np.ndarray,
    rng: np.random.Generator,
    attempts: int = 10,
    rel_thresh: float = 0.12,
) -> np.ndarray:
    """Try swapping centers of similarly-sized circles if it reduces violation."""
    c = centers.copy()
    r = radii
    base_v = _total_violation(c, r)
    n = len(r)

    for _ in range(attempts):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n - 1))
        if j >= i:
            j += 1
        if abs(r[i] - r[j]) > rel_thresh * max(r[i], r[j], 1e-9):
            continue
        c2 = c.copy()
        c2[i], c2[j] = c2[j].copy(), c2[i].copy()
        c2 = _clip_centers_to_square(c2, r)
        v2 = _total_violation(c2, r)
        if v2 <= base_v + 1e-12:
            c = c2
            base_v = v2
    return c


def _local_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    rng: np.random.Generator,
    outer_iters: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    c = _clip_centers_to_square(centers, radii)
    r = radii.copy()

    best_score = float(np.sum(r))
    plateau = 0

    for k in range(outer_iters):
        # escape symmetric deadlocks deterministically
        if k in (4, 9):
            jit = (rng.normal(0.0, 1.0, size=c.shape) * 0.0025).astype(float)
            c = _clip_centers_to_square(c + jit, r)
            c = _swap_similar_radii_positions(c, r, rng, attempts=12)

        c = _relax_centers(c, r, iters=220, step=0.10 if k < 7 else 0.075, wall_repulse=0.020)
        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=300, growth=0.0032 if k < 7 else 0.0020)
        c2 = _relax_centers(c, r2, iters=160, step=0.06, wall_repulse=0.014)
        c2 = _clip_centers_to_square(c2, r2)

        if _total_violation(c2, r2) > 1e-9:
            c2 = _relax_centers(c2, r2, iters=360, step=0.085, wall_repulse=0.008)
            c2 = _clip_centers_to_square(c2, r2)

        c, r = c2, r2

        score = float(np.sum(r))
        if score > best_score + 1e-10:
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
    i = np.arange(n, dtype=float)
    t = 1.0 - i / max(n - 1, 1)
    r = a * np.power(np.clip(t, 0.0, 1.0), p) + b
    return np.clip(r, r_min, r_max)


def _mix_large_medium_fillers(n: int, r_min: float, r_max: float, big: float, med: float, small: float) -> np.ndarray:
    r = np.empty(n, dtype=float)
    # 4 big, 10 medium, rest small
    nb, nm = 4, 10
    r[:nb] = big
    r[nb : nb + nm] = med
    r[nb + nm :] = small
    return np.clip(r, r_min, r_max)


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
    if mode == "ramp1":
        return _ramp_radii(n, r_min, r_max, a=0.14, b=0.03, p=2.1)
    if mode == "ramp2":
        return _ramp_radii(n, r_min, r_max, a=0.155, b=0.022, p=2.6)
    if mode == "ramp3":
        return _ramp_radii(n, r_min, r_max, a=0.165, b=0.018, p=3.0)
    if mode == "few_big_fillers":
        return _mix_large_medium_fillers(n, r_min, r_max, big=0.155, med=0.092, small=0.040)
    if mode == "few_big_fillers2":
        return _mix_large_medium_fillers(n, r_min, r_max, big=0.165, med=0.088, small=0.036)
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

    # Deterministic multi-start (moderate count; early stopping inside)
    seeds = list(range(24))
    modes = [
        "ramp1",
        "ramp2",
        "ramp3",
        "few_big_fillers",
        "few_big_fillers2",
        "three_tier",
        "two_tier",
        "jitter",
    ]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = -1.0

    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)

            # Always place largest-first; only shuffle within equal-radius bins
            # by applying a stable sort and using a deterministic tie-break.
            tie = rng.random(n) * 1e-6
            order = np.argsort(-(r0 + tie), kind="mergesort")

            c1, r1 = _greedy_place(r0, order, rng)
            c2, r2 = _local_optimize(c1, r1, r_min, r_max, rng, outer_iters=18)

            # Sanity checks
            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final relax + uniform inflate
            c2 = _relax_centers(c2, r2, iters=360, step=0.078, wall_repulse=0.010)
            c2 = _clip_centers_to_square(c2, r2)
            r2 = _uniform_inflate_then_project(c2, r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # If residual overlap, apply tiny deflation factor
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
