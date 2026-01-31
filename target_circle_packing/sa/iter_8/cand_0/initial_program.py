# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Radii seeds (decision variables) with bounds; objective maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges,
      circle tangencies (2-circle), plus wall+tangency candidates.
  (3) Local improvement: alternate overlap-relaxation of centers and projected
      radius inflation; final uniform-inflate sweep.
  (4) Multi-start with fixed seeds; keep best.

Enhancements vs prior iteration:
  - Richer candidates when density increases: circle-circle-wall and 3-circle
    tangency candidates for fixed r.
  - Candidate scoring includes local "gap equalization" vs nearest neighbors.
  - Adaptive per-circle growth based on clearance; full pairwise cap late.
  - Plateau-triggered tiny jitter (<=0.002) rather than frequent jitter.
  - Final deterministic snap-to-tangency pass (walls and circle contacts).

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


def _max_radius_at_point(p: np.ndarray, centers: np.ndarray, radii: np.ndarray, placed_idx: np.ndarray) -> float:
    """Max feasible radius at p given existing circles indices placed_idx."""
    x, y = float(p[0]), float(p[1])
    rb = min(x, 1.0 - x, y, 1.0 - y)
    if placed_idx.size == 0:
        return rb
    C = centers[placed_idx]
    R = radii[placed_idx]
    d = np.linalg.norm(C - p[None, :], axis=1)
    ro = float(np.min(d - R))
    return min(rb, ro)


def _min_wall_slack(p: np.ndarray, r: float) -> float:
    return float(min(p[0] - r, 1.0 - r - p[0], p[1] - r, 1.0 - r - p[1]))


def _local_gap_score(p: np.ndarray, r: float, centers: np.ndarray, radii: np.ndarray, placed_idx: np.ndarray) -> float:
    """Heuristic: prefer positions with similar clearances to nearest neighbors."""
    if placed_idx.size == 0:
        # prefer interior
        return _min_wall_slack(p, r)
    C = centers[placed_idx]
    R = radii[placed_idx]
    d = np.linalg.norm(C - p[None, :], axis=1)
    gaps = d - (R + r)
    if gaps.size == 0:
        return _min_wall_slack(p, r)
    k = min(6, gaps.size)
    nn = np.partition(gaps, k - 1)[:k]
    # larger minimum gap and lower variance preferred
    min_gap = float(np.min(nn))
    var_gap = float(np.var(nn))
    wall = _min_wall_slack(p, r)
    return 1.15 * min_gap - 0.35 * var_gap + 0.15 * wall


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


def _circle_circle_wall_candidates(
    c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, r: float
) -> list[np.ndarray]:
    """Candidates tangent to circles 1&2 and to one wall.

    For each wall, solve circle-circle intersection with x=const or y=const.
    """
    out: list[np.ndarray] = []
    R1 = r1 + r
    R2 = r2 + r
    c1x, c1y = float(c1[0]), float(c1[1])
    c2x, c2y = float(c2[0]), float(c2[1])

    def add_solutions_x(x: float):
        # (x-c1x)^2 + (y-c1y)^2 = R1^2
        # (x-c2x)^2 + (y-c2y)^2 = R2^2
        a1 = x - c1x
        a2 = x - c2x
        # derive y from subtracting equations: (y-c1y)^2 - (y-c2y)^2 = R1^2 - R2^2 - a1^2 + a2^2
        # => 2y(c2y-c1y) + (c1y^2 - c2y^2) = rhs
        den = 2.0 * (c2y - c1y)
        rhs = R1 * R1 - R2 * R2 - a1 * a1 + a2 * a2
        if abs(den) <= 1e-12:
            return
        y = (rhs - (c1y * c1y - c2y * c2y)) / den
        # check both equations with tolerance
        if (a1 * a1 + (y - c1y) * (y - c1y) <= (R1 * R1) * (1.0 + 5e-10) + 1e-12) and (
            a2 * a2 + (y - c2y) * (y - c2y) <= (R2 * R2) * (1.0 + 5e-10) + 1e-12
        ):
            out.append(np.array([x, y], dtype=float))

    def add_solutions_y(y: float):
        den = 2.0 * (c2x - c1x)
        rhs = R1 * R1 - R2 * R2 - (y - c1y) * (y - c1y) + (y - c2y) * (y - c2y)
        if abs(den) <= 1e-12:
            return
        x = (rhs - (c1x * c1x - c2x * c2x)) / den
        if ((x - c1x) * (x - c1x) + (y - c1y) * (y - c1y) <= (R1 * R1) * (1.0 + 5e-10) + 1e-12) and (
            (x - c2x) * (x - c2x) + (y - c2y) * (y - c2y) <= (R2 * R2) * (1.0 + 5e-10) + 1e-12
        ):
            out.append(np.array([x, y], dtype=float))

    add_solutions_x(r)
    add_solutions_x(1.0 - r)
    add_solutions_y(r)
    add_solutions_y(1.0 - r)
    return out


def _triple_tangent_candidates_fixed_r(
    c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, c3: np.ndarray, r3: float, r: float
) -> list[np.ndarray]:
    """Candidates tangent to three circles with fixed r.

    Solve intersection of circles centered at c1/c2 with radii (r1+r)/(r2+r),
    then filter by tangency to circle 3.
    """
    R1 = r1 + r
    R2 = r2 + r
    R3 = r3 + r
    d = c2 - c1
    dist = float(np.hypot(d[0], d[1]))
    if dist <= 1e-12:
        return []
    # circle-circle intersection
    a = (R1 * R1 - R2 * R2 + dist * dist) / (2.0 * dist)
    h2 = R1 * R1 - a * a
    if h2 < -1e-12:
        return []
    h = float(np.sqrt(max(h2, 0.0)))
    ex = d / dist
    p = c1 + a * ex
    ey = np.array([-ex[1], ex[0]])
    cand = [p + h * ey, p - h * ey] if h > 1e-14 else [p]
    out: list[np.ndarray] = []
    for q in cand:
        if abs(float(np.hypot(q[0] - c3[0], q[1] - c3[1])) - R3) <= 5e-6:
            out.append(q)
    return out


def _generate_candidates_for_radius(r: float, centers: np.ndarray, radii: np.ndarray, placed_idx: np.ndarray) -> np.ndarray:
    pts: list[np.ndarray] = []

    # Boundary/grid candidates
    for x, y in _circle_line_candidates(r, grid_k=7):
        pts.append(np.array([x, y], dtype=float))

    placed = int(placed_idx.size)
    if placed > 0:
        # Quick offsets around existing circles
        offs = np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]],
            dtype=float,
        )
        offs /= np.linalg.norm(offs, axis=1, keepdims=True)
        for j in placed_idx:
            cj = centers[j]
            dj = radii[j] + r
            for v in offs:
                pts.append(cj + dj * v)

        # Wall + circle tangency candidates
        for j in placed_idx:
            for p in _wall_circle_tangency_candidates(centers[j], float(radii[j]), r):
                pts.append(p)

    # Tangency to two circles
    if placed >= 2:
        idx = placed_idx
        # take a limited number of pairs: nearest-in-index and some early circles
        pairs: list[tuple[int, int]] = []
        for t in range(1, placed):
            pairs.append((int(idx[0]), int(idx[t])))
        for t in range(placed - 1):
            pairs.append((int(idx[t]), int(idx[t + 1])))
        # extra pairs among first ~12 placed
        m = min(12, placed)
        for a in range(m):
            for b in range(a + 2, min(m, a + 9)):
                pairs.append((int(idx[a]), int(idx[b])))
        seen = set()
        uniq = []
        for a, b in pairs:
            if a > b:
                a, b = b, a
            if (a, b) not in seen:
                seen.add((a, b))
                uniq.append((a, b))
            if len(uniq) >= 140:
                break
        for a, b in uniq:
            for p in _tangent_candidates_to_two(centers[a], float(radii[a]), centers[b], float(radii[b]), r):
                pts.append(p)

    # Denser-stage enrichment
    if placed >= 10:
        idx = placed_idx
        m = min(14, placed)
        # circle-circle-wall candidates for some pairs
        for a in range(m):
            for b in range(a + 1, min(m, a + 6)):
                i = int(idx[a])
                j = int(idx[b])
                pts.extend(_circle_circle_wall_candidates(centers[i], float(radii[i]), centers[j], float(radii[j]), r))

    if placed >= 12:
        idx = placed_idx
        m = min(12, placed)
        # triple tangency candidates among a small subset
        for a in range(m):
            for b in range(a + 1, min(m, a + 5)):
                for c_ in range(b + 1, min(m, b + 4)):
                    i = int(idx[a])
                    j = int(idx[b])
                    k = int(idx[c_])
                    pts.extend(
                        _triple_tangent_candidates_fixed_r(
                            centers[i], float(radii[i]), centers[j], float(radii[j]), centers[k], float(radii[k]), r
                        )
                    )

    if not pts:
        return np.empty((0, 2), dtype=float)

    P = np.vstack(pts)
    # clip to the feasible box for this r (keeps candidates repairable)
    P[:, 0] = np.clip(P[:, 0], r, 1.0 - r)
    P[:, 1] = np.clip(P[:, 1], r, 1.0 - r)

    Pr = np.round(P, 10)
    _, idxu = np.unique(Pr, axis=0, return_index=True)
    return P[np.sort(idxu)]


# ------------------------- Greedy constructive placement -------------------------

def _greedy_place(radii: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place circles in given order; radii are targets but may be reduced."""
    n = len(radii)
    c = np.zeros((n, 2), dtype=float)
    r = radii.copy()

    placed_idx: list[int] = []

    for idx in order:
        rt = float(r[idx])
        pi = np.array(placed_idx, dtype=int)
        P = _generate_candidates_for_radius(rt, c, r, pi)
        if P.shape[0] == 0:
            P = np.array([[0.5, 0.5]], dtype=float)

        best_p = None
        best_rad = -1.0
        best_score = -1e30

        # score uses achievable radius at p and local packing potential
        for p in P:
            rr = _max_radius_at_point(p, c, r, pi)
            # primary maximize radius; secondary maximize gap equalization
            score = 1.0 * rr + 0.035 * _local_gap_score(p, min(rt, rr), c, r, pi)
            # gentle interior preference to avoid pinning too early
            score += 0.002 * _min_wall_slack(p, min(rt, rr))

            if (rr > best_rad + 1e-14) or (abs(rr - best_rad) <= 1e-14 and score > best_score):
                best_rad = rr
                best_score = score
                best_p = p

        if best_p is None:
            best_p = np.array([0.5, 0.5], dtype=float)
            best_rad = _max_radius_at_point(best_p, c, r, pi)

        r_use = float(np.clip(min(rt, best_rad), 0.0, 0.5))
        c[idx] = best_p
        r[idx] = r_use
        placed_idx.append(int(idx))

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


def _clearance_per_circle(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Compute per-circle clearance to constraints at fixed centers."""
    c = centers
    r = radii
    rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
    wall_clear = rb - r

    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    np.fill_diagonal(dist, np.inf)
    gap = dist - (r[:, None] + r[None, :])
    nn_gap = np.min(gap, axis=1)
    return np.minimum(wall_clear, nn_gap)


def _inflate_radii_with_projection(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 220,
    base_growth: float = 0.0025,
    full_pairwise_every: int = 1,
) -> np.ndarray:
    """Increase radii, projecting back to feasibility by capping by boundaries and neighbors.

    Uses adaptive per-circle growth: circles with more clearance grow more.
    """
    c = centers
    r = radii.copy()

    for t in range(iters):
        clr = _clearance_per_circle(c, r)
        # normalize clearance to [0,1] robustly
        s = float(np.clip(np.percentile(clr, 80), 1e-6, 1.0))
        g = base_growth * np.clip((clr / s), 0.15, 1.8)
        r_try = np.minimum(r + g, r_max)

        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        # cap by neighbors; late-stage do full pairwise; early stage same
        if full_pairwise_every <= 1 or (t % full_pairwise_every == 0):
            dx, dy, d2 = _pairwise_deltas(c)
            dist = np.sqrt(np.maximum(d2, 1e-18))
            np.fill_diagonal(dist, np.inf)
            cap = np.min(dist - r_try[None, :], axis=1)
        else:
            # lightweight fallback (still deterministic): consider k nearest by distance
            dx, dy, d2 = _pairwise_deltas(c)
            dist = np.sqrt(np.maximum(d2, 1e-18))
            np.fill_diagonal(dist, np.inf)
            k = min(8, len(r) - 1)
            nn = np.argpartition(dist, k, axis=1)[:, :k]
            cap = np.full(len(r), np.inf, dtype=float)
            for i in range(len(r)):
                cap[i] = float(np.min(dist[i, nn[i]] - r_try[nn[i]]))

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

    eps = 0.01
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


def _tiny_jitter(centers: np.ndarray, radii: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    c = centers.copy()
    j = rng.normal(0.0, amp, size=c.shape)
    c += j
    return _clip_centers_to_square(c, radii)


def _snap_to_tangency(centers: np.ndarray, radii: np.ndarray, eps: float = 7e-4) -> np.ndarray:
    """Deterministically project near-tangent circles to exact tangency for walls and near contacts."""
    c = centers.copy()
    r = radii

    # snap to walls if close
    x = c[:, 0]
    y = c[:, 1]
    left = x - r
    right = 1.0 - r - x
    bot = y - r
    top = 1.0 - r - y

    m = left < eps
    c[m, 0] = r[m]
    m = right < eps
    c[m, 0] = 1.0 - r[m]
    m = bot < eps
    c[m, 1] = r[m]
    m = top < eps
    c[m, 1] = 1.0 - r[m]

    # snap to circle tangency (one-step): for pairs within eps, move i along direction to satisfy exact distance
    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    req = r[:, None] + r[None, :]
    gap = dist - req
    np.fill_diagonal(gap, np.inf)

    # for each circle i, adjust against its closest neighbor if nearly tight
    j = np.argmin(gap, axis=1)
    gmin = gap[np.arange(len(r)), j]
    close = np.abs(gmin) < eps
    for i in np.where(close)[0]:
        k = int(j[i])
        v = c[i] - c[k]
        d = float(np.hypot(v[0], v[1]))
        if d <= 1e-12:
            continue
        target = float(req[i, k])
        # move i to sit exactly at target distance from k
        c[i] = c[k] + v * (target / d)

    c = _clip_centers_to_square(c, r)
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
        c = _relax_centers(c, r, iters=220, step=0.10 if k < 6 else 0.07)

        # near end, do full pairwise cap every iteration
        full_every = 1 if k >= outer_iters - 5 else 2
        base_g = 0.0030 if k < 6 else (0.0021 if k < 11 else 0.0015)
        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=240, base_growth=base_g, full_pairwise_every=full_every)

        c2 = _relax_centers(c, r2, iters=150, step=0.06)
        c2 = _clip_centers_to_square(c2, r2)

        if _total_violation(c2, r2) > 1e-9:
            c2 = _relax_centers(c2, r2, iters=360, step=0.09)
            c2 = _clip_centers_to_square(c2, r2)

        # periodic snap to help uniform inflation
        if k in (5, 9, 12):
            c2 = _snap_to_tangency(c2, r2, eps=7e-4)
            c2 = _relax_centers(c2, r2, iters=120, step=0.06)
            c2 = _clip_centers_to_square(c2, r2)

        c, r = c2, r2

        score = float(np.sum(r))
        if score > best_score + 1e-10:
            best_score = score
            plateau = 0
        else:
            plateau += 1

            # plateau-triggered tiny jitter (rare, small)
            if plateau in (4, 7) and k < outer_iters - 3:
                c = _tiny_jitter(c, r, rng, amp=0.0015)
                c = _relax_centers(c, r, iters=120, step=0.06)
                c = _clip_centers_to_square(c, r)

            if plateau >= 9:
                break

    # final snap + inflate
    c = _snap_to_tangency(c, r, eps=7e-4)
    c = _relax_centers(c, r, iters=220, step=0.07)
    c = _clip_centers_to_square(c, r)
    r = _uniform_inflate_then_project(c, r, r_min, r_max)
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

    # modestly wider deterministic multi-start (runtime-conscious)
    seeds = list(range(24))
    modes = ["equal", "two_tier", "three_tier", "jitter", "jitter_hi"]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = -1.0

    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)

            # Mild deterministic permutation to diversify tie cases
            perm = np.arange(n)
            rng.shuffle(perm)
            order = perm[np.argsort(-r0[perm], kind="mergesort")]

            c1, r1 = _greedy_place(r0, order)
            c2, r2 = _local_optimize(c1, r1, r_min, r_max, rng=rng, outer_iters=18)

            # Sanity checks
            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final relax + uniform inflate + snap
            c2 = _relax_centers(c2, r2, iters=320, step=0.08)
            c2 = _clip_centers_to_square(c2, r2)
            c2 = _snap_to_tangency(c2, r2, eps=6e-4)
            c2 = _relax_centers(c2, r2, iters=160, step=0.06)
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
                alpha = min(1.0, max(0.0, alpha * 0.9997))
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
