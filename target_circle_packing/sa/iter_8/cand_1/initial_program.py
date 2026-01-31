# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Radii seeds (decision variables) with bounds; objective maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges,
      circle tangencies (2-circle), plus wall+tangency candidates.
  (3) Local improvement: alternate overlap-relaxation of centers and projected
      radius inflation; final uniform-inflate sweep.
  (4) Multi-start with fixed seeds; keep best.

Enhancements (iteration 8):
  - Richer candidates in dense stage (>=10 placed): circle-circle-wall and
    circle-circle-circle tangency candidates (fixed r).
  - Candidate scoring balances feasible radius and local gap equalization.
  - Adaptive per-circle inflation based on clearance; full pairwise capping.
  - Plateau-aware tiny jitter (rare, amp<=0.002) and boundary snap pass.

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


def _point_local_gap_stats(p: np.ndarray, centers: np.ndarray, radii: np.ndarray, placed: int, k: int = 6) -> tuple[float, float]:
    """Return (mean_gap, std_gap) of gaps to nearest k placed circles."""
    if placed <= 0:
        return 1.0, 0.0
    d = np.linalg.norm(centers[:placed] - p[None, :], axis=1) - radii[:placed]
    if d.size == 0:
        return 1.0, 0.0
    kk = min(k, d.size)
    idx = np.argpartition(d, kk - 1)[:kk]
    g = d[idx]
    return float(np.mean(g)), float(np.std(g))


def _wall_clearance(p: np.ndarray, r: float) -> float:
    return float(min(p[0] - r, 1.0 - r - p[0], p[1] - r, 1.0 - r - p[1]))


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
    """Centers of circle radius r tangent externally to circles (c1,r1),(c2,r2)."""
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


def _circle_circle_wall_candidates(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, r: float) -> list[np.ndarray]:
    """Candidates tangent to two circles and one wall (x=r, x=1-r, y=r, y=1-r)."""
    R1 = r1 + r
    R2 = r2 + r
    out: list[np.ndarray] = []

    # x = r and x = 1-r => solve for y where distance to c1 and c2 match.
    for x in (r, 1.0 - r):
        x = float(x)
        dx1 = x - float(c1[0])
        dx2 = x - float(c2[0])
        t1 = R1 * R1 - dx1 * dx1
        t2 = R2 * R2 - dx2 * dx2
        if t1 < -1e-12 or t2 < -1e-12:
            continue
        y1a = float(c1[1]) + float(np.sqrt(max(t1, 0.0)))
        y1b = float(c1[1]) - float(np.sqrt(max(t1, 0.0)))
        y2a = float(c2[1]) + float(np.sqrt(max(t2, 0.0)))
        y2b = float(c2[1]) - float(np.sqrt(max(t2, 0.0)))
        # Pair roots with closest y.
        for y1 in (y1a, y1b):
            y2 = y2a if abs(y1 - y2a) < abs(y1 - y2b) else y2b
            if abs(y1 - y2) <= 2e-6:
                out.append(np.array([x, 0.5 * (y1 + y2)], dtype=float))

    for y in (r, 1.0 - r):
        y = float(y)
        dy1 = y - float(c1[1])
        dy2 = y - float(c2[1])
        t1 = R1 * R1 - dy1 * dy1
        t2 = R2 * R2 - dy2 * dy2
        if t1 < -1e-12 or t2 < -1e-12:
            continue
        x1a = float(c1[0]) + float(np.sqrt(max(t1, 0.0)))
        x1b = float(c1[0]) - float(np.sqrt(max(t1, 0.0)))
        x2a = float(c2[0]) + float(np.sqrt(max(t2, 0.0)))
        x2b = float(c2[0]) - float(np.sqrt(max(t2, 0.0)))
        for x1 in (x1a, x1b):
            x2 = x2a if abs(x1 - x2a) < abs(x1 - x2b) else x2b
            if abs(x1 - x2) <= 2e-6:
                out.append(np.array([0.5 * (x1 + x2), y], dtype=float))

    return out


def _tangent_candidates_to_three(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, c3: np.ndarray, r3: float, r: float) -> list[np.ndarray]:
    """Candidates tangent to three circles (fixed r). Uses two-circle intersections after reduction."""
    R1 = r1 + r
    R2 = r2 + r
    R3 = r3 + r
    # Intersect circle centered at c1 radius R1 with circle at c2 radius R2,
    # then filter those at distance R3 from c3.
    pts = _tangent_candidates_to_two(c1, r1, c2, r2, r)
    out: list[np.ndarray] = []
    if not pts:
        return out
    for p in pts:
        if abs(float(np.linalg.norm(p - c3)) - R3) <= 2e-6:
            out.append(p)
    # Also use (c1,c3) and filter to c2 to reduce degeneracy
    pts2 = _tangent_candidates_to_two(c1, r1, c3, r3, r)
    for p in pts2:
        if abs(float(np.linalg.norm(p - c2)) - R2) <= 2e-6:
            out.append(p)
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
        max_pairs = min(160, placed * (placed - 1) // 2)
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

    # Dense-stage candidates: circle-circle-wall and circle-circle-circle
    if placed >= 10:
        # Pick a small set of "active" circles likely to define tight gaps.
        active = np.arange(placed)
        if placed > 14:
            # deterministic subset: larger radii and first indices
            idx = np.argsort(-radii[:placed], kind="mergesort")
            active = np.unique(np.concatenate([idx[:10], np.arange(0, min(placed, 8))]))

        # circle-circle-wall
        for ii in range(len(active)):
            a = int(active[ii])
            for jj in range(ii + 1, len(active)):
                b = int(active[jj])
                pts.extend(_circle_circle_wall_candidates(centers[a], float(radii[a]), centers[b], float(radii[b]), r))

        # circle-circle-circle: limited triplets around top radii
        act2 = active
        m = len(act2)
        if m >= 3:
            # deterministic small triplet sampling
            for i in range(min(m, 8)):
                a = int(act2[i])
                for j in range(i + 1, min(m, i + 6)):
                    b = int(act2[j])
                    for k in range(j + 1, min(m, j + 5)):
                        d = int(act2[k])
                        pts.extend(
                            _tangent_candidates_to_three(
                                centers[a], float(radii[a]),
                                centers[b], float(radii[b]),
                                centers[d], float(radii[d]),
                                r,
                            )
                        )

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
        best_key = (-1e9,)

        for p in P:
            rr = _max_radius_at_point(p, c, r, placed)
            # Candidate scoring: prioritize feasible radius, then equalize gaps, then keep some wall slack.
            mean_gap, std_gap = _point_local_gap_stats(p, c, r, placed, k=6)
            wm = _wall_clearance(p, rt)
            # Larger rr is key; smaller std_gap is good; mean_gap too high means point is isolated -> less dense.
            key = (rr, -std_gap, -abs(mean_gap - (rt + 0.02)), wm)
            if key > best_key:
                best_key = key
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


def _clearance_estimates(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Approximate clearance per circle to nearest constraint (walls or neighbors)."""
    c = centers
    r = radii
    rb = np.minimum.reduce([c[:, 0] - r, 1.0 - c[:, 0] - r, c[:, 1] - r, 1.0 - c[:, 1] - r])

    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    np.fill_diagonal(dist, np.inf)
    gap = dist - (r[:, None] + r[None, :])
    nn = np.min(gap, axis=1)

    return np.minimum(rb, nn)


def _inflate_radii_with_projection(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 220,
    base_growth: float = 0.0025,
) -> np.ndarray:
    """Increase radii, projecting back to feasibility by capping by boundaries and neighbors.

    Uses per-circle adaptive growth based on current clearance.
    """
    c = centers
    r = radii.copy()

    for _ in range(iters):
        clr = _clearance_estimates(c, r)
        # Growth factor: circles with more clearance grow more.
        g = base_growth * np.clip(0.25 + 3.0 * np.maximum(clr, 0.0), 0.25, 2.8)
        r_try = np.minimum(r + g, r_max)

        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)

        # cap_i = min_j (d_ij - r_try_j)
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

    eps = 0.01
    for _ in range(24):
        r_try = np.clip(r * (1.0 + eps), r_min, r_max)
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)
        cap = np.min(dist - r_try[None, :], axis=1)
        r_proj = np.minimum(r_try, cap)
        r_proj = np.clip(r_proj, r_min, r_max)

        if _total_violation(c, r_proj) <= 1e-10 and float(np.sum(r_proj) - np.sum(r)) > 1e-12:
            r = r_proj
        else:
            eps *= 0.5
            if eps < 1e-5:
                break

    return r


def _boundary_snap(centers: np.ndarray, radii: np.ndarray, eps: float = 2e-4) -> np.ndarray:
    """Project near-tangencies to exact tangency w.r.t. walls (deterministic)."""
    c = centers.copy()
    r = radii

    # Walls: if within eps of tangency, snap.
    for i in range(c.shape[0]):
        xi, yi = float(c[i, 0]), float(c[i, 1])
        ri = float(r[i])

        if abs((xi - ri)) <= eps:
            xi = ri
        if abs((1.0 - ri - xi)) <= eps:
            xi = 1.0 - ri
        if abs((yi - ri)) <= eps:
            yi = ri
        if abs((1.0 - ri - yi)) <= eps:
            yi = 1.0 - ri

        c[i, 0] = xi
        c[i, 1] = yi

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
        c = _boundary_snap(c, r, eps=2e-4)
        c = _clip_centers_to_square(c, r)

        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=280, base_growth=0.0030 if k < 6 else 0.0019)
        c2 = _relax_centers(c, r2, iters=160, step=0.06)
        c2 = _boundary_snap(c2, r2, eps=1.5e-4)
        c2 = _clip_centers_to_square(c2, r2)

        if _total_violation(c2, r2) > 1e-10:
            c2 = _relax_centers(c2, r2, iters=360, step=0.09)
            c2 = _clip_centers_to_square(c2, r2)

        c, r = c2, r2

        score = float(np.sum(r))
        if score > best_score + 1e-10:
            best_score = score
            plateau = 0
        else:
            plateau += 1

        # Rare, tiny jitter to escape plateau without destroying structure.
        if plateau >= 6 and k < outer_iters - 2:
            amp = 0.0012
            jitter = rng.normal(0.0, amp, size=c.shape)
            c = _clip_centers_to_square(c + jitter, r)
            c = _relax_centers(c, r, iters=120, step=0.06)
            plateau = 0

        if plateau >= 9:
            break

    r = _uniform_inflate_then_project(c, r, r_min, r_max)
    c = _boundary_snap(c, r, eps=1.5e-4)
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
    if mode == "ramp":
        # deterministic mild ramp of sizes
        t = np.linspace(0.095, 0.073, n)
        rng.shuffle(t)
        return np.clip(t, r_min, r_max)
    return np.full(n, 0.08, dtype=float)


# ------------------------- Main constructor -------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    r_min = 0.004
    r_max = 0.22

    # Wider deterministic multi-start
    seeds = list(range(32))
    modes = ["equal", "two_tier", "three_tier", "ramp", "jitter", "jitter_hi"]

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
            c2 = _relax_centers(c2, r2, iters=360, step=0.08)
            c2 = _boundary_snap(c2, r2, eps=1.2e-4)
            c2 = _clip_centers_to_square(c2, r2)
            r2 = _uniform_inflate_then_project(c2, r2, r_min, r_max)
            c2 = _boundary_snap(c2, r2, eps=1.2e-4)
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
