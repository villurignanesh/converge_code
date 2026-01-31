# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Radii seeds (decision variables) with bounds; objective maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges,
      circle tangencies (2-circle + limited 3-circle), plus wall+tangency.
  (3) Local improvement: smooth penalty optimization on centers + projected
      radius inflation; includes mild wall-repulsion and deterministic jitter.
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


def _min_wall_margin(p: np.ndarray, r: float) -> float:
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


def _tangent_candidates_to_three(
    c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, c3: np.ndarray, r3: float, r: float
) -> list[np.ndarray]:
    """Circle center tangent to 3 given circles: intersection of (c1,R1) and (c2,R2), filtered by 3rd."""
    pts = _tangent_candidates_to_two(c1, r1, c2, r2, r)
    if not pts:
        return []
    R3 = r3 + r
    out: list[np.ndarray] = []
    for p in pts:
        if abs(float(np.linalg.norm(p - c3)) - R3) <= 2e-3:
            out.append(p)
    return out


def _generate_candidates_for_radius(r: float, centers: np.ndarray, radii: np.ndarray, placed: int) -> np.ndarray:
    pts: list[np.ndarray] = []

    # Boundary/grid candidates
    for x, y in _circle_line_candidates(r, grid_k=7):
        pts.append(np.array([x, y], dtype=float))

    if placed > 0:
        # Offsets around existing circles
        offs = np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]],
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

    # Tangency to two circles (use near pairs for diversity)
    if placed >= 2:
        C = centers[:placed]
        dx, dy, d2 = _pairwise_deltas(C)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        iu = np.triu_indices(placed, 1)
        flat = dist[iu]
        if flat.size:
            k = min(48, flat.size)
            sel = np.argpartition(flat, k - 1)[:k]
            a_idx = iu[0][sel]
            b_idx = iu[1][sel]
            for a, b in zip(a_idx.tolist(), b_idx.tolist()):
                for p in _tangent_candidates_to_two(centers[a], float(radii[a]), centers[b], float(radii[b]), r):
                    pts.append(p)

    # Limited 3-circle tangency candidates (on closest triples)
    if placed >= 3:
        C = centers[:placed]
        dx, dy, d2 = _pairwise_deltas(C)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)
        # pick a few anchor circles with smallest neighbor distances
        nn = np.partition(dist, 2, axis=1)[:, :2]
        score = np.sum(nn, axis=1)
        anchors = np.argsort(score)[: min(6, placed)]
        for a in anchors.tolist():
            nb = np.argsort(dist[a])[: min(4, placed - 1)]
            for i in range(len(nb)):
                for j in range(i + 1, len(nb)):
                    b = int(nb[i])
                    d = int(nb[j])
                    for p in _tangent_candidates_to_three(
                        centers[a], float(radii[a]), centers[b], float(radii[b]), centers[d], float(radii[d]), r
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
        best_val = -1e9

        # Lookahead-ish scoring: prefer high achievable radius, but also avoid blocking:
        # penalize tight clearances to nearest neighbors/walls at chosen point.
        for p in P:
            rr = _max_radius_at_point(p, c, r, placed)
            if rr <= 0:
                continue
            wallm = _min_wall_margin(p, min(rt, rr))

            if placed > 0:
                d = np.linalg.norm(c[:placed] - p[None, :], axis=1) - r[:placed]
                # positive clearance indicates room (for centers); want larger
                k = min(6, placed)
                nearest = np.partition(d, k - 1)[:k]
                block_pen = float(np.sum(np.maximum(0.02 - nearest, 0.0)))
            else:
                block_pen = 0.0

            val = 1.0 * min(rt, rr) + 0.25 * rr + 0.05 * wallm - 0.35 * block_pen
            if val > best_val:
                best_val = val
                best_p = p

        if best_p is None:
            best_p = np.array([0.5, 0.5], dtype=float)
            best_rad = _max_radius_at_point(best_p, c, r, placed)
        else:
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


def _penalty_center_step(
    centers: np.ndarray,
    radii: np.ndarray,
    w_ov: float,
    w_wall: float,
    w_rep: float,
    step: float,
) -> np.ndarray:
    """One gradient-like step on centers for a smooth-ish penalty.

    - overlap term: push apart when d < r_i + r_j
    - wall term: push inside if violating boundary
    - repulsion term: mild repulsion from walls (prevents wasted corner slack)
    """
    c = centers
    r = radii

    dx, dy, d2 = _pairwise_deltas(c)
    dist = np.sqrt(np.maximum(d2, 1e-18))
    req = r[:, None] + r[None, :]
    ov = req - dist
    np.fill_diagonal(ov, 0.0)
    m = ov > 0.0

    ux = dx / dist
    uy = dy / dist
    ux[~np.isfinite(ux)] = 0.0
    uy[~np.isfinite(uy)] = 0.0

    # overlap force
    fx = np.sum(ux * ov * m, axis=1)
    fy = np.sum(uy * ov * m, axis=1)

    # boundary violation forces
    fx += -np.maximum(r - c[:, 0], 0.0) + np.maximum(c[:, 0] + r - 1.0, 0.0)
    fy += -np.maximum(r - c[:, 1], 0.0) + np.maximum(c[:, 1] + r - 1.0, 0.0)

    # mild wall repulsion (smooth): push away from very near walls unless already constrained by radii
    # using inverse distance to each wall from center (clipped)
    eps = 2e-3
    dL = np.maximum(c[:, 0] - r, eps)
    dR = np.maximum(1.0 - r - c[:, 0], eps)
    dB = np.maximum(c[:, 1] - r, eps)
    dT = np.maximum(1.0 - r - c[:, 1], eps)
    fx += w_rep * (1.0 / (dL * dL) - 1.0 / (dR * dR))
    fy += w_rep * (1.0 / (dB * dB) - 1.0 / (dT * dT))

    F = np.stack([fx, fy], axis=1)
    # normalize per-circle to avoid explosions
    nrm = np.linalg.norm(F, axis=1)
    scl = np.ones_like(nrm)
    big = nrm > 1e-12
    scl[big] = 1.0 / nrm[big]
    c2 = c + step * (w_ov * (F * scl[:, None]) + w_wall * (F * 0.0))
    # (w_wall kept for compatibility; wall handled above directly)
    c2 = _clip_centers_to_square(c2, r)
    return c2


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

    eps = 0.01
    for _ in range(20):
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
        # deterministic tiny jitter to break symmetric deadlocks
        if k in (3, 7, 11):
            jit = rng.normal(0.0, 2.5e-4, size=c.shape)
            c = _clip_centers_to_square(c + jit, r)

        # a few smooth penalty steps
        for _ in range(18):
            c = _penalty_center_step(c, r, w_ov=1.0, w_wall=1.0, w_rep=1.5e-4, step=0.018)

        # hard overlap relaxation
        c = _relax_centers(c, r, iters=170, step=0.10 if k < 6 else 0.07)

        # inflate radii (projected)
        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=240, growth=0.0032 if k < 6 else 0.0021)

        # re-relax
        c2 = _relax_centers(c, r2, iters=160, step=0.07)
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
    t = 1.0 - i / max(1, n - 1)
    r = a * (t**p) + b
    return np.clip(r, r_min, r_max)


def _few_large_mix(n: int, r_min: float, r_max: float, big: int, med: int, r_big: float, r_med: float, r_small: float) -> np.ndarray:
    r = np.full(n, r_small, dtype=float)
    r[:big] = r_big
    r[big : big + med] = r_med
    return np.clip(r, r_min, r_max)


def _initial_radii(n: int, rng: np.random.Generator, r_min: float, r_max: float, mode: str) -> np.ndarray:
    if mode == "equal":
        return np.full(n, 0.085, dtype=float)
    if mode == "ramp1":
        return _ramp_radii(n, r_min, r_max, a=0.14, b=0.02, p=2.2)
    if mode == "ramp2":
        return _ramp_radii(n, r_min, r_max, a=0.155, b=0.015, p=2.6)
    if mode == "ramp3":
        return _ramp_radii(n, r_min, r_max, a=0.165, b=0.012, p=3.0)
    if mode == "mixA":
        return _few_large_mix(n, r_min, r_max, big=3, med=8, r_big=0.165, r_med=0.102, r_small=0.050)
    if mode == "mixB":
        return _few_large_mix(n, r_min, r_max, big=4, med=7, r_big=0.155, r_med=0.096, r_small=0.053)
    if mode == "mixC":
        return _few_large_mix(n, r_min, r_max, big=2, med=10, r_big=0.175, r_med=0.098, r_small=0.049)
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


def _stable_radius_order(r0: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Deterministic largest-first ordering with small tie-breaking.

    Avoid full shuffle before argsort; instead add tiny jitter to break equal radii.
    """
    n = len(r0)
    eps = rng.uniform(-1e-6, 1e-6, size=n)
    key = -(r0 + eps)
    return np.argsort(key, kind="mergesort")


# ------------------------- Main constructor -------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    r_min = 0.004
    r_max = 0.22

    # Wider deterministic multi-start (keep runtime reasonable)
    seeds = list(range(24))
    modes = ["ramp1", "ramp2", "ramp3", "mixA", "mixB", "mixC", "equal", "jitter", "jitter_hi"]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = -1.0

    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)
            order = _stable_radius_order(r0, rng)

            c1, r1 = _greedy_place(r0, order)
            c2, r2 = _local_optimize(c1, r1, r_min, r_max, rng=rng, outer_iters=18)

            # Sanity checks
            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final relax + uniform inflate
            c2 = _relax_centers(c2, r2, iters=260, step=0.085)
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
