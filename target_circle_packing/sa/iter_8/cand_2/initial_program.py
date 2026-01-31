# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Radii seeds (decision variables) with bounds; objective maximize sum(r).
  (2) Greedy largest-first placement using rich candidates:
      - corners/edges/grid
      - circle tangencies (2-circle)
      - wall+circle tangencies
      - (later) 3-circle tangency (fixed r) candidates
      - (later) circle+circle+wall candidates
  (3) Local improvement: alternate overlap-relaxation of centers and projected
      adaptive radius inflation; final boundary-snap + relax + uniform inflate.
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


def _boundary_clearance(p: np.ndarray, r: float) -> float:
    return min(p[0] - r, 1.0 - r - p[0], p[1] - r, 1.0 - r - p[1])


def _neighbor_gap_stats(p: np.ndarray, r: float, centers: np.ndarray, radii: np.ndarray, placed: int) -> tuple[float, float, float]:
    """Return (mean_gap, std_gap, min_gap) to placed circles at point p for radius r."""
    if placed <= 0:
        return (0.0, 0.0, 0.0)
    d = np.linalg.norm(centers[:placed] - p[None, :], axis=1)
    gaps = d - (r + radii[:placed])
    mg = float(np.mean(gaps))
    sg = float(np.std(gaps))
    ming = float(np.min(gaps))
    return mg, sg, ming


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


def _circle_circle_wall_candidates(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float, r: float) -> list[np.ndarray]:
    """Candidates tangent to circles (c1,r1),(c2,r2) and one wall.

    For each wall, solve intersection of two circles with one coordinate fixed.
    """
    out: list[np.ndarray] = []
    R1 = r1 + r
    R2 = r2 + r
    x1, y1 = float(c1[0]), float(c1[1])
    x2, y2 = float(c2[0]), float(c2[1])

    def solve_fixed_x(x: float):
        # (x-x1)^2 + (y-y1)^2 = R1^2 and (x-x2)^2 + (y-y2)^2 = R2^2
        a = 2.0 * (y2 - y1)
        b = R1 * R1 - R2 * R2 - (x - x1) * (x - x1) + (x - x2) * (x - x2) - (y1 * y1) + (y2 * y2)
        if abs(a) < 1e-14:
            return
        y = b / a
        out.append(np.array([x, y], dtype=float))

    def solve_fixed_y(y: float):
        a = 2.0 * (x2 - x1)
        b = R1 * R1 - R2 * R2 - (y - y1) * (y - y1) + (y - y2) * (y - y2) - (x1 * x1) + (x2 * x2)
        if abs(a) < 1e-14:
            return
        x = b / a
        out.append(np.array([x, y], dtype=float))

    solve_fixed_x(r)
    solve_fixed_x(1.0 - r)
    solve_fixed_y(r)
    solve_fixed_y(1.0 - r)
    return out


def _three_circle_tangency_candidates(
    c1: np.ndarray,
    r1: float,
    c2: np.ndarray,
    r2: float,
    c3: np.ndarray,
    r3: float,
    r: float,
) -> list[np.ndarray]:
    """Fixed-r Apollonius: center tangent to 3 circles with radii r1,r2,r3.

    We solve intersection of circles centered at c1,c2,c3 with radii Rk=rk+r.
    Use (c1,c2) intersection points and filter by (c3).
    """
    R1, R2, R3 = r1 + r, r2 + r, r3 + r

    # Circle-circle intersections for (c1,R1) and (c2,R2)
    d = c2 - c1
    dist = float(np.hypot(d[0], d[1]))
    if dist <= 1e-12:
        return []
    if dist > R1 + R2 + 1e-12:
        return []
    if dist < abs(R1 - R2) - 1e-12:
        return []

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
        if abs(np.linalg.norm(q - c3) - R3) <= 5e-4:
            out.append(q)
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
    grid_k = 7 if placed < 10 else 9
    for x, y in _circle_line_candidates(r, grid_k=grid_k):
        pts.append(np.array([x, y], dtype=float))

    if placed > 0:
        # Quick offsets around existing circles (deterministic directions)
        offs = np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
             [1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0],
             [2.0, 1.0], [2.0, -1.0], [-2.0, 1.0], [-2.0, -1.0],
             [1.0, 2.0], [1.0, -2.0], [-1.0, 2.0], [-1.0, -2.0]],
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
        max_pairs = 180 if placed < 10 else 260

        # Deterministic subset of pairs emphasizing recent placements + some early anchors
        pair_list: list[tuple[int, int]] = []
        # anchor with first few
        for k in range(1, min(placed, 14)):
            pair_list.append((0, k))
        # adjacent
        for k in range(placed - 1):
            pair_list.append((k, k + 1))
        # windowed
        win = 10 if placed < 12 else 14
        for a in range(placed):
            bmax = min(placed, a + win)
            for b in range(a + 2, bmax):
                pair_list.append((a, b))

        seen = set()
        uniq: list[tuple[int, int]] = []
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

        # (later) circle+circle+wall tangency candidates
        if placed >= 10:
            # Use a small set of pairs biased to larger circles
            idx = np.argsort(-radii[:placed])
            top = idx[: min(10, placed)]
            for i in range(len(top)):
                for j in range(i + 1, len(top)):
                    a = int(top[i])
                    b = int(top[j])
                    for p in _circle_circle_wall_candidates(centers[a], float(radii[a]), centers[b], float(radii[b]), r):
                        pts.append(p)

        # (later) 3-circle tangency candidates (fixed r)
        if placed >= 10:
            idx = np.argsort(-radii[:placed])
            top = idx[: min(12, placed)]
            # limited triples
            for i in range(len(top)):
                for j in range(i + 1, len(top)):
                    for k in range(j + 1, min(len(top), j + 5)):
                        a, b, c = int(top[i]), int(top[j]), int(top[k])
                        for p in _three_circle_tangency_candidates(
                            centers[a], float(radii[a]),
                            centers[b], float(radii[b]),
                            centers[c], float(radii[c]),
                            r,
                        ):
                            pts.append(p)

    # Small deterministic jitter cloud near center after many placed (for escaping symmetries)
    if placed >= 12:
        # fixed rng threading
        for _ in range(12):
            u = rng.uniform(-0.06, 0.06, size=2)
            pts.append(np.array([0.5, 0.5], dtype=float) + u)

    if not pts:
        return np.empty((0, 2), dtype=float)

    P = np.vstack(pts)
    P[:, 0] = np.clip(P[:, 0], r, 1.0 - r)
    P[:, 1] = np.clip(P[:, 1], r, 1.0 - r)

    # Dedup
    Pr = np.round(P, 10)
    _, idx = np.unique(Pr, axis=0, return_index=True)
    return P[np.sort(idx)]


# ------------------------- Greedy constructive placement -------------------------

def _greedy_place(radii: np.ndarray, order: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Place circles in given order; radii are targets but may be reduced."""
    n = len(radii)
    c = np.zeros((n, 2), dtype=float)
    r = radii.copy()

    placed = 0
    for _, idx in enumerate(order):
        rt = float(r[idx])
        P = _generate_candidates_for_radius(rt, c, r, placed, rng)
        if P.shape[0] == 0:
            P = np.array([[0.5, 0.5]], dtype=float)

        best_p = None
        best_val = -1e100

        # candidate scoring: maximize feasible radius, then prefer equalized gaps (low std)
        for p in P:
            rr = _max_radius_at_point(p, c, r, placed)
            if rr <= 0.0:
                continue
            use_r = min(rt, rr)
            # packing potential: encourage tangencies (small min_gap) but avoid very uneven gaps
            mg, sg, ming = _neighbor_gap_stats(p, use_r, c, r, placed)
            bclear = _boundary_clearance(p, use_r)

            # main term: rr; secondary: prefer ming close to 0 (tangency) and small sg
            # also keep some boundary clearance until later
            boundary_weight = 0.30 if placed < 10 else 0.12
            val = (
                1.0 * rr
                - 0.18 * sg
                - 0.06 * abs(mg)
                - 0.10 * abs(ming)
                + boundary_weight * bclear
            )
            if val > best_val:
                best_val = val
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


def _inflate_radii_adaptive(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 240,
    base_growth: float = 0.0024,
    final_full_pairwise: bool = True,
) -> np.ndarray:
    """Increase radii with per-circle adaptive growth based on current clearance.

    Uses a projection cap to boundaries and neighbors each iteration.
    """
    c = centers
    r = radii.copy()
    n = len(r)

    for t in range(iters):
        # compute current cap (clearance) using current r
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)

        # clearance_i approx min( boundary_clearance_to_radius , neighbor_clearance)
        neigh_clear = np.min(dist - (r[None, :]), axis=1)
        clear = np.minimum(rb, neigh_clear) - r
        clear = np.maximum(clear, 0.0)

        # adaptive growth: allocate more to circles with more clearance
        g = base_growth * (0.35 + 0.65 * (clear / (np.max(clear) + 1e-12)))
        if t > iters * 0.65:
            g *= 0.75

        r_try = np.minimum(r + g, r_max)
        r_try = np.minimum(r_try, rb)

        # project by neighbor caps; near end do full pairwise every time
        cap = np.min(dist - r_try[None, :], axis=1)
        r_new = np.minimum(r_try, cap)
        r_new = np.clip(r_new, r_min, r_max)

        if float(np.sum(r_new) - np.sum(r)) < 5e-11:
            break
        r = r_new

        # final stage: recompute with full pairwise (already) but allow a few more iterations
        if final_full_pairwise and t > iters * 0.80 and n > 2:
            pass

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
            if eps < 1e-6:
                break

    return r


def _boundary_snap_pass(centers: np.ndarray, radii: np.ndarray, eps: float = 2.5e-3) -> np.ndarray:
    """Project circles close to walls to exact tangency; does not change radii.

    This often stabilizes near-boundary structures before a final inflate.
    """
    c = centers.copy()
    r = radii

    # wall snap
    # left
    m = np.abs(c[:, 0] - r) < eps
    c[m, 0] = r[m]
    # right
    m = np.abs((1.0 - r) - c[:, 0]) < eps
    c[m, 0] = 1.0 - r[m]
    # bottom
    m = np.abs(c[:, 1] - r) < eps
    c[m, 1] = r[m]
    # top
    m = np.abs((1.0 - r) - c[:, 1]) < eps
    c[m, 1] = 1.0 - r[m]

    return c


def _local_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    outer_iters: int = 16,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng(0)

    c = _clip_centers_to_square(centers, radii)
    r = radii.copy()

    best_score = float(np.sum(r))
    plateau = 0

    for k in range(outer_iters):
        c = _relax_centers(c, r, iters=210, step=0.10 if k < 7 else 0.075)
        r2 = _inflate_radii_adaptive(c, r, r_min, r_max, iters=260, base_growth=0.0027 if k < 7 else 0.0018)
        c2 = _relax_centers(c, r2, iters=160, step=0.060)
        c2 = _clip_centers_to_square(c2, r2)

        # boundary snap near end
        if k >= 6:
            c2 = _boundary_snap_pass(c2, r2, eps=0.0022)
            c2 = _clip_centers_to_square(c2, r2)
            c2 = _relax_centers(c2, r2, iters=120, step=0.055)
            c2 = _clip_centers_to_square(c2, r2)

        # rare small jitter only on true plateau (keep tiny amp)
        score = float(np.sum(r2))
        if score > best_score + 1e-10:
            best_score = score
            plateau = 0
        else:
            plateau += 1
            if plateau >= 5 and k >= 8:
                amp = 0.0018
                jitter = rng.uniform(-amp, amp, size=c2.shape)
                c2 = _clip_centers_to_square(c2 + jitter, r2)
                c2 = _relax_centers(c2, r2, iters=180, step=0.075)
                plateau = 0

        c, r = c2, r2

        if plateau >= 7:
            break

    # final boundary snap + uniform inflate
    c = _boundary_snap_pass(c, r, eps=0.0022)
    c = _clip_centers_to_square(c, r)
    c = _relax_centers(c, r, iters=240, step=0.07)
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
    if mode == "alt":
        # alternating sizes to seed structure
        r = np.full(n, 0.079, dtype=float)
        r[::3] += 0.020
        r[1::3] += 0.006
        r += rng.normal(0.0, 0.004, size=n)
        return np.clip(r, r_min, r_max)
    return np.full(n, 0.08, dtype=float)


# ------------------------- Main constructor -------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    r_min = 0.004
    r_max = 0.22

    # Deterministic multi-start (modest increase)
    seeds = list(range(24))
    modes = ["equal", "two_tier", "three_tier", "jitter", "jitter_hi", "alt"]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = -1.0

    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)

            # Deterministic permutation to diversify tie cases
            perm = np.arange(n)
            rng.shuffle(perm)
            order = perm[np.argsort(-r0[perm], kind="mergesort")]

            c1, r1 = _greedy_place(r0, order, rng)
            c2, r2 = _local_optimize(c1, r1, r_min, r_max, outer_iters=18, rng=rng)

            # Sanity checks
            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final relax + uniform inflate + snap
            c2 = _boundary_snap_pass(c2, r2, eps=0.0020)
            c2 = _relax_centers(c2, r2, iters=300, step=0.075)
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
                alpha = min(1.0, max(0.0, alpha * 0.99975))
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
