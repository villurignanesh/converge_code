# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Generate radii (decision variables) with bounds; objective maximize sum(r).
  (2) Place circles with a repairable greedy initializer (largest-first) using
      candidates from corners/edges and tangencies (circle-circle, wall-circle).
  (3) Local optimizer alternates overlap-relaxation and radius inflation with
      projection caps; includes a final uniform inflate sweep.
  (4) Multi-start with fixed seeds; keeps best.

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


def _boundary_cap_for_centers(centers: np.ndarray) -> np.ndarray:
    return np.minimum.reduce([centers[:, 0], 1.0 - centers[:, 0], centers[:, 1], 1.0 - centers[:, 1]])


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
    out: list[tuple[float, float]] = []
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


def _wall_circle_candidates(cj: np.ndarray, rj: float, r: float) -> list[np.ndarray]:
    """Candidates tangent to one circle and one wall: x=r, x=1-r, y=r, y=1-r."""
    out: list[np.ndarray] = []
    cx, cy = float(cj[0]), float(cj[1])
    R = rj + r

    # x = r
    x0 = r
    dy2 = R * R - (x0 - cx) ** 2
    if dy2 >= -1e-12:
        dy = float(np.sqrt(max(dy2, 0.0)))
        out.append(np.array([x0, cy + dy]))
        out.append(np.array([x0, cy - dy]))

    # x = 1-r
    x0 = 1.0 - r
    dy2 = R * R - (x0 - cx) ** 2
    if dy2 >= -1e-12:
        dy = float(np.sqrt(max(dy2, 0.0)))
        out.append(np.array([x0, cy + dy]))
        out.append(np.array([x0, cy - dy]))

    # y = r
    y0 = r
    dx2 = R * R - (y0 - cy) ** 2
    if dx2 >= -1e-12:
        dx = float(np.sqrt(max(dx2, 0.0)))
        out.append(np.array([cx + dx, y0]))
        out.append(np.array([cx - dx, y0]))

    # y = 1-r
    y0 = 1.0 - r
    dx2 = R * R - (y0 - cy) ** 2
    if dx2 >= -1e-12:
        dx = float(np.sqrt(max(dx2, 0.0)))
        out.append(np.array([cx + dx, y0]))
        out.append(np.array([cx - dx, y0]))

    return out


def _three_circle_candidates(centers: np.ndarray, radii: np.ndarray, placed: int, r: float, max_triples: int) -> list[np.ndarray]:
    """Candidates from intersections of (ci,ri+r) & (cj,rj+r), filtered for clearance to ck.

    This approximates 3-circle tangency by enumerating (i,j) intersections and
    testing clearance to a third circle.
    """
    if placed < 3:
        return []

    pts: list[np.ndarray] = []

    # Deterministic triple selection: use first K circles + a few recent.
    # Keeps runtime bounded.
    idxs = list(range(min(placed, 10)))
    for k in range(max(0, placed - 6), placed):
        if k not in idxs:
            idxs.append(k)

    pairs: list[tuple[int, int]] = []
    for a in range(len(idxs)):
        for b in range(a + 1, len(idxs)):
            pairs.append((idxs[a], idxs[b]))

    count = 0
    for i, j in pairs:
        cand = _tangent_candidates_to_two(centers[i], radii[i], centers[j], radii[j], r)
        if not cand:
            continue
        for p in cand:
            # check approximate tangency to a third circle: require not overlapping others
            # and be near-touching at least one third circle (within small band)
            d = np.linalg.norm(centers[:placed] - p[None, :], axis=1) - (radii[:placed] + r)
            if np.any(d < -1e-8):
                continue
            # near-touch heuristic
            if np.min(d) <= 2e-3:
                pts.append(p)
                count += 1
                if count >= max_triples:
                    return pts
    return pts


def _generate_candidates_for_radius(r: float, centers: np.ndarray, radii: np.ndarray, placed: int, rng: np.random.Generator) -> np.ndarray:
    pts: list[np.ndarray] = []

    for x, y in _circle_line_candidates(r, grid_k=7):
        pts.append(np.array([x, y], dtype=float))

    if placed > 0:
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
            # wall-circle tangency
            pts.extend(_wall_circle_candidates(cj, float(radii[j]), r))

    if placed >= 2:
        pair_list: list[tuple[int, int]] = []
        max_pairs = min(110, placed * (placed - 1) // 2)
        for k in range(1, placed):
            pair_list.append((0, k))
        for k in range(placed - 1):
            pair_list.append((k, k + 1))
        for a in range(min(placed, 12)):
            for b in range(a + 2, min(placed, a + 9)):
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

    if placed >= 3:
        pts.extend(_three_circle_candidates(centers, radii, placed, r, max_triples=60))

    # Small deterministic jitter cloud around center to break symmetry (repairable)
    # (kept tiny so it doesn't bias boundaries too hard)
    base = np.array([0.5, 0.5])
    for _ in range(10):
        v = rng.normal(0.0, 0.06, size=2)
        pts.append(base + v)

    if not pts:
        return np.empty((0, 2), dtype=float)

    P = np.vstack(pts)
    P[:, 0] = np.clip(P[:, 0], r, 1.0 - r)
    P[:, 1] = np.clip(P[:, 1], r, 1.0 - r)

    Pr = np.round(P, 10)
    _, idx = np.unique(Pr, axis=0, return_index=True)
    P = P[np.sort(idx)]
    return P


# ------------------------- Greedy constructive placement -------------------------

def _greedy_place(radii: np.ndarray, order: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Place circles in given order; radii treated as targets but may be reduced."""
    n = len(radii)
    c = np.zeros((n, 2), dtype=float)
    r = radii.copy()

    # Symmetric template seeding for first few biggest to reduce boundary bias.
    # Apply only if those indices appear early in order.
    template = np.array(
        [
            [0.18, 0.18],
            [0.82, 0.18],
            [0.18, 0.82],
            [0.82, 0.82],
            [0.50, 0.18],
            [0.50, 0.82],
            [0.18, 0.50],
            [0.82, 0.50],
        ],
        dtype=float,
    )

    placed = 0
    for t, idx in enumerate(order):
        rt = float(r[idx])

        candidates = []
        if t < len(template):
            candidates.append(template[t].copy())

        P = _generate_candidates_for_radius(rt, c, r, placed, rng)
        if P.shape[0] > 0:
            candidates.extend([p for p in P])
        else:
            candidates.append(np.array([0.5, 0.5], dtype=float))

        best_p = None
        best_rr = -1.0
        best_wall = -1.0

        for p in candidates:
            rr = _max_radius_at_point(p, c, r, placed)
            if rr <= best_rr - 1e-14:
                continue
            # tiebreak: prefer less boundary bias (bigger min wall distance after placement)
            wall = float(min(p[0], 1.0 - p[0], p[1], 1.0 - p[1]))
            if (rr > best_rr + 1e-14) or (abs(rr - best_rr) <= 1e-14 and wall > best_wall + 1e-14):
                best_rr = rr
                best_wall = wall
                best_p = p

        if best_p is None:
            best_p = np.array([0.5, 0.5], dtype=float)
            best_rr = _max_radius_at_point(best_p, c, r, placed)

        r_use = float(np.clip(min(rt, best_rr), 0.0, 0.5))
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


def _inflate_radii_with_projection(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 220,
    growth: float = 0.0025,
) -> np.ndarray:
    c = centers
    r = radii.copy()

    for _ in range(iters):
        r_try = np.minimum(r + growth, r_max)

        rb = _boundary_cap_for_centers(c)
        r_try = np.minimum(r_try, rb)

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)

        # sequential cap approximation
        cap = np.min(dist - r_try[None, :], axis=1)
        r_new = np.minimum(r_try, cap)
        r_new = np.clip(r_new, r_min, r_max)

        if float(np.sum(r_new) - np.sum(r)) < 1e-10:
            break
        r = r_new

    return r


def _uniform_inflate_then_project(centers: np.ndarray, radii: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    """Try to inflate all radii uniformly and then project back via caps."""
    c = centers
    r = radii.copy()

    eps = 0.010
    for _ in range(10):
        r_try = np.clip(r * (1.0 + eps), r_min, r_max)
        # boundary
        rb = _boundary_cap_for_centers(c)
        r_try = np.minimum(r_try, rb)
        # overlap caps
        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)
        cap = np.min(dist - r_try[None, :], axis=1)
        r_proj = np.minimum(r_try, cap)
        r_proj = np.clip(r_proj, r_min, r_max)

        if np.sum(r_proj) > np.sum(r) + 1e-12:
            r = r_proj
        eps *= 0.6
    return r


def _local_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    rng: np.random.Generator,
    outer_iters: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    c = _clip_centers_to_square(centers, radii)
    r = radii.copy()

    best_score = float(np.sum(r))
    best_c = c.copy()
    best_r = r.copy()
    plateau = 0

    for k in range(outer_iters):
        c = _relax_centers(c, r, iters=210, step=0.10 if k < 6 else 0.07)
        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=260, growth=0.0029 if k < 6 else 0.0019)
        c2 = _relax_centers(c, r2, iters=140, step=0.06)
        c2 = _clip_centers_to_square(c2, r2)

        if _total_violation(c2, r2) > 1e-10:
            c2 = _relax_centers(c2, r2, iters=280, step=0.085)
            c2 = _clip_centers_to_square(c2, r2)

        # Uniform inflate sweep to exploit slack
        r3 = _uniform_inflate_then_project(c2, r2, r_min, r_max)
        c3 = _relax_centers(c2, r3, iters=120, step=0.055)
        c3 = _clip_centers_to_square(c3, r3)

        c, r = c3, r3

        score = float(np.sum(r))
        if score > best_score + 1e-10:
            best_score = score
            best_c, best_r = c.copy(), r.copy()
            plateau = 0
        else:
            plateau += 1
            # Plateau escape: deterministic jitter on a few largest circles
            if plateau == 2:
                idx = np.argsort(-r)[:8]
                jitter = rng.normal(0.0, 0.006, size=(len(idx), 2))
                c[idx] = c[idx] + jitter
                c = _clip_centers_to_square(c, r)
                c = _relax_centers(c, r, iters=160, step=0.08)
            if plateau >= 5:
                break

    return best_c, best_r


# ------------------------- Radii generator -------------------------

def _initial_radii(n: int, rng: np.random.Generator, r_min: float, r_max: float, mode: str) -> np.ndarray:
    if mode == "equal":
        return np.full(n, 0.085, dtype=float)
    if mode == "two_tier":
        r = np.full(n, 0.078, dtype=float)
        big_idx = np.array([0, 1, 2, 3, 4, 5], dtype=int)
        r[big_idx] = 0.105
        return r
    if mode == "jitter":
        base = 0.082
        jit = rng.normal(0.0, 0.0105, size=n)
        r = base + jit
        return np.clip(r, r_min, r_max)
    if mode == "ramp":
        # decreasing ramp for largest-first diversity
        r = np.linspace(0.115, 0.070, n)
        # tiny deterministic permutation
        perm = rng.permutation(n)
        r = r[perm]
        return np.clip(r, r_min, r_max)
    return np.full(n, 0.08, dtype=float)


# ------------------------- Main constructor -------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    r_min = 0.004
    r_max = 0.22

    # Deterministic multi-start; broadened but still bounded.
    seeds = list(range(18))
    modes = ["equal", "two_tier", "jitter", "ramp"]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = float(np.sum(best_r))

    # Keep previous best behavior: only accept improvements.
    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)
            order = np.argsort(-r0)

            c1, r1 = _greedy_place(r0, order, rng)

            # A little pre-relax improves feasibility before inflation
            c1 = _relax_centers(c1, r1, iters=180, step=0.09)
            c1 = _clip_centers_to_square(c1, r1)

            c2, r2 = _local_optimize(c1, r1, r_min, r_max, rng, outer_iters=18)

            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final feasibility touch
            c2 = _relax_centers(c2, r2, iters=280, step=0.08)
            c2 = _clip_centers_to_square(c2, r2)

            # If residual overlap exists, fix via targeted projection rather than uniform deflation.
            # (still keep a very small emergency scaling if needed)
            viol = _total_violation(c2, r2)
            if viol > 1e-10:
                # project radii down by computed caps at fixed centers
                rb = _boundary_cap_for_centers(c2)
                r2 = np.minimum(r2, rb)
                dx, dy, d2 = _pairwise_deltas(c2)
                dist = np.sqrt(np.maximum(d2, 1e-18))
                np.fill_diagonal(dist, np.inf)
                cap = np.min(dist - r2[None, :], axis=1)
                r2 = np.minimum(r2, cap)
                r2 = np.clip(r2, r_min, r_max)
                c2 = _clip_centers_to_square(c2, r2)

                viol2 = _total_violation(c2, r2)
                if viol2 > 1e-9:
                    dist = np.sqrt(np.maximum(d2, 1e-18))
                    np.fill_diagonal(dist, np.inf)
                    denom = r2[:, None] + r2[None, :]
                    alpha = float(np.min(dist / np.maximum(denom, 1e-18)))
                    alpha = min(1.0, max(0.0, alpha * 0.9997))
                    if np.isfinite(alpha) and alpha > 0.0:
                        r2 = np.clip(r2 * alpha, r_min, r_max)
                        c2 = _clip_centers_to_square(c2, r2)

            score = float(np.sum(r2))
            if score > best_score + 1e-15:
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
