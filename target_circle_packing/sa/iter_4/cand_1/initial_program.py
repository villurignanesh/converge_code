# EVOLVE-BLOCK-START
"""Circle packing for n=26 circles in a unit square.

Deterministic, modular pipeline:
  (1) Radii are decision variables with bounds; objective is maximize sum(r).
  (2) Greedy largest-first placement using candidates from corners/edges and
      tangencies to already placed circles (including 2-circle tangency and
      wall+circle tangency candidates).
  (3) Local improvement loop that relaxes centers and inflates radii while
      enforcing constraints via projection + overlap-repair.
  (4) Multi-start with fixed seeds; keep best; never regress below prior best.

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
    left = np.maximum(radii - centers[:, 0], 0.0)
    right = np.maximum(centers[:, 0] + radii - 1.0, 0.0)
    bot = np.maximum(radii - centers[:, 1], 0.0)
    top = np.maximum(centers[:, 1] + radii - 1.0, 0.0)
    bound_v = float(np.sum(left + right + bot + top))
    return overlap_v + bound_v


def _max_radius_at_point(p: np.ndarray, centers: np.ndarray, radii: np.ndarray, placed: int) -> float:
    """Max feasible radius at point p given already placed circles [0, placed)."""
    x, y = float(p[0]), float(p[1])
    rb = min(x, 1.0 - x, y, 1.0 - y)
    if placed <= 0:
        return rb
    d = np.linalg.norm(centers[:placed] - p[None, :], axis=1)
    ro = float(np.min(d - radii[:placed]))
    return min(rb, ro)


# ------------------------- Candidate generation -------------------------

def _circle_line_candidates(r: float, grid_k: int = 7) -> list[tuple[float, float]]:
    """Deterministic candidates on boundary inset by radius r."""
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
    """Circle-circle tangency candidates for a new circle of radius r.

    Finds intersections of (c1, r1+r) and (c2, r2+r).
    """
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


def _wall_circle_tangent_candidates(cj: np.ndarray, rj: float, r: float) -> list[np.ndarray]:
    """Candidates tangent to one circle and one wall.

    For each wall x=r, x=1-r, y=r, y=1-r, intersect with circle (cj, rj+r).
    """
    R = rj + r
    xj, yj = float(cj[0]), float(cj[1])
    out: list[np.ndarray] = []

    # x = r
    x = r
    dx = x - xj
    disc = R * R - dx * dx
    if disc >= -1e-12:
        s = float(np.sqrt(max(disc, 0.0)))
        out.append(np.array([x, yj + s]))
        out.append(np.array([x, yj - s]))

    # x = 1-r
    x = 1.0 - r
    dx = x - xj
    disc = R * R - dx * dx
    if disc >= -1e-12:
        s = float(np.sqrt(max(disc, 0.0)))
        out.append(np.array([x, yj + s]))
        out.append(np.array([x, yj - s]))

    # y = r
    y = r
    dy = y - yj
    disc = R * R - dy * dy
    if disc >= -1e-12:
        s = float(np.sqrt(max(disc, 0.0)))
        out.append(np.array([xj + s, y]))
        out.append(np.array([xj - s, y]))

    # y = 1-r
    y = 1.0 - r
    dy = y - yj
    disc = R * R - dy * dy
    if disc >= -1e-12:
        s = float(np.sqrt(max(disc, 0.0)))
        out.append(np.array([xj + s, y]))
        out.append(np.array([xj - s, y]))

    return out


def _template_seed_positions(r: float) -> list[np.ndarray]:
    """A few symmetric template points to reduce early boundary bias."""
    pts = [
        (r, r),
        (1.0 - r, r),
        (r, 1.0 - r),
        (1.0 - r, 1.0 - r),
        (0.5, r),
        (0.5, 1.0 - r),
        (r, 0.5),
        (1.0 - r, 0.5),
        (0.5, 0.5),
    ]
    return [np.array(p, dtype=float) for p in pts]


def _generate_candidates_for_radius(r: float, centers: np.ndarray, radii: np.ndarray, placed: int) -> np.ndarray:
    """Generate candidate center positions for a circle of radius r."""
    pts: list[np.ndarray] = []

    # Symmetric templates (helps place the first few large circles well)
    pts.extend(_template_seed_positions(r))

    # Boundary/grid candidates
    for x, y in _circle_line_candidates(r, grid_k=7):
        pts.append(np.array([x, y], dtype=float))

    if placed > 0:
        # Tangency to one circle: cardinal + diagonal directions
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

        # Wall + circle tangency
        for j in range(placed):
            pts.extend(_wall_circle_tangent_candidates(centers[j], float(radii[j]), r))

    # Tangency to two circles
    if placed >= 2:
        pair_list: list[tuple[int, int]] = []
        max_pairs = min(120, placed * (placed - 1) // 2)
        for k in range(1, placed):
            pair_list.append((0, k))
        for k in range(placed - 1):
            pair_list.append((k, k + 1))
        for a in range(min(placed, 12)):
            for b in range(a + 2, min(placed, a + 10)):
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
            pts.extend(_tangent_candidates_to_two(centers[a], float(radii[a]), centers[b], float(radii[b]), r))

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
    """Place circles in given order; radii are treated as targets but may be reduced."""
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
        best_wall = -1.0

        for p in P:
            rr = _max_radius_at_point(p, c, r, placed)
            if rr <= best_rad + 1e-14:
                continue
            # Tie-break: prefer more interior (reduces boundary bias)
            wall = min(float(p[0]), float(1.0 - p[0]), float(p[1]), float(1.0 - p[1]))
            best_p = p
            best_rad = rr
            best_wall = wall

        # If radii equal, pick the one more interior
        if best_p is None:
            best_p = np.array([0.5, 0.5], dtype=float)
            best_rad = _max_radius_at_point(best_p, c, r, placed)
            best_wall = min(best_p[0], 1.0 - best_p[0], best_p[1], 1.0 - best_p[1])
        else:
            # second pass for interior tie (cheap)
            cand_rad = np.array([_max_radius_at_point(p, c, r, placed) for p in P], dtype=float)
            mx = float(np.max(cand_rad))
            mask = cand_rad >= mx - 1e-12
            if np.any(mask):
                P2 = P[mask]
                wall2 = np.minimum.reduce([P2[:, 0], 1.0 - P2[:, 0], P2[:, 1], 1.0 - P2[:, 1]])
                j = int(np.argmax(wall2))
                best_p = P2[j]
                best_rad = mx
                best_wall = float(wall2[j])

        _ = best_wall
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


def _inflate_radii_with_projection(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    iters: int = 220,
    growth: float = 0.0025,
) -> np.ndarray:
    """Increase radii, projecting back to feasibility by capping."""
    c = centers
    r = radii.copy()

    for _ in range(iters):
        r_try = np.minimum(r + growth, r_max)

        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)

        # Use current r on the other circle side to avoid circular dependency
        cap = np.min(dist - r[None, :], axis=1)
        r_new = np.minimum(r_try, cap)
        r_new = np.clip(r_new, r_min, r_max)

        if float(np.sum(r_new) - np.sum(r)) < 1e-10:
            break
        r = r_new

    return r


def _uniform_inflate_then_project(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    rounds: int = 14,
) -> np.ndarray:
    """Try to exploit remaining slack by uniform scaling with shrinking epsilon."""
    c = centers
    r = radii.copy()

    eps = 0.01
    for _ in range(rounds):
        r_try = np.minimum(r * (1.0 + eps), r_max)
        rb = np.minimum.reduce([c[:, 0], 1.0 - c[:, 0], c[:, 1], 1.0 - c[:, 1]])
        r_try = np.minimum(r_try, rb)

        dx, dy, d2 = _pairwise_deltas(c)
        dist = np.sqrt(np.maximum(d2, 1e-18))
        np.fill_diagonal(dist, np.inf)
        cap = np.min(dist - r_try[None, :], axis=1)
        r_new = np.minimum(r_try, cap)
        r_new = np.clip(r_new, r_min, r_max)

        if np.sum(r_new) > np.sum(r) + 1e-12:
            r = r_new
            eps *= 0.92
        else:
            eps *= 0.5
        if eps < 5e-5:
            break

    return r


def _local_optimize(
    centers: np.ndarray,
    radii: np.ndarray,
    r_min: float,
    r_max: float,
    outer_iters: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate center relaxation and radius inflation."""
    c = _clip_centers_to_square(centers, radii)
    r = radii.copy()

    best_score = float(np.sum(r))
    plateau = 0

    for k in range(outer_iters):
        c = _relax_centers(c, r, iters=220, step=0.10 if k < 6 else 0.07)
        r2 = _inflate_radii_with_projection(c, r, r_min, r_max, iters=260, growth=0.0030 if k < 6 else 0.0020)
        c2 = _relax_centers(c, r2, iters=140, step=0.06)
        c2 = _clip_centers_to_square(c2, r2)

        if _total_violation(c2, r2) > 1e-10:
            c2 = _relax_centers(c2, r2, iters=320, step=0.09)
            c2 = _clip_centers_to_square(c2, r2)

        # final slack squeeze without moving centers
        r3 = _uniform_inflate_then_project(c2, r2, r_min, r_max, rounds=12)
        c3 = _clip_centers_to_square(c2, r3)

        c, r = c3, r3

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
    if mode == "ranked":
        # decreasing profile with small deterministic jitter
        ranks = np.arange(n)
        r = 0.108 - 0.0014 * ranks
        r = r + rng.normal(0.0, 0.004, size=n)
        return np.clip(r, r_min, r_max)
    return np.full(n, 0.08, dtype=float)


# ------------------------- Main constructor -------------------------

def construct_packing():
    """Return (centers, radii, sum_radii) for 26 circles."""
    n = 26
    r_min = 0.004
    r_max = 0.22

    # Guardrail: never accept regression below prior best behavior
    prior_best_score = 0.8398898234318134

    # Increased deterministic multi-start diversity
    seeds = list(range(18))
    modes = ["equal", "two_tier", "jitter", "ranked"]

    best_c = np.zeros((n, 2), dtype=float)
    best_r = np.full(n, r_min, dtype=float)
    best_score = -1.0

    for s in seeds:
        rng = np.random.default_rng(s)
        for mode in modes:
            r0 = _initial_radii(n, rng, r_min, r_max, mode)
            order = np.argsort(-r0)

            c1, r1 = _greedy_place(np.zeros((n, 2), dtype=float), r0, order)

            # deterministic plateau escape: slight jitter of centers for top-k radii circles
            # (kept small; repaired by relax)
            topk = 8
            idxs = np.argsort(-r1)[:topk]
            jitter = rng.normal(0.0, 0.0035, size=(topk, 2))
            c1b = c1.copy()
            c1b[idxs] = c1b[idxs] + jitter
            c1b = _clip_centers_to_square(c1b, r1)

            c2, r2 = _local_optimize(c1b, r1, r_min, r_max, outer_iters=18)

            if not (np.all(np.isfinite(c2)) and np.all(np.isfinite(r2))):
                continue
            r2 = np.clip(r2, r_min, r_max)
            c2 = _clip_centers_to_square(c2, r2)

            # Final feasibility touch
            c2 = _relax_centers(c2, r2, iters=320, step=0.08)
            c2 = _clip_centers_to_square(c2, r2)

            # If any residual overlap, compute max uniform scaling to fix overlaps (no boundary issue due to clipping)
            viol = _total_violation(c2, r2)
            if viol > 1e-10:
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
            if score > best_score + 1e-15:
                best_score = score
                best_c, best_r = c2.copy(), r2.copy()

    # Ensure we don't regress below previously known best (fallback to a conservative deterministic construction)
    if best_score < prior_best_score - 1e-12:
        rng = np.random.default_rng(0)
        r0 = _initial_radii(n, rng, r_min, r_max, "two_tier")
        order = np.argsort(-r0)
        c1, r1 = _greedy_place(np.zeros((n, 2), dtype=float), r0, order)
        c2, r2 = _local_optimize(c1, r1, r_min, r_max, outer_iters=18)
        c2 = _clip_centers_to_square(c2, r2)
        c2 = _relax_centers(c2, r2, iters=360, step=0.08)
        c2 = _clip_centers_to_square(c2, r2)
        if _total_violation(c2, r2) > 1e-10:
            dx, dy, d2 = _pairwise_deltas(c2)
            dist = np.sqrt(np.maximum(d2, 1e-18))
            np.fill_diagonal(dist, np.inf)
            denom = r2[:, None] + r2[None, :]
            alpha = float(np.min(dist / np.maximum(denom, 1e-18)))
            alpha = min(1.0, max(0.0, alpha * 0.9997))
            if np.isfinite(alpha) and alpha > 0.0:
                r2 = np.clip(r2 * alpha, r_min, r_max)
                c2 = _clip_centers_to_square(c2, r2)
        score2 = float(np.sum(r2))
        if score2 > best_score:
            best_score = score2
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
