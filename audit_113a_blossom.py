#!/usr/bin/env python3
"""Independent adversarial verifier and finite 2D point-cloud audit for C_113a v2
(Capped Eriksson + 3-Disc + Optimal 3rd-Order Bonferroni + 2D Edmonds 3-Blossom T_SL3).

Checks:
  1. Finite 2D point-cloud Edmonds odd-cut dual feasibility across 561 clouds
     (500 even n=4..12, 50 odd n=5..11, 11 adversarial degenerate/collinear/tie/scale clouds):
       - Exhaustive O(n^4) T_SL3 detection, 0 disjointness overlaps
       - Exact Edmonds dual feasibility on ALL C(n, 2) edges (0 violations), explicitly
         counting active both-positive two-blossom crossing edges
       - Exact bitmask-DP MinMatch bound (0 violations on even and odd n)
       - Planted two-blossom guard omission actively violates > 50 clouds
  2. Independent verification of EVERY lookup table, monotonicity theorem, and geometric
     helper inside certify_113a_blossom.py (0 violations across > 100,000 checks)
  3. Orthogonal 2D torus Monte Carlo (48,000 vertices) + float continuum cross-checks
     verifying strict conservative bracketing of every certified component, plus witness
     JSON exact-rational SHA-256 and pure-ASCII checks.
"""

import hashlib
import json
import math
import os
import random
import sys
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import certify_113a_blossom as cert


def must(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Exact bitmask-DP MinMatch (even n, and odd n = min over deleting 1 vertex)
# ---------------------------------------------------------------------------

def exact_min_matching_even(dist):
    n = len(dist)
    must(n % 2 == 0 and n <= 14, f"even n={n} out of DP range")
    full = (1 << n) - 1
    dp = [math.inf] * (1 << n)
    dp[0] = 0.0
    for mask in range(1, full + 1):
        # popcount must be even
        if mask.bit_count() & 1:
            continue
        # lowest set bit i
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rem = mask ^ lsb
        best = math.inf
        sub = rem
        while sub:
            b = sub & -sub
            j = b.bit_length() - 1
            cand = dist[i][j] + dp[rem ^ b]
            if cand < best:
                best = cand
            sub ^= b
        dp[mask] = best
    return dp[full]


def exact_min_matching_odd(dist):
    """For odd n, minimum weight of a maximum matching of size (n - 1) / 2,
    returning (min_weight, best_unmatched_vertex).
    """
    n = len(dist)
    must(n % 2 == 1 and n <= 13, f"odd n={n} out of DP range")
    best_w = math.inf
    best_u = -1
    for u in range(n):
        idx = [i for i in range(n) if i != u]
        sub_d = [[dist[i][j] for j in idx] for i in idx]
        w = exact_min_matching_even(sub_d)
        if w < best_w:
            best_w = w
            best_u = u
    return best_w, best_u


def eval_cloud_edmonds_2d(pts, a, b0, omit_two_blossom_guard=False):
    n = len(pts)
    must(n >= 4, f"eval_cloud_edmonds_2d requires n >= 4, got {n}")
    must(0.0 < b0 < a < 1.0, f"parameters must satisfy 0 < b0 < a < 1, got a={a}, b0={b0}")
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = pts[i]
        for j in range(i + 1, n):
            d = math.hypot(xi - pts[j][0], yi - pts[j][1])
            dist[i][j] = d
            dist[j][i] = d

    r = [min(dist[i][j] for j in range(n) if j != i) for i in range(n)]
    h = [min(dist[i][j] - a * r[j] for j in range(n) if j != i) for i in range(n)]
    y = [min(0.5 * (a * r[i] + h[i]), 0.5 * (1.0 + b0) * r[i]) for i in range(n)]

    # Exhaustive O(n^4) T_SL3(V) detection: d_int(T) < r_out(T) strictly (tol 1e-12 for degenerate ties)
    T_list = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                T = (i, j, k)
                ds = sorted((dist[i][j], dist[i][k], dist[j][k]))
                d_int = ds[1]
                r_out = min(dist[u][q] for u in T for q in range(n) if q not in T)
                if d_int < r_out - 1e-12:
                    T_list.append(T)

    # Disjointness check
    overlaps = 0
    in_b = {}
    for idx, T in enumerate(T_list):
        for u in T:
            if u in in_b:
                overlaps += 1
            in_b[u] = idx

    # Separable Edmonds odd-cut blossom dual z_T >= 0
    z_vals = []
    for T in T_list:
        Tset = set(T)
        if omit_two_blossom_guard:
            zv = min(dist[u][q] - y[u] - y[q] for u in T for q in range(n) if q not in Tset)
        else:
            cands = []
            for u in T:
                r_out_u = min(dist[u][q] for q in range(n) if q not in Tset)
                b_two = 0.5 * r_out_u
                b_cap = 0.5 * (1.0 - b0) * r_out_u
                b_eri = 0.5 * (1.0 - a) * r_out_u + 0.5 * a * r[u]
                b_one = b_cap if b_cap >= b_eri else b_eri
                phi_u = b_two if b_two <= b_one else b_one
                cands.append(phi_u - y[u])
            zv = min(cands)
        z_vals.append(zv if zv > 0.0 else 0.0)

    # Check ALL C(n, 2) edges
    edge_viols = 0
    both_pos_cross = 0
    one_pos_cross = 0
    max_edge_excess = -math.inf
    for i in range(n):
        for j in range(i + 1, n):
            lhs = y[i] + y[j]
            bi = in_b.get(i, -1)
            bj = in_b.get(j, -1)
            if bi != bj:
                zi = z_vals[bi] if bi != -1 else 0.0
                zj = z_vals[bj] if bj != -1 else 0.0
                lhs += zi + zj
                if zi > 1e-12 and zj > 1e-12:
                    both_pos_cross += 1
                elif zi > 1e-12 or zj > 1e-12:
                    one_pos_cross += 1
            exc = lhs - dist[i][j]
            if exc > max_edge_excess:
                max_edge_excess = exc
            if exc > 1e-10 * (1.0 + dist[i][j]):
                edge_viols += 1

    # Compare against exact bitmask-DP MinMatch
    if n % 2 == 0:
        mm = exact_min_matching_even(dist)
        dual = sum(y) + sum(z_vals)
        mm_viol = 1 if dual > mm + 1e-10 * (1.0 + mm) else 0
    else:
        mm, best_u = exact_min_matching_odd(dist)
        # For ANY matching M leaving best_u unmatched, every blossom T not containing best_u
        # has |M cap delta(T)| >= 1 (since |T| = 3 is odd and all vertices of T are matched!).
        # Thus sum_{v != best_u} y_v + sum_{T: best_u not in T} z_T <= w(M) = mm!
        bu = in_b.get(best_u, -1)
        dual = sum(y[i] for i in range(n) if i != best_u) + sum(
            z_vals[bi] for bi in range(len(T_list)) if bi != bu
        )
        mm_viol = 1 if dual > mm + 1e-10 * (1.0 + mm) else 0

    return {
        "n": n,
        "edges": n * (n - 1) // 2,
        "n_sl3": len(T_list),
        "n_active_blossoms": sum(1 for zv in z_vals if zv > 1e-12),
        "overlaps": overlaps,
        "edge_viols": edge_viols,
        "mm_viol": mm_viol,
        "both_pos_cross": both_pos_cross,
        "one_pos_cross": one_pos_cross,
        "max_edge_excess": max_edge_excess,
    }


def make_clustered_cloud(rng, n):
    """Generate 2D cloud rich in tight 3-clusters to stress-test two-blossom crossing edges."""
    pts = []
    n_cl = n // 3
    for _ in range(n_cl):
        cx = rng.uniform(0.0, 1.0)
        cy = rng.uniform(0.0, 1.0)
        sc = rng.uniform(0.008, 0.05)
        for _ in range(3):
            pts.append((cx + rng.gauss(0.0, sc), cy + rng.gauss(0.0, sc)))
    while len(pts) < n:
        pts.append((rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)))
    return pts


def run_part1_finite_clouds(a, b0):
    rng = random.Random(20261229)
    clouds = []

    # 500 even 2D clouds: 200 uniform, 250 clustered 3-triples, 50 perturbed grid/hex
    for idx in range(500):
        n = (4, 6, 8, 10, 12)[idx % 5]
        if idx < 200:
            pts = [(rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)) for _ in range(n)]
        elif idx < 450:
            pts = make_clustered_cloud(rng, n)
        else:
            pts = [((k % 4) * 0.3 + rng.gauss(0.0, 0.03), (k // 4) * 0.3 + rng.gauss(0.0, 0.03)) for k in range(n)]
        clouds.append(("even", pts))

    # 50 odd 2D clouds (n in {5, 7, 9, 11})
    for idx in range(50):
        n = (5, 7, 9, 11)[idx % 4]
        if idx < 25:
            pts = [(rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)) for _ in range(n)]
        else:
            pts = make_clustered_cloud(rng, n)
        clouds.append(("odd", pts))

    # 11 adversarial degenerate / tie / collinear / multi-triple / extreme-scale 2D clouds
    sq3 = math.sqrt(3.0)
    adv = [
        ("adv_collinear_6pt", [(0.0, 0.0), (1.0, 0.0), (3.0, 0.0), (13.0, 0.0), (15.0, 0.0), (16.0, 0.0)]),
        ("adv_collinear_9pt", [(0.0, 0.0), (1.0, 0.0), (2.5, 0.0), (10.0, 0.0), (11.0, 0.0), (12.5, 0.0), (20.0, 0.0), (21.0, 0.0), (22.5, 0.0)]),
        ("adv_equal_line_6pt", [(float(k), 0.0) for k in range(6)]),
        ("adv_unit_square", [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]),
        ("adv_two_equilat", [(0.0, 0.0), (1.0, 0.0), (0.5, 0.5 * sq3), (5.0, 0.0), (6.0, 0.0), (5.5, 0.5 * sq3)]),
        ("adv_reg_hexagon", [(math.cos(k * math.pi / 3.0), math.sin(k * math.pi / 3.0)) for k in range(6)]),
        ("adv_boundary_sep", [(0.0, 0.0), (1.0, 0.0), (0.5, 0.8), (2.000001, 0.0), (3.000001, 0.0), (2.500001, 0.8)]),
        ("adv_exact_tie_6pt", [(0.0, 0.0), (1.0, 0.0), (0.5, 0.8660254037844386), (2.0, 0.0), (3.0, 0.0), (2.5, 0.8660254037844386)]),
        ("adv_4_triples_12pt", [
            (0.0, 0.0), (0.2, 0.0), (0.1, 0.25),
            (2.0, 0.0), (2.2, 0.0), (2.1, 0.25),
            (0.0, 2.0), (0.2, 2.0), (0.1, 2.25),
            (2.0, 2.0), (2.2, 2.0), (2.1, 2.25),
        ]),
        ("adv_tiny_scale", [(x * 1e-4, y * 1e-4) for x, y in [(0, 0), (1, 0), (2.5, 0.2), (10, 0), (11, 0), (12.5, 0.2)]]),
        ("adv_huge_scale", [(x * 1e4, y * 1e4) for x, y in [(0, 0), (1, 0), (2.5, 0.2), (10, 0), (11, 0), (12.5, 0.2)]]),
    ]
    for name, pts in adv:
        clouds.append((name, pts))

    tot_edges = 0
    tot_sl3 = 0
    tot_active = 0
    tot_overlaps = 0
    tot_edge_viols = 0
    tot_mm_viols = 0
    tot_both_pos = 0
    tot_one_pos = 0
    planted_viol_clouds = 0
    max_excess = -math.inf

    for tag, pts in clouds:
        res = eval_cloud_edmonds_2d(pts, a, b0, omit_two_blossom_guard=False)
        tot_edges += res["edges"]
        tot_sl3 += res["n_sl3"]
        tot_active += res["n_active_blossoms"]
        tot_overlaps += res["overlaps"]
        tot_edge_viols += res["edge_viols"]
        tot_mm_viols += res["mm_viol"]
        tot_both_pos += res["both_pos_cross"]
        tot_one_pos += res["one_pos_cross"]
        if res["max_edge_excess"] > max_excess:
            max_excess = res["max_edge_excess"]
        if tag in ("adv_unit_square", "adv_reg_hexagon", "adv_equal_line_6pt"):
            must(res["n_sl3"] == 0, f"Expected 0 SL3 clusters on {tag}, got {res['n_sl3']}")
        if tag == "adv_two_equilat":
            must(res["n_sl3"] == 2 and res["n_active_blossoms"] == 2 and res["both_pos_cross"] == 9,
                 f"Unexpected two-equilateral stats: {res}")
        if tag == "adv_4_triples_12pt":
            must(res["n_sl3"] == 4 and res["n_active_blossoms"] == 4, f"Unexpected 4-triple stats: {res}")

        res_bad = eval_cloud_edmonds_2d(pts, a, b0, omit_two_blossom_guard=True)
        if res_bad["edge_viols"] > 0:
            planted_viol_clouds += 1

    must(tot_overlaps == 0, f"Disjointness overlaps detected: {tot_overlaps}")
    must(tot_edge_viols == 0, f"Edge dual violations detected: {tot_edge_viols}")
    must(tot_mm_viols == 0, f"Exact MinMatch violations detected: {tot_mm_viols}")
    must(tot_both_pos >= 500, f"Expected >= 500 active both-positive crossing edges, got {tot_both_pos}")
    must(planted_viol_clouds >= 50, f"Planted two-blossom bug caught on too few clouds: {planted_viol_clouds}")

    print(f"[PASS] Part 1: Finite 2D Point-Cloud Edmonds Audit ({len(clouds)} clouds: 500 even + 50 odd + 11 adv)")
    print(f"       Total edges checked        = {tot_edges} (0 edge violations, max excess = {max_excess:.3e})")
    print(f"       Exact bitmask-DP MinMatch  = 0 violations across all {len(clouds)} clouds")
    print(f"       SL3 clusters / active      = {tot_sl3} / {tot_active} (0 disjointness overlaps)")
    print(f"       Active crossing edges      = {tot_both_pos} both-positive, {tot_one_pos} one-positive")
    print(f"       Planted 2-blossom bug NC   = CAUGHT on {planted_viol_clouds}/{len(clouds)} clouds")
    return {
        "clouds": len(clouds),
        "edges": tot_edges,
        "sl3": tot_sl3,
        "active_blossoms": tot_active,
        "both_pos_cross": tot_both_pos,
        "one_pos_cross": tot_one_pos,
        "planted_caught": planted_viol_clouds,
    }


# ---------------------------------------------------------------------------
# Part 2: Independent verification of ALL tables, monotonicity lemmas & helpers
# ---------------------------------------------------------------------------

def exact_inter_float(r1, r2, d):
    if r1 <= 0.0 or r2 <= 0.0 or d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return min(r1, r2) ** 2
    W = max(0.0, (d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (r1 + r2 - d))
    sqW = math.sqrt(W)
    # Use atan2(sqW, 2*d*r*u) to avoid catastrophic acos cancellation near tangency (u -> +/- 1)
    a1 = math.atan2(sqW, d * d + r1 * r1 - r2 * r2)
    a2 = math.atan2(sqW, d * d + r2 * r2 - r1 * r1)
    val = (r1 * r1 * a1 + r2 * r2 * a2 - 0.5 * sqW) / math.pi
    return max(0.0, min(min(r1, r2) ** 2, val))


def exact_A_float(s, c):
    return max(0.0, c * c - exact_inter_float(1.0, c, s))


def exact_1d_chord_area(xlo, xhi, chord_fn, nx=800):
    if xhi <= xlo:
        return 0.0
    dx = (xhi - xlo) / nx
    acc = 0.0
    for i in range(nx):
        acc += chord_fn(xlo + (i + 0.5) * dx)
    return acc * dx / math.pi


def run_part2_tables_and_geometry(a_frac, b0_frac):
    S = cert.S
    S2 = cert.S2
    rng = random.Random(1132026)

    # 2.1 pi bracket + isqrt / isqrt_ceil (exact 20-digit check; bracket is tighter than float64!)
    pi_lo, pi_hi = cert.bracket_pi()
    must(
        pi_lo < pi_hi
        and pi_lo > Fraction(31415926535897932384, 10 ** 19)
        and pi_hi < Fraction(31415926535897932385, 10 ** 19)
        and (pi_hi - pi_lo) < Fraction(1, 10 ** 18),
        "pi bracket failed",
    )
    pi_lo_fp = cert.frac_floor_fp(pi_lo)
    pi_hi_fp = cert.frac_ceil_fp(pi_hi)

    for n in list(range(2000)) + [rng.randint(0, 10 ** 34) for _ in range(8000)]:
        r = cert.isqrt(n)
        must(r == math.isqrt(n) and r * r <= n < (r + 1) * (r + 1), f"isqrt failed at {n}")
        rc = cert.isqrt_ceil(n)
        must((rc == 0 and n == 0) or ((rc - 1) * (rc - 1) < n <= rc * rc), f"isqrt_ceil failed at {n}")

    # 2.2 Trig & half-power lookup tables
    A_lo, A_hi, D_lo = cert.build_asin_table()
    C_lo, C_hi = cert.build_cos_table()
    F52_lo, F52_hi, M52_hi = cert.build_halfpow_table(5, cert.TAB52_STEP, cert.TAB52_MAX_Y)
    F72_lo, F72_hi, M72_hi = cert.build_halfpow_table(7, cert.TAB72_STEP, cert.TAB72_MAX_Y)
    F92_lo, F92_hi, M92_hi = cert.build_halfpow_table(9, cert.TAB92_STEP, cert.TAB92_MAX_Y)
    ops = cert.make_trig_and_area_ops(
        A_lo, A_hi, D_lo, C_lo, C_hi, pi_lo_fp, pi_hi_fp,
        cert.frac_floor_fp(pi_lo / Fraction(2)), cert.frac_ceil_fp(pi_hi / Fraction(2)),
    )
    asin_lb_half, asin_ub_half, cos_ub, acos_lo, acos_hi, acos_pair, inter_lo, inter_hi, A_lo_fn, A_hi_fn = ops

    # Unconditional exact integer verification of all 5 production tables
    cert.verify_asin_table(A_lo, A_hi, D_lo, pi_lo, pi_hi)
    cert.verify_cos_table(C_lo, C_hi, pi_lo_fp, pi_hi_fp)
    cert.verify_halfpow_table(5, cert.TAB52_STEP, cert.TAB52_MAX_Y, F52_lo, F52_hi, M52_hi, "f52")
    cert.verify_halfpow_table(7, cert.TAB72_STEP, cert.TAB72_MAX_Y, F72_lo, F72_hi, M72_hi, "f72")
    cert.verify_halfpow_table(9, cert.TAB92_STEP, cert.TAB92_MAX_Y, F92_lo, F92_hi, M92_hi, "f92")
    must(cert.COS_MAX_K * S >= cert.COS_STEP * pi_hi_fp, "COS table does not cover [0, pi_hi]")

    # Uniform + dense log-spaced acos checks near singular endpoints +/- 1
    acos_samples = [-S + (2 * S * i) // 20000 for i in range(20001)]
    for exp_d in range(1, 13):
        delta = max(1, S // (10 ** exp_d))
        acos_samples.extend([S - delta, -S + delta])
    for u_fp in acos_samples:
        if u_fp >= S // 2:
            ex = 2.0 * math.asin(math.sqrt((S - u_fp) / (2.0 * S)))
        elif u_fp <= -(S // 2):
            ex = math.pi - 2.0 * math.asin(math.sqrt((S + u_fp) / (2.0 * S)))
        else:
            ex = math.acos(u_fp / S)
        lo_v = acos_lo(u_fp)
        hi_v = acos_hi(u_fp)
        must(lo_v <= hi_v, f"acos bracket inverted at {u_fp}")
        must(lo_v / S <= ex + 1e-14 and hi_v / S >= ex - 1e-14, f"acos fail at u_fp={u_fp}")

    # Test asin_lb_half / asin_ub_half and cos_sin_exact_fp domain rejection > floor(pi*S)
    for k in range(0, 1001):
        v_fp = (S // 2) * k // 1000
        ex_as = math.asin(v_fp / S)
        must(asin_lb_half(v_fp) / S <= ex_as + 1e-13 and asin_ub_half(v_fp) / S >= ex_as - 1e-13, "asin_half fail")
    rejected_gt_pi = False
    try:
        cert.cos_sin_exact_fp(pi_lo_fp + 1)
    except ValueError:
        rejected_gt_pi = True
    must(rejected_gt_pi, "cos_sin_exact_fp failed to reject th_fp > floor(pi*S)")

    H2_8 = (S + 8 * cert.COS_STEP * cert.COS_STEP - 1) // (8 * cert.COS_STEP * cert.COS_STEP) + 2
    for i in range(10001):
        th_fp = (pi_lo_fp * i) // 10000
        th = th_fp / S
        c_ex, s_ex = math.cos(th), math.sin(th)
        clo, chi, slo, shi = cert.cos_sin_exact_fp(th_fp)
        must(clo <= chi and slo <= shi, f"cos_sin_exact inverted at {th_fp}")
        must(clo / S <= c_ex + 1e-14 and chi / S >= c_ex - 1e-14, f"cos_exact fail at {th}")
        must(slo / S <= s_ex + 1e-14 and shi / S >= s_ex - 1e-14, f"sin_exact fail at {th}")
        must(cos_ub(th_fp) / S >= c_ex - 1e-14, f"cos_ub fail at {th}")
        sc = th_fp * cert.COS_STEP
        k = sc // S
        if k >= cert.COS_MAX_K:
            k = cert.COS_MAX_K - 1
            rem = S
        else:
            rem = sc - k * S
        f_clo = max(-S, C_lo[k] + (rem * (C_lo[k + 1] - C_lo[k])) // S - H2_8)
        f_chi = min(S, C_hi[k] - ((rem * (C_hi[k] - C_hi[k + 1])) // S) + H2_8)
        must(f_clo <= f_chi, f"cos_fast inverted at {th_fp}")
        must(f_clo / S <= c_ex + 1e-14 and f_chi / S >= c_ex - 1e-14, f"cos_fast fail at {th}")

    # EXACT ZERO-SLACK INTEGER verification of f52/f72/f92 across boundary knots, midpoints, and tail!
    for p, F_lo, F_hi, M_hi, step, max_y, n_tab, ex_lo, ex_hi in [
        (5, F52_lo, F52_hi, M52_hi, cert.TAB52_STEP, cert.TAB52_MAX_Y, cert.TAB52_N, cert.f52_exact_lo, cert.f52_exact_hi),
        (7, F72_lo, F72_hi, M72_hi, cert.TAB72_STEP, cert.TAB72_MAX_Y, cert.TAB72_N, cert.f72_exact_lo, cert.f72_exact_hi),
        (9, F92_lo, F92_hi, M92_hi, cert.TAB92_STEP, cert.TAB92_MAX_Y, cert.TAB92_N, cert.f92_exact_lo, cert.f92_exact_hi),
    ]:
        S_pow = S ** (p + 2)
        test_ys = [
            0, 1, S // (2 * step), S // step,
            (n_tab - 1) * S // step, (n_tab - 1) * S // step + S // (2 * step),
            n_tab * S // step - 1, n_tab * S // step, n_tab * S // step + 1,
            (max_y + 20) * S,
        ]
        test_ys.extend(int(rng.uniform(0.0, max_y + 25.0) * S) for _ in range(5000))
        for y_fp in test_ys:
            sc = y_fp * step
            k = sc // S
            if k >= n_tab:
                lb = ex_lo(y_fp)
                ub = ex_hi(y_fp)
            else:
                lb = max(0, F_lo[k] - ((sc - k * S) * M_hi[k] + S - 1) // S)
                ub = F_hi[k] - ((sc - k * S) * (F_hi[k] - F_hi[k + 1])) // S
            denom_exact = (S + y_fp) ** p
            must(lb * lb * denom_exact <= S_pow <= ub * ub * denom_exact, f"EXACT integer f{p}2 bracket failed at y_fp={y_fp}")

    # 2.3 Circle intersection & A_tilde bounds (including d=0, coincident, internal/external tangency, extreme aspect)
    hard_circle_cases = [
        (S, S, 0), (2 * S, S, 0), (2 * S, S, S), (2 * S, S, 3 * S),
        (2 * S, S, S - 1), (2 * S, S, S + 1), (2 * S, S, 3 * S - 1), (2 * S, S, 3 * S + 1),
        (5 * S, S // 100, 5 * S), (S // 100, 5 * S, 5 * S),
    ]
    for r1f, r2f, df in hard_circle_cases:
        ex = exact_inter_float(r1f / S, r2f / S, df / S)
        lo_i = inter_lo(r1f, r2f, df)
        hi_i = inter_hi(r1f, r2f, df)
        must(lo_i <= hi_i, f"circle_inter inverted at {(r1f, r2f, df)}")
        must(lo_i / S <= ex + 1e-11 and hi_i / S >= ex - 1e-11, f"circle_inter hard case fail at {(r1f, r2f, df)}")
    for _ in range(10000):
        r1f = int(rng.uniform(0.05, 5.0) * S)
        r2f = int(rng.uniform(0.05, 5.0) * S)
        df = int(rng.uniform(0.0, (r1f + r2f) / S + 0.5) * S)
        ex = exact_inter_float(r1f / S, r2f / S, df / S)
        must(inter_lo(r1f, r2f, df) / S <= ex + 1e-12 and inter_hi(r1f, r2f, df) / S >= ex - 1e-12, "circle_inter fail")
        s_fp = int(rng.uniform(1.0, 5.0) * S)
        c_fp = int(rng.uniform(0.05, 4.5) * S)
        exA = exact_A_float(s_fp / S, c_fp / S)
        must(A_lo_fn(s_fp, c_fp) / S <= exA + 1e-12 and A_hi_fn(s_fp, c_fp) / S >= exA - 1e-12, "A_tilde fail")

    # 2.4 Geometric area helpers (all normalized by / pi; evaluated at exact quantized fixed-point inputs)
    for _ in range(300):
        b1_fp = int(rng.uniform(0.25, 0.95) * S)
        s0_fp = int(rng.uniform(1.01, 2.8) * S)
        c0_fp = int(rng.uniform(0.3, s0_fp / S) * S)
        u0_fp = int(rng.uniform(-0.95, 0.95) * S)
        b1, s0, c0, u0 = b1_fp / S, s0_fp / S, c0_fp / S, u0_fp / S
        v_lo = cert.slab_cut_tilde_lo(b1_fp, s0_fp, u0_fp, c0_fp, pi_hi_fp) / S
        zx, zy = s0 * u0, s0 * math.sqrt(max(0.0, 1.0 - u0 * u0))
        def ch_cut(x):
            if abs(x - 1.0) >= b1 or abs(x - zx) >= c0:
                return 0.0
            rb = math.sqrt(max(0.0, b1 * b1 - (x - 1.0) ** 2))
            rc = math.sqrt(max(0.0, c0 * c0 - (x - zx) ** 2))
            yl, yh = max(-rb, zy - rc), min(rb, zy + rc)
            if yh <= yl:
                return 0.0
            r0 = math.sqrt(max(0.0, 1.0 - x * x)) if abs(x) < 1.0 else 0.0
            ov = max(0.0, min(yh, r0) - max(yl, -r0))
            return max(0.0, (yh - yl) - ov)
        ex = exact_1d_chord_area(max(1.0 - b1, zx - c0), min(1.0 + b1, zx + c0), ch_cut, 600)
        must(v_lo <= ex + 2e-4, f"slab_cut_tilde_lo exceeded exact: {v_lo} > {ex}")

    for _ in range(300):
        rx_fp = int(rng.uniform(1.1, 3.2) * S)
        rz_fp = int(rng.uniform(1.1, 4.5) * S)
        s = rng.uniform(1.01, 2.8)
        th = rng.uniform(math.acos(1.0 / (2.0 * s)), math.pi)
        zx_fp = int(s * math.cos(th) * S)
        zy_fp = int(s * math.sin(th) * S)
        rx, rz, zx, zy = rx_fp / S, rz_fp / S, zx_fp / S, zy_fp / S
        ov_lo = cert.strip_3disc_blossom_ov_lo(rx_fp, rz_fp, zx_fp, zy_fp, pi_hi_fp, 10) / S
        def ch_blos(x):
            if abs(x - 1.0) >= rx or abs(x - zx) >= rz:
                return 0.0
            r2 = math.sqrt(max(0.0, rx * rx - (x - 1.0) ** 2))
            r3 = math.sqrt(max(0.0, rz * rz - (x - zx) ** 2))
            yl, yh = max(-r2, zy - r3), min(r2, zy + r3)
            if yh <= yl:
                return 0.0
            r1 = math.sqrt(max(0.0, rx * rx - x * x)) if x < rx else 0.0
            ov = max(0.0, min(yh, r1) - max(yl, -r1))
            return max(0.0, (yh - yl) - ov)
        ex = exact_1d_chord_area(max(0.5, 1.0 - rx, zx - rz), min(1.0 + rx, zx + rz), ch_blos, 600)
        must(ov_lo <= ex + 2e-4, f"strip_3disc_blossom_ov_lo exceeded exact: {ov_lo} > {ex}")

    # Verify inter3_01_eb_zc_lo + zero-inflation nested-ball inclusion B(z(s,th), c(x,s)) subset B(z(s1,th), c(x0,s1))
    a_fl = float(a_frac)
    b0_fl = float(b0_frac)
    for _ in range(300):
        x0 = rng.uniform(0.02, b0_fl - 0.02)
        x1 = x0 + rng.uniform(0.002, 0.015)
        b1 = 1.0 - x1 / a_fl
        b0_x = 1.0 - x0 / a_fl
        s0 = rng.uniform(1.01, 2.5)
        s1 = s0 + rng.uniform(0.01, 0.08)
        c1_hi = b0_x + (s1 - 1.0) / a_fl
        th = rng.uniform(0.6, math.pi)
        # Check nested ball inclusion on random (x, s) in [x0, x1] x [s0, s1]
        xr = rng.uniform(x0, x1)
        sr = rng.uniform(s0, s1)
        cr = (1.0 - xr / a_fl) + (sr - 1.0) / a_fl
        must(cr + (s1 - sr) <= c1_hi + 1e-12, "Nested-ball inclusion violated")
        # Check inter3_01_eb_zc_lo <= exact 3-disc intersection
        b1_fp, c1_fp = int(b1 * S), int(c1_hi * S)
        zx_fp, zy_fp = int(s1 * math.cos(th) * S), int(s1 * math.sin(th) * S)
        b1, c1_hi, zx, zy = b1_fp / S, c1_fp / S, zx_fp / S, zy_fp / S
        sub3 = cert.inter3_01_eb_zc_lo(b1_fp, c1_fp, zx_fp, zy_fp, pi_hi_fp, 10) / S
        def ch_i3(x):
            if abs(x) >= 1.0 or abs(x - 1.0) >= b1 or abs(x - zx) >= c1_hi:
                return 0.0
            r0 = math.sqrt(max(0.0, 1.0 - x * x))
            r1 = math.sqrt(max(0.0, b1 * b1 - (x - 1.0) ** 2))
            r2 = math.sqrt(max(0.0, c1_hi * c1_hi - (x - zx) ** 2))
            rm = min(r0, r1)
            return max(0.0, min(rm, zy + r2) - max(-rm, zy - r2))
        ex3 = exact_1d_chord_area(max(-1.0, 1.0 - b1, zx - c1_hi), min(1.0, 1.0 + b1, zx + c1_hi), ch_i3, 600)
        must(sub3 <= ex3 + 2e-4, f"inter3_01_eb_zc_lo exceeded exact: {sub3} > {ex3}")

    # 2.5 band_omega_area_lo, tri_rect_vol_hi_fp, min_chord_dist_lo_fp
    for _ in range(300):
        a1l = rng.uniform(0.1, 2.5)
        a1h = rng.uniform(a1l + 0.05, math.pi)
        a2l = rng.uniform(0.1, 2.5)
        a2h = rng.uniform(a2l + 0.05, math.pi)
        beta = rng.uniform(0.1, 2.8)
        om_lo = cert.band_omega_area_lo(int(a1l * S), int(a1h * S), int(a2l * S), int(a2h * S), int(beta * S), pi_lo_fp) / S
        # Independent numerical cross-check on 120x120 midpoint grid (both signs via x2 symmetry)
        ng = 120
        d1 = (a1h - a1l) / ng
        d2 = (a2h - a2l) / ng
        cnt = 0.0
        for i in range(ng):
            t1 = a1l + (i + 0.5) * d1
            for j in range(ng):
                t2 = a2l + (j + 0.5) * d2
                if abs(t1 - t2) >= beta:
                    cnt += 2.0
                d_opp = min(t1 + t2, 2.0 * math.pi - (t1 + t2))
                if d_opp >= beta:
                    cnt += 2.0
        ex_om = cnt * d1 * d2
        must(om_lo <= ex_om + 0.02 * (a1h - a1l) * (a2h - a2l) + 1e-3, f"band_omega_area_lo exceeded exact: {om_lo} > {ex_om}")

    for _ in range(2000):
        L = rng.uniform(0.2, 5.0)
        a0 = rng.uniform(0.0, L)
        a1 = rng.uniform(a0, L + 0.5)
        b0v = rng.uniform(0.0, L)
        b1v = rng.uniform(b0v, L + 0.5)
        vh = cert.tri_rect_vol_hi_fp(int(L * S), int(a0 * S), int(a1 * S), int(b0v * S), int(b1v * S)) / S
        F = lambda x, y: max(0.0, L - x - y) ** 3 / 6.0
        ex = F(a0, b0v) - F(a1, b0v) - F(a0, b1v) + F(a1, b1v)
        must(vh >= ex - 1e-9, f"tri_rect_vol_hi_fp underestimated: {vh} < {ex}")

    for _ in range(5000):
        s10_fp = int(rng.uniform(1.0, 4.0) * S)
        s11_fp = s10_fp + int(rng.uniform(0.01, 0.5) * S)
        s20_fp = int(rng.uniform(1.0, 4.0) * S)
        s21_fp = s20_fp + int(rng.uniform(0.01, 0.5) * S)
        c_fp = int(rng.uniform(-1.0, 1.0) * S)
        s10, s11, s20, s21, c_val = s10_fp / S, s11_fp / S, s20_fp / S, s21_fp / S, c_fp / S
        d_lo = cert.min_chord_dist_lo_fp(s10_fp, s11_fp, s20_fp, s21_fp, c_fp) / S
        # Check all 4 corners + analytic stationary edge points + 15 interior samples
        pts_test = [
            (s10, s20), (s10, s21), (s11, s20), (s11, s21),
            (s10, min(s21, max(s20, s10 * c_val))),
            (min(s11, max(s10, s20 * c_val)), s20),
        ]
        for _ in range(15):
            pts_test.append((rng.uniform(s10, s11), rng.uniform(s20, s21)))
        for sa, sb in pts_test:
            d_ex = math.sqrt(max(0.0, sa * sa + sb * sb - 2.0 * sa * sb * c_val))
            must(d_lo <= d_ex + 1e-11, f"min_chord_dist_lo_fp exceeded exact: {d_lo} > {d_ex}")

    # 2.6 Blossom radii (full continuum domain s in [1, 6], t in [0, 3.5]) + A_2D + u(x, s1, s2)
    an, ad = a_frac.numerator, a_frac.denominator
    bn, bd = b0_frac.numerator, b0_frac.denominator
    for _ in range(2500):
        s_fr = Fraction(rng.randint(1000, 6000), 1000)
        t_fr = Fraction(rng.randint(0, 3500), 1000)
        rx_fp, rz_fp = cert.blossom_radii_hi_fp(an, ad, bn, bd, cert.frac_floor_fp(s_fr), cert.frac_ceil_fp(s_fr), cert.frac_ceil_fp(t_fr))
        # Exact Fraction radii
        yz = min((Fraction(1) + a_frac) * s_fr / 2 - a_frac / 2, (Fraction(1) + b0_frac) * s_fr / 2)
        tx2 = Fraction(1) + 2 * t_fr
        bx_one = min(tx2 / (1 - b0_frac), (tx2 - a_frac) / (1 - a_frac))
        rx_ex = max(s_fr, tx2, bx_one)
        tz2 = 2 * (yz + t_fr)
        bz_one = min(tz2 / (1 - b0_frac), (tz2 - a_frac * s_fr) / (1 - a_frac))
        rz_ex = max(s_fr, tz2, bz_one)
        must(Fraction(rx_fp, S) >= rx_ex and Fraction(rz_fp, S) >= rz_ex, "blossom_radii_hi_fp underestimated exact Fraction")

    # 3-variable monotonicity of A_2D(rx, rz, sigma) for rx, rz >= sigma >= 1
    for _ in range(2000):
        s = rng.uniform(1.0, 4.0)
        rx = rng.uniform(s, s + 3.0)
        rz = rng.uniform(s, s + 4.0)
        A0 = 2 * rx * rx + rz * rz - exact_inter_float(rx, rx, 1.0) - exact_inter_float(rx, rz, s)
        eps = 1e-4
        must(2 * (rx + eps) ** 2 + rz * rz - exact_inter_float(rx + eps, rx + eps, 1.0) - exact_inter_float(rx + eps, rz, s) >= A0 - 1e-11, "A_2D not nondec in rx")
        must(2 * rx * rx + (rz + eps) ** 2 - exact_inter_float(rx, rx, 1.0) - exact_inter_float(rx, rz + eps, s) >= A0 - 1e-11, "A_2D not nondec in rz")
        must(2 * rx * rx + rz * rz - exact_inter_float(rx, rx, 1.0) - exact_inter_float(rx, rz, s + eps) >= A0 - 1e-11, "A_2D not nondec in sigma")

    # Exact monotonicity of u(x, s1, s2) for both M2_lo (lower bound) and M3_hi (upper bound)
    for _ in range(5000):
        x0 = rng.uniform(0.01, b0_fl - 0.02)
        x1 = x0 + rng.uniform(0.002, 0.02)
        m0 = 1.0 + x0 / (1.0 - a_fl)
        if m0 <= 1.04:
            continue
        s10 = rng.uniform(1.0, m0 - 0.03)
        s11 = min(m0 - 0.02, s10 + rng.uniform(0.005, 0.1))
        s20 = rng.uniform(s11, m0 - 0.01)
        s21 = min(m0, s20 + rng.uniform(0.005, 0.1))
        must(1.0 <= s10 <= s11 <= s20 <= s21 <= m0, "M2/M3 test box ordering violated")
        # M2 lower bound formula:
        c2_hi = (1.0 - x0 / a_fl) + (s21 - 1.0) / a_fl
        K = s21 * s21 - c2_hi * c2_hi
        if K <= s10 * s10:
            u_lb = (s10 * s10 + K) / (2.0 * s10 * s21)
        elif K >= s11 * s11:
            u_lb = (s11 * s11 + K) / (2.0 * s11 * s21)
        else:
            u_lb = math.sqrt(K) / s21
        # M3 upper bound formula:
        c2_lo = (1.0 - x1 / a_fl) + (s20 - 1.0) / a_fl
        ua = (s10 * s10 + s20 * s20 - c2_lo * c2_lo) / (2.0 * s10 * s20)
        ub = (s11 * s11 + s20 * s20 - c2_lo * c2_lo) / (2.0 * s11 * s20)
        u_ub = max(ua, ub)
        for _ in range(5):
            xr = rng.uniform(x0, x1)
            sa = rng.uniform(s10, s11)
            sb = rng.uniform(s20, s21)
            cs = (1.0 - xr / a_fl) + (sb - 1.0) / a_fl
            u_ex = (sa * sa + sb * sb - cs * cs) / (2.0 * sa * sb)
            must(u_lb <= u_ex + 1e-12, f"u12_lo M2 violated: {u_lb} > {u_ex}")
            must(u_ub >= u_ex - 1e-12, f"uij_hi M3 violated: {u_ub} < {u_ex}")

    # 2.7 Exact rational degree-3 Bonferroni polynomial verification for ALL K in [5, 25]
    for K in range(5, 26):
        c2, c3, _ = cert.select_optimal_bonf3_coeffs(K, Fraction(1, 20), Fraction(1, 30))
        for N in range(K + 1):
            poly = Fraction(1) - N + c2 * N * (N - 1) - c3 * N * (N - 1) * (N - 2)
            must(poly <= (Fraction(1) if N == 0 else Fraction(0)), f"Bonf3 poly failed at K={K}, N={N}")

    print("[PASS] Part 2: All lookup tables, monotonicity theorems, and geometric helpers verified (0 violations)")


# ---------------------------------------------------------------------------
# Part 3: Orthogonal 2D Torus MC + Float Continuum + Witness JSON Audit
# ---------------------------------------------------------------------------

def run_part3_continuum_and_witness(a_frac, b0_frac):
    a = float(a_frac)
    b0 = float(b0_frac)

    # 3.1 Load witness JSON & verify SHA-256 parity + pure 7-bit ASCII
    script_path = os.path.abspath(os.path.join(HERE, "certify_113a_blossom.py"))
    witness_path = os.path.abspath(os.path.join(HERE, "witness_113a_blossom.json"))
    must(os.path.abspath(cert.__file__) == script_path, "Imported cert module path mismatch")
    with open(script_path, "rb") as f:
        raw_script = f.read()
        script_sha = hashlib.sha256(raw_script).hexdigest()
    must(all(b < 128 for b in raw_script), "certify_113a_blossom.py contains non-ASCII bytes")
    with open(witness_path, "rb") as f:
        raw_wit = f.read()
    must(all(b < 128 for b in raw_wit), "witness_113a_blossom.json contains non-ASCII bytes")
    wit = json.loads(raw_wit.decode("ascii"))
    must(wit["verifier_sha256"] == script_sha, "Witness verifier_sha256 mismatch")
    must(wit["result"]["certified"] is True, "Witness not certified")
    must(Fraction(wit["result"]["a"]) == a_frac and Fraction(wit["result"]["b0"]) == b0_frac,
         "Witness (a, b0) parameter mismatch")
    must(len(wit["positive_controls"]) >= 2 and all(pc["passed"] for pc in wit["positive_controls"]),
         "Positive controls incomplete")
    must(
        len(wit["negative_controls"]) == 15
        and all(nc["rejected"] and nc["expected_match"] in nc["error"] for nc in wit["negative_controls"]),
        "Label-matched negative controls incomplete",
    )
    # Verify exact pi bracket ordering from witness JSON
    pi_lo_w = Fraction(wit["result"]["constants"]["pi_lo"])
    pi_hi_w = Fraction(wit["result"]["constants"]["pi_hi"])
    must(
        pi_lo_w < Fraction(31415926535897932384626433832795028841971693993751, 10 ** 49) < pi_hi_w,
        "Witness pi bracket invalid",
    )
    # Independently verify EVERY per-slice Bonferroni degree-3 polynomial in exact Fraction arithmetic!
    for sl in wit["result"]["bonf3_slices"]:
        K_s = int(sl["K_hi"])
        c2_s = Fraction(sl["c2"])
        c3_s = Fraction(sl["c3"])
        must(K_s >= 5 and c2_s > 0 and c3_s >= 0, f"Invalid Bonf3 slice coeffs: {sl}")
        for N in range(K_s + 1):
            poly = Fraction(1) - N + c2_s * N * (N - 1) - c3_s * N * (N - 1) * (N - 2)
            must(poly <= (Fraction(1) if N == 0 else Fraction(0)), f"Witness Bonf3 poly failed at N={N}: {sl}")
    comp = wit["result"]["components"]
    c_base_fr = Fraction(comp["C_base_only_lo"])
    c_cut_fr = Fraction(comp["C_cut_gain_lo"])
    c_bonf3_fr = Fraction(comp["C_bonf3_gain_lo"])
    c_vert_fr = Fraction(comp["C_vert_total_lo"])
    c_blos_fr = Fraction(comp["C_blossom_hybrid_lo"])
    c_tot_fr = Fraction(comp["C_total_lo"])
    must(c_tot_fr > Fraction(2764, 10000), f"Certified bound {c_tot_fr} not strictly > 0.2764")
    # Independently verify exact unrounded rational C_total_lo and its SHA-256 digest!
    exact_num = int(comp["C_total_lo_exact_num"])
    exact_den = int(comp["C_total_lo_exact_den"])
    exact_fr = Fraction(exact_num, exact_den)
    exact_str = f"{exact_num}/{exact_den}"
    must(
        hashlib.sha256(exact_str.encode("ascii")).hexdigest() == comp["C_total_lo_exact_sha256"],
        "Exact rational C_total_lo SHA-256 mismatch",
    )
    must(exact_fr > Fraction(2764, 10000), f"Exact rational {exact_fr} not > 2764/10000")
    must(c_tot_fr <= exact_fr < c_tot_fr + Fraction(1, 10 ** 10), "Displayed 10d floor disagrees with exact rational")
    # Reconcile additive component truncations (each 10-digit floor loses < 1e-10)
    must(abs((c_base_fr + c_cut_fr + c_bonf3_fr) - c_vert_fr) <= Fraction(3, 10 ** 10), "Vertex component sum mismatch")
    must(abs((c_vert_fr + c_blos_fr) - c_tot_fr) <= Fraction(2, 10 ** 10), "Total component sum mismatch")
    c_base_cert = float(c_base_fr)
    c_vert_cert = float(c_vert_fr)
    c_blos2d_cert = float(Fraction(comp["C_blossom_2d_lo"]))
    c_blos3d_cert = float(c_blos_fr)
    c_tot_cert = float(c_tot_fr)

    # 3.2 Orthogonal float continuum check for C_base and C_blossom_2d
    nx = 300
    dx = b0 / nx
    Imain = 0.0
    Ibase = 0.0
    for ix in range(nx):
        x = (ix + 0.5) * dx
        b = 1.0 - x / a
        B = exact_A_float(1.0, b)
        Imain += (1.0 - (1.0 + B) ** (-1.5)) * dx
        mx = 1.0 + x / (1.0 - a)
        ns = 300
        ds = (mx - 1.0) / ns
        for js in range(ns):
            s = 1.0 + (js + 0.5) * ds
            c = b + (s - 1.0) / a
            u0 = max(-1.0, min(1.0, (s * s + 1.0 - c * c) / (2.0 * s)))
            A = exact_A_float(s, c)
            Ibase += 3.0 * (1.0 - math.acos(u0) / math.pi) * s * ((1.0 + A) ** (-2.5) - (1.0 + A + B) ** (-2.5)) * ds * dx
    c_base_cont = 0.25 * (1.0 + Imain - Ibase)
    must(c_base_cert < c_base_cont, f"C_base inversion: {c_base_cert} >= {c_base_cont}")

    # Orthogonal continuum 2D blossom envelope
    ns_b = 120
    nt_b = 120
    ds_b = (6.0 - 1.0) / ns_b
    dt_b = 3.5 / nt_b
    blos_2d_cont = 0.0
    for isig in range(ns_b):
        s = 1.0 + (isig + 0.5) * ds_b
        ang = math.pi + 2.0 * math.asin(0.5 / s)
        yz = min(0.5 * ((1.0 + a) * s - a), 0.5 * (1.0 + b0) * s)
        for it in range(nt_b):
            t = (it + 0.5) * dt_b
            tx2 = 1.0 + 2.0 * t
            rx = max(s, tx2, min(tx2 / (1.0 - b0), (tx2 - a) / (1.0 - a)))
            tz2 = 2.0 * (yz + t)
            rz = max(s, tz2, min(tz2 / (1.0 - b0), (tz2 - a * s) / (1.0 - a)))
            A2d = 2.0 * rx * rx + rz * rz - exact_inter_float(rx, rx, 1.0) - exact_inter_float(rx, rz, s)
            blos_2d_cont += (0.75 / math.pi) * ang * s * (A2d ** (-2.5)) * ds_b * dt_b
    must(c_blos2d_cert < blos_2d_cont, f"C_blossom_2d inversion: {c_blos2d_cert} >= {blos_2d_cont}")

    # 3.3 Independent 2D periodic torus Monte Carlo (120 seeds x 400 pts = 48,000 vertices)
    rng = random.Random(20260405)
    N = 400
    L = math.sqrt(float(N))
    half_L = 0.5 * L
    seeds = 120
    def torus_dist(i_idx, j_idx, xs_arr, ys_arr):
        dx_t = abs(xs_arr[i_idx] - xs_arr[j_idx])
        if dx_t > half_L:
            dx_t = L - dx_t
        dy_t = abs(ys_arr[i_idx] - ys_arr[j_idx])
        if dy_t > half_L:
            dy_t = L - dy_t
        return math.hypot(dx_t, dy_t)

    seed_y = []
    seed_z = []
    seed_tot = []
    for _ in range(seeds):
        xs = [rng.uniform(0.0, L) for _ in range(N)]
        ys = [rng.uniform(0.0, L) for _ in range(N)]
        nbrs = [[] for _ in range(N)]
        r_nn = [math.inf] * N
        nn1 = [-1] * N
        for i in range(N):
            xi, yi = xs[i], ys[i]
            for j in range(i + 1, N):
                dx_t = abs(xi - xs[j])
                if dx_t > half_L:
                    dx_t = L - dx_t
                if dx_t > 4.5:
                    continue
                dy_t = abs(yi - ys[j])
                if dy_t > half_L:
                    dy_t = L - dy_t
                if dy_t > 4.5:
                    continue
                d = math.hypot(dx_t, dy_t)
                if d < 4.5:
                    nbrs[i].append((j, d))
                    nbrs[j].append((i, d))
                    if d < r_nn[i]:
                        r_nn[i], nn1[i] = d, j
                    if d < r_nn[j]:
                        r_nn[j], nn1[j] = d, i
        # Total fallback if any vertex had no neighbor within 4.5
        for i in range(N):
            if not nbrs[i]:
                for j in range(N):
                    if j != i:
                        d = torus_dist(i, j, xs, ys)
                        nbrs[i].append((j, d))
                        if d < r_nn[i]:
                            r_nn[i], nn1[i] = d, j
        y_v = [0.0] * N
        for i in range(N):
            hi = min(d - a * r_nn[j] for j, d in nbrs[i])
            y_v[i] = min(0.5 * (a * r_nn[i] + hi), 0.5 * (1.0 + b0) * r_nn[i])

        z_acc = 0.0
        for i in range(N):
            j = nn1[i]
            if j <= i or nn1[j] != i:
                continue
            dmap = {}
            for q, d in nbrs[i]:
                if q != j:
                    dmap[q] = d
            for q, d in nbrs[j]:
                if q != i and (q not in dmap or d < dmap[q]):
                    dmap[q] = d
            if not dmap:
                for q in range(N):
                    if q != i and q != j:
                        dmap[q] = min(torus_dist(i, q, xs, ys), torus_dist(j, q, xs, ys))
            k = min(dmap, key=dmap.get)
            d_int = dmap[k]
            Tset = {i, j, k}
            r_out = math.inf
            r_out_u = {}
            for u in Tset:
                cands_out = [d for q, d in nbrs[u] if q not in Tset]
                ro = min(cands_out) if cands_out else min(torus_dist(u, q, xs, ys) for q in range(N) if q not in Tset)
                r_out_u[u] = ro
                if ro < r_out:
                    r_out = ro
            if d_int < r_out:
                zv = min(
                    min(
                        0.5 * r_out_u[u],
                        max(0.5 * (1.0 - b0) * r_out_u[u], 0.5 * (1.0 - a) * r_out_u[u] + 0.5 * a * r_nn[u]),
                    )
                    - y_v[u]
                    for u in Tset
                )
                if zv > 0.0:
                    z_acc += zv

        sy = sum(y_v) / N
        sz = z_acc / N
        seed_y.append(sy)
        seed_z.append(sz)
        seed_tot.append(sy + sz)

    mc_y = sum(seed_y) / seeds
    mc_z = sum(seed_z) / seeds
    mc_tot = sum(seed_tot) / seeds
    se_y = math.sqrt(sum((v - mc_y) ** 2 for v in seed_y) / (seeds * (seeds - 1)))
    se_z = math.sqrt(sum((v - mc_z) ** 2 for v in seed_z) / (seeds * (seeds - 1)))
    se_tot = math.sqrt(sum((v - mc_tot) ** 2 for v in seed_tot) / (seeds * (seeds - 1)))
    must(c_vert_cert < mc_y, f"Vertex dual exceeded torus MC: {c_vert_cert} >= {mc_y} +/- {se_y}")
    must(c_blos3d_cert < mc_z - 2.0 * se_z, f"Blossom dual exceeded torus MC: {c_blos3d_cert} >= {mc_z} - 2*{se_z}")
    must(c_tot_cert < mc_tot, f"Total dual exceeded torus MC: {c_tot_cert} >= {mc_tot} +/- {se_tot}")

    print(f"[PASS] Part 3: Continuum, 2D Torus MC ({seeds}x{N}={seeds * N:,} vertices), & Witness SHA-256 Audit")
    print(f"       C_base:      certified {c_base_cert:.7f} < continuum {c_base_cont:.7f}")
    print(f"       C_vert:      certified {c_vert_cert:.7f} < torus MC  {mc_y:.7f} +/- {se_y:.6f} (SE)")
    print(f"       C_blos_2d:   certified {c_blos2d_cert:.7f} < continuum {blos_2d_cont:.7f}")
    print(f"       C_blos_hyb:  certified {c_blos3d_cert:.7f} < torus MC  {mc_z:.7f} +/- {se_z:.6f} (1/N sum z_T)")
    print(f"       C_total:     certified {c_tot_cert:.7f} < torus MC  {mc_tot:.7f} +/- {se_tot:.6f} (SE)")
    print(f"       Witness SHA-256 parity: PASS ({script_sha[:16]}...)")
    return {
        "c_base_cont": c_base_cont,
        "blos_2d_cont": blos_2d_cont,
        "mc_y": mc_y,
        "mc_z": mc_z,
        "mc_tot": mc_tot,
    }


def main():
    t0 = time.time()
    a_frac = Fraction(17, 20)
    b0_frac = Fraction(1, 2)
    run_part1_finite_clouds(float(a_frac), float(b0_frac))
    run_part2_tables_and_geometry(a_frac, b0_frac)
    run_part3_continuum_and_witness(a_frac, b0_frac)
    print(f"\nALL INDEPENDENT AUDIT CHECKS PASSED (0 violations) in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
