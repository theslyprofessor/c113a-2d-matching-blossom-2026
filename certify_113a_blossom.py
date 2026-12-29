#!/usr/bin/env python3
"""Zero-float exact integer verifier for a new world-record lower bound on C_113a
(planar random Euclidean minimum matching constant) combining:
  1. Capped Eriksson vertex dual y_v = min((a*r_v + h_v)/2, ((1 + b0)/2)*r_v)
  2. Exact 3-disc overlap sharpening (multi-slab Cauchy-Schwarz tangent trapezoids)
  3. Exact finite-support Optimal 3rd-Order Bonferroni:
       1_{N=0} >= 1 - N + c2*N*(N-1) - c3*N*(N-1)*(N-2)  for all 0 <= N <= K(b)
     with exact V_cut-level shell lower bound on M2 = E[R * 1_W * N(N-1)] / (1/2)
     and exact 6-ordering gap-split simplex upper bound on M3 = E[R * 1_W * N(N-1)(N-2)] / (1/2)
  4. Pairwise-disjoint Single-Linkage 3-Clusters T_SL3(V) + Separable Edmonds Odd-Cut
     Blossom Dual z_T >= 0 with exact 3-disc blossom union area envelope in R^2.

ZERO float literals, ZERO math import, ZERO assert statements (enforced under
`python3 -B -O -I -S -W error` and `ast-zero-float-check.py`).
"""

import hashlib
import json
import os
import sys
import time
from fractions import Fraction

# Fixed-point scale: 10^15 gives 15 decimal digits with fast exact integer arithmetic.
S = 10 ** 15
S2 = S * S

# Verified lookup table parameters.
ASIN_STEP = 4096
ASIN_N = ASIN_STEP // 2  # covers [0, 1/2] exactly

COS_STEP = 2048
COS_MAX_K = 6440  # 6440 / 2048 = 3.14453125 > pi

TAB52_STEP = 512
TAB52_MAX_Y = 48
TAB52_N = TAB52_MAX_Y * TAB52_STEP

TAB72_STEP = 256
TAB72_MAX_Y = 80
TAB72_N = TAB72_MAX_Y * TAB72_STEP

TAB92_STEP = 128
TAB92_MAX_Y = 80
TAB92_N = TAB92_MAX_Y * TAB92_STEP


# ---------------------------------------------------------------------------
# Fail-closed check helper (ZERO assert statements so -O never strips checks!)
# ---------------------------------------------------------------------------

def check(cond, msg):
    if not cond:
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Pure-integer exact roots and fixed-point rounding (ZERO math, ZERO float)
# ---------------------------------------------------------------------------

# 10-bit exact integer ceiling-sqrt seed table for fast 3-iteration Newton isqrt (ZERO float)
def _build_isqrt_seed():
    tbl = [0] * 1024
    r = 0
    for k in range(1024):
        while r * r < k:
            r += 1
        tbl[k] = r
    return tbl


_ISQRT_SEED = _build_isqrt_seed()


def isqrt(n):
    """Exact floor integer square root: r^2 <= n < (r + 1)^2 (seeded Newton, ZERO float)."""
    if n < 0:
        raise ValueError("isqrt of negative integer")
    if n < 1024:
        r = _ISQRT_SEED[n]
        return r if r * r == n else r - 1
    bl = n.bit_length()
    half_shift = (bl - 9) >> 1
    x = (_ISQRT_SEED[n >> (half_shift << 1)] + 1) << half_shift
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def isqrt_ceil(n):
    """Exact ceil integer square root: 0 if n == 0, else (r - 1)^2 < n <= r^2."""
    if n <= 0:
        if n < 0:
            raise ValueError("isqrt_ceil of negative integer")
        return 0
    r = isqrt(n)
    return r if r * r == n else r + 1


def frac_floor_fp(fr):
    """Exact floor of Fraction fr * S."""
    return (fr.numerator * S) // fr.denominator


def frac_ceil_fp(fr):
    """Exact ceil of Fraction fr * S."""
    return -((-(fr.numerator * S)) // fr.denominator)


def fmt_frac(fr, digits):
    """Exact downward (floor) decimal formatting of Fraction fr to `digits` places (ZERO float)."""
    scale = 10 ** digits
    val = (fr.numerator * scale) // fr.denominator
    neg = val < 0
    if neg:
        val = -val
    ip = val // scale
    fp = val % scale
    sign = "-" if neg else ""
    return f"{sign}{ip}.{fp:0{digits}d}"


def fmt_frac_ceil(fr, digits):
    """Exact upward (ceiling) decimal formatting of Fraction fr to `digits` places (ZERO float)."""
    scale = 10 ** digits
    val = -((-(fr.numerator * scale)) // fr.denominator)
    neg = val < 0
    if neg:
        val = -val
    ip = val // scale
    fp = val % scale
    sign = "-" if neg else ""
    return f"{sign}{ip}.{fp:0{digits}d}"


# ---------------------------------------------------------------------------
# Self-contained exact rational bracket for pi (Machin alternating series)
# ---------------------------------------------------------------------------

def bracket_atan_recip(m, pairs):
    """Exact alternating-series bracket (lo, hi) for arctan(1/m), integer m >= 2."""
    m2 = m * m
    pow_m = m
    total = Fraction(0)
    for k in range(2 * pairs):
        term = Fraction(1, (2 * k + 1) * pow_m)
        if k % 2 == 0:
            total += term
        else:
            total -= term
        pow_m *= m2
    lo = total
    hi = total + Fraction(1, (4 * pairs + 1) * pow_m)
    check(lo < hi, "atan bracket invariant failed")
    return lo, hi


def bracket_pi():
    """Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239), exact Fraction bracket."""
    a5_lo, a5_hi = bracket_atan_recip(5, 16)
    a239_lo, a239_hi = bracket_atan_recip(239, 6)
    pi_lo = 16 * a5_lo - 4 * a239_hi
    pi_hi = 16 * a5_hi - 4 * a239_lo
    check(pi_lo < pi_hi, "pi bracket ordering failed")
    check(pi_lo > Fraction(314159265358979323, 10 ** 17), "pi_lo too small")
    check(pi_hi < Fraction(314159265358979324, 10 ** 17), "pi_hi too large")
    return pi_lo, pi_hi


# ---------------------------------------------------------------------------
# Exact verified lookup table for arcsin on [0, 1/2] -> acos on [-1, 1]
# ---------------------------------------------------------------------------

def build_asin_table():
    """Build exact fixed-point table for arcsin(v) on v in [0, 1/2], step 1/ASIN_STEP."""
    P = 10 ** 22
    scale_down = P // S
    M_TERMS = 30
    den2 = ASIN_STEP * ASIN_STEP

    A_lo = [0] * (ASIN_N + 1)
    A_hi = [0] * (ASIN_N + 1)
    D_lo = [0] * (ASIN_N + 1)

    for k in range(ASIN_N + 1):
        k2 = k * k
        t_lo = (P * k) // ASIN_STEP
        t_hi = (P * k + ASIN_STEP - 1) // ASIN_STEP
        sum_lo = t_lo
        sum_hi = t_hi
        for n in range(1, M_TERMS):
            num_m = (2 * n - 1) * k2
            den_m = (2 * n) * den2
            t_lo = (t_lo * num_m) // den_m
            t_hi = (t_hi * num_m + den_m - 1) // den_m
            odd = 2 * n + 1
            sum_lo += t_lo // odd
            sum_hi += (t_hi + odd - 1) // odd
        rem_den = (den2 - k2) * (2 * M_TERMS + 1)
        rem_hi = (t_hi * k2 + rem_den - 1) // rem_den
        sum_hi += rem_hi

        alo = sum_lo // scale_down
        ahi = (sum_hi + scale_down - 1) // scale_down
        check(alo <= ahi, f"asin bracket failed at k={k}")
        A_lo[k] = alo
        A_hi[k] = ahi

        D = den2 - k2
        d_lo = isqrt(S2 // D)
        check(d_lo * d_lo * D <= S2, f"asin slope bound failed at k={k}")
        D_lo[k] = d_lo

    check(A_lo[0] == 0 and A_hi[0] == 0, "asin(0) must be 0")
    return A_lo, A_hi, D_lo


# ---------------------------------------------------------------------------
# Exact verified cosine table on [0, pi] (alternating Taylor series)
# ---------------------------------------------------------------------------

# Exact floor(pi * S) = 3141592653589793 < pi * S (verified against bracket_pi below)
PI_FLOOR_EXACT_FP = 3141592653589793


def cos_sin_exact_fp(th_fp):
    """Exact fixed-point (cos_lo, cos_hi, sin_lo, sin_hi) for 0 <= th_fp <= floor(pi*S)
    via 14 pairs of alternating Maclaurin series (28 terms, tail < 10^-20).
    Because th <= pi strictly on the accepted domain, sin(th) >= 0 holds unconditionally.
    """
    check(0 <= th_fp <= PI_FLOOR_EXACT_FP, "angle out of range [0, floor(pi*S)] for cos_sin_exact_fp")
    P = 10 ** 22
    scale_down = P // S
    th_p = th_fp * scale_down
    th2_hi = (th_p * th_p + P - 1) // P
    th2_lo = (th_p * th_p) // P

    # cos(x) = sum_{n=0}^{2*M-1} (-1)^n x^(2n) / (2n)!
    # Alternating series: even n adds (use lo for lower sum, hi for upper sum),
    # odd n subtracts (use hi for lower sum, lo for upper sum);
    # stopping at odd term 2*M-1 gives strict LOWER bound, adding next even term 2*M gives strict UPPER bound!
    # Check monotonicity of terms: x <= 3.2 => x^2/(2n*(2n-1)) < 1 for n >= 3 (3.2^2/30 < 0.35 < 1)!
    M_PAIRS = 14
    t_lo = P
    t_hi = P
    c_lo = P
    c_hi = P
    for n in range(1, 2 * M_PAIRS):
        fac = (2 * n - 1) * (2 * n)
        t_lo = (t_lo * th2_lo) // (P * fac)
        t_hi = (t_hi * th2_hi + P * fac - 1) // (P * fac)
        if n % 2 == 1:
            c_lo -= t_hi
            c_hi -= t_lo
        else:
            c_lo += t_lo
            c_hi += t_hi
    # Next even term n = 2*M_PAIRS:
    n_end = 2 * M_PAIRS
    fac_end = (2 * n_end - 1) * (2 * n_end)
    t_end_hi = (t_hi * th2_hi + P * fac_end - 1) // (P * fac_end)
    c_hi += t_end_hi

    cos_lo = c_lo // scale_down
    cos_hi = (c_hi + scale_down - 1) // scale_down
    if cos_lo < -S:
        cos_lo = -S
    if cos_hi > S:
        cos_hi = S
    check(cos_lo <= cos_hi, "cos_exact_fp bracket inverted")

    # sin(x) >= 0 on [0, pi]: use alternating series similarly
    s_t_lo = th_p
    s_t_hi = th_p
    s_lo = th_p
    s_hi = th_p
    for n in range(1, 2 * M_PAIRS):
        fac = (2 * n) * (2 * n + 1)
        s_t_lo = (s_t_lo * th2_lo) // (P * fac)
        s_t_hi = (s_t_hi * th2_hi + P * fac - 1) // (P * fac)
        if n % 2 == 1:
            s_lo -= s_t_hi
            s_hi -= s_t_lo
        else:
            s_lo += s_t_lo
            s_hi += s_t_hi
    fac_s_end = (2 * n_end) * (2 * n_end + 1)
    s_end_hi = (s_t_hi * th2_hi + P * fac_s_end - 1) // (P * fac_s_end)
    s_hi += s_end_hi

    sin_lo = s_lo // scale_down
    sin_hi = (s_hi + scale_down - 1) // scale_down
    if sin_lo < 0:
        sin_lo = 0
    if sin_hi > S:
        sin_hi = S
    check(sin_lo <= sin_hi, "sin_exact_fp bracket inverted")
    return cos_lo, cos_hi, sin_lo, sin_hi


def build_cos_table():
    """Build exact fixed-point table C_lo[k] <= S*cos(k/COS_STEP) <= C_hi[k] on k = 0..COS_MAX_K.
    Because cos is strictly decreasing on [0, pi], for any th in [k/COS_STEP, (k+1)/COS_STEP] subset [0, pi]
    we have cos(th) <= C_hi[k] / S.
    """
    P = 10 ** 20
    scale_down = P // S
    den2 = COS_STEP * COS_STEP
    M_PAIRS = 12  # 12 pairs (24 terms; degree-48 tail: (3.15)^48 / 48! < 7e-38)

    C_hi = [0] * (COS_MAX_K + 1)
    C_lo = [0] * (COS_MAX_K + 1)
    C_hi[0] = S
    C_lo[0] = S

    for k in range(1, COS_MAX_K + 1):
        k2 = k * k
        t_lo = P
        t_hi = P
        s_lo = P
        s_hi = P
        for n in range(1, 2 * M_PAIRS):
            d = den2 * (2 * n - 1) * (2 * n)
            t_lo = (t_lo * k2) // d
            t_hi = (t_hi * k2 + d - 1) // d
            if n % 2 == 1:
                s_lo -= t_hi
                s_hi -= t_lo
            else:
                s_lo += t_lo
                s_hi += t_hi
        d_end = den2 * (4 * M_PAIRS - 1) * (4 * M_PAIRS)
        t_end = (t_hi * k2 + d_end - 1) // d_end
        s_hi += t_end

        clo = s_lo // scale_down
        chi = (s_hi + scale_down - 1) // scale_down
        if clo < -S:
            clo = -S
        if chi > S:
            chi = S
        check(clo <= chi, f"cos table inverted at k={k}")
        C_lo[k] = clo
        C_hi[k] = chi
    return C_lo, C_hi


# ---------------------------------------------------------------------------
# Exact verified lookup tables for f_{p/2}(y) = (1 + y)^(-p/2)
# ---------------------------------------------------------------------------

def verify_asin_table(A_lo, A_hi, D_lo, pi_lo, pi_hi):
    """Unconditionally verify arcsin table lengths, monotonicity, endpoints, and exact slope bounds."""
    check(len(A_lo) == ASIN_N + 1 and len(A_hi) == ASIN_N + 1 and len(D_lo) == ASIN_N + 1, "Arcsin table length mismatch")
    check(A_lo[0] == 0 and A_hi[0] == 0, "Arcsin table invariant violated at k=0")
    pi_sixth_lo = frac_floor_fp(pi_lo / Fraction(6))
    pi_sixth_hi = frac_ceil_fp(pi_hi / Fraction(6))
    check(A_lo[ASIN_N] <= pi_sixth_lo and A_hi[ASIN_N] >= pi_sixth_hi, "Arcsin table invariant violated at endpoint v=1/2")
    den2 = ASIN_STEP * ASIN_STEP
    for k in range(ASIN_N + 1):
        check(0 <= A_lo[k] <= A_hi[k], f"Arcsin table bracket inverted at k={k}")
        if k > 0:
            check(A_lo[k - 1] <= A_lo[k] and A_hi[k - 1] <= A_hi[k], f"Arcsin table non-monotone at k={k}")
        D = den2 - k * k
        check(D_lo[k] >= 0 and D_lo[k] * D_lo[k] * D <= S2, f"Arcsin slope invariant violated at k={k}")
        # Independent exact sine inversion check across interior nodes (every 32nd node + endpoints)
        if k == ASIN_N or (k & 31) == 0:
            _, _, sl_lo, _ = cos_sin_exact_fp(A_lo[k])
            _, _, _, sh_hi = cos_sin_exact_fp(A_hi[k])
            target_lo = (k * S) // ASIN_STEP
            target_hi = (k * S + ASIN_STEP - 1) // ASIN_STEP
            check(sl_lo <= target_hi and sh_hi >= target_lo, f"Arcsin node value check failed at k={k}")


def verify_cos_table(C_lo, C_hi, pi_lo_fp, pi_hi_fp):
    """Unconditionally verify cosine table domain coverage [0, pi], monotonicity, bracket order, and interior values."""
    check(len(C_lo) == COS_MAX_K + 1 and len(C_hi) == COS_MAX_K + 1, "Cos table length mismatch")
    check(COS_MAX_K * S >= COS_STEP * pi_hi_fp, "Cos table does not cover [0, pi_hi]")
    check(C_lo[0] == S and C_hi[0] == S, "Cos table invariant violated at k=0")
    check(C_hi[COS_MAX_K] <= -999 * (S // 1000), "Cos table endpoint invariant violated")
    k_pi_lo = (pi_lo_fp * COS_STEP) // S
    for k in range(COS_MAX_K + 1):
        check(-S <= C_lo[k] <= C_hi[k] <= S, f"Cos table bracket inverted at k={k}")
        if 0 < k <= k_pi_lo:
            check(C_lo[k] <= C_lo[k - 1] and C_hi[k] <= C_hi[k - 1], f"Cos table monotone invariant violated at k={k}")
        if k <= k_pi_lo and (k & 63) == 0:
            th_lo = (k * S) // COS_STEP
            th_hi = (k * S + COS_STEP - 1) // COS_STEP
            if th_hi <= PI_FLOOR_EXACT_FP:
                cl_hi, _, _, _ = cos_sin_exact_fp(th_hi)
                _, ch_lo, _, _ = cos_sin_exact_fp(th_lo)
                check(C_lo[k] <= ch_lo and C_hi[k] >= cl_hi, f"Cos node value check failed at k={k}")


def verify_halfpow_table(exp_num, step, max_y, F_lo, F_hi, M_hi, tag):
    """Unconditionally verify every node of f(y) = (1 + y)^(-exp_num / 2) and per-index slope M_hi[k]."""
    n_tab = max_y * step
    check(len(F_lo) == n_tab + 1 and len(F_hi) == n_tab + 1 and len(M_hi) == n_tab + 1, f"{tag} table length mismatch")
    S2_step_p = S2 * (step ** exp_num)
    for k in range(n_tab + 1):
        denom = (step + k) ** exp_num
        fl = F_lo[k]
        fh = F_hi[k]
        check(fl >= 0 and fl * fl * denom <= S2_step_p, f"{tag} table lo invariant violated at k={k}")
        check(fh >= fl and fh * fh * denom >= S2_step_p, f"{tag} table hi invariant violated at k={k}")
        check(M_hi[k] * 2 * (step + k) >= exp_num * fh, f"{tag} table slope invariant violated at k={k}")


def build_halfpow_table(exp_num, step, max_y):
    """Build exact fixed-point table for f(y) = (1 + y)^(-exp_num / 2) on [0, max_y].
    Note: M_hi[k] is a per-table-index slope bound >= |d/dk (S * f(k/step))| = (exp_num/(2*(step+k))) * S * f(k/step),
    intended to be multiplied by fractional index delta = (y * step - k) in [0, 1).
    """
    n_tab = max_y * step
    F_lo = [0] * (n_tab + 1)
    F_hi = [0] * (n_tab + 1)
    M_hi = [0] * (n_tab + 1)
    S2_step_p = S2 * (step ** exp_num)

    for k in range(n_tab + 1):
        denom = (step + k) ** exp_num
        q = S2_step_p // denom
        r = isqrt(q)
        check(r * r * denom <= S2_step_p, f"halfpow lo invariant failed at k={k}")
        if r * r * denom == S2_step_p:
            rh = r
        else:
            rh = r + 1
            check(rh * rh * denom > S2_step_p, f"halfpow hi invariant failed at k={k}")
        F_lo[k] = r
        F_hi[k] = rh
        d_m = 2 * (step + k)
        M_hi[k] = (exp_num * rh + d_m - 1) // d_m
    return F_lo, F_hi, M_hi


def f32_exact_hi(y_fp):
    num = S2 * (S ** 3)
    den = (S + y_fp) ** 3
    return isqrt_ceil((num + den - 1) // den)


def f52_exact_lo(y_fp):
    num = S2 * (S ** 5)
    den = (S + y_fp) ** 5
    return isqrt(num // den)


def f52_exact_hi(y_fp):
    num = S2 * (S ** 5)
    den = (S + y_fp) ** 5
    return isqrt_ceil((num + den - 1) // den)


def f72_exact_lo(y_fp):
    num = S2 * (S ** 7)
    den = (S + y_fp) ** 7
    return isqrt(num // den)


def f72_exact_hi(y_fp):
    num = S2 * (S ** 7)
    den = (S + y_fp) ** 7
    return isqrt_ceil((num + den - 1) // den)


def f92_exact_lo(y_fp):
    num = S2 * (S ** 9)
    den = (S + y_fp) ** 9
    return isqrt(num // den)


def f92_exact_hi(y_fp):
    num = S2 * (S ** 9)
    den = (S + y_fp) ** 9
    return isqrt_ceil((num + den - 1) // den)


# ---------------------------------------------------------------------------
# Fast exact trig & normalized 2D circle-intersection / disc-difference areas
# ---------------------------------------------------------------------------

def make_trig_and_area_ops(A_lo, A_hi, D_lo, C_lo, C_hi, pi_lo_fp, pi_hi_fp, pi_half_lo_fp, pi_half_hi_fp):
    loc_S = S
    loc_S2 = S2
    half_S = S // 2
    loc_step = ASIN_STEP
    loc_N = ASIN_N
    loc_isqrt = isqrt
    loc_isqrt_ceil = isqrt_ceil
    loc_cstep = COS_STEP
    loc_cmax = COS_MAX_K

    def asin_lb_half(v_fp):
        if v_fp <= 0:
            return 0
        if v_fp >= half_S:
            return A_lo[loc_N]
        scaled = v_fp * loc_step
        k = scaled // loc_S
        return A_lo[k] + ((scaled - k * loc_S) * D_lo[k]) // loc_S

    def asin_ub_half(v_fp):
        check(0 <= v_fp <= half_S, "asin_ub_half requires 0 <= v_fp <= S/2")
        if v_fp == 0:
            return 0
        if v_fp == half_S:
            return A_hi[loc_N]
        scaled = v_fp * loc_step
        k = scaled // loc_S
        return A_hi[k] + (((scaled - k * loc_S) * (A_hi[k + 1] - A_hi[k]) + loc_S - 1) // loc_S)

    def cos_ub_monotone(th_lo_fp):
        """Exact UPPER bound on cos(th) for th >= th_lo_fp in [0, pi]."""
        if th_lo_fp <= 0:
            return loc_S
        if th_lo_fp >= pi_hi_fp:
            return -loc_S
        k = (th_lo_fp * loc_cstep) // loc_S
        if k >= loc_cmax:
            return -loc_S
        return C_hi[k]

    def acos_lo(u_fp):
        if u_fp >= loc_S:
            return 0
        if u_fp <= -loc_S:
            return pi_lo_fp
        if u_fp >= half_S:
            v_lo = loc_isqrt(((loc_S - u_fp) * loc_S) // 2)
            if v_lo >= half_S:
                return 2 * A_lo[loc_N]
            sc = v_lo * loc_step
            k = sc // loc_S
            return 2 * (A_lo[k] + ((sc - k * loc_S) * D_lo[k]) // loc_S)
        if u_fp >= 0:
            sc = u_fp * loc_step
            k = sc // loc_S
            val = pi_half_lo_fp - (A_hi[k] + (((sc - k * loc_S) * (A_hi[k + 1] - A_hi[k]) + loc_S - 1) // loc_S))
            return val if val > 0 else 0
        mu = -u_fp
        if mu >= half_S:
            v_hi = loc_isqrt_ceil(((loc_S - mu) * loc_S + 1) // 2)
            if v_hi >= half_S:
                ah = 2 * A_hi[loc_N]
            else:
                sc = v_hi * loc_step
                k = sc // loc_S
                ah = 2 * (A_hi[k] + (((sc - k * loc_S) * (A_hi[k + 1] - A_hi[k]) + loc_S - 1) // loc_S))
        else:
            sc = mu * loc_step
            k = sc // loc_S
            ah = pi_half_hi_fp - (A_lo[k] + ((sc - k * loc_S) * D_lo[k]) // loc_S)
        val = pi_lo_fp - ah
        return val if val > 0 else 0

    def acos_hi(u_fp):
        if u_fp >= loc_S:
            return 0
        if u_fp <= -loc_S:
            return pi_hi_fp
        if u_fp >= half_S:
            v_hi = loc_isqrt_ceil(((loc_S - u_fp) * loc_S + 1) // 2)
            if v_hi >= half_S:
                return 2 * A_hi[loc_N]
            sc = v_hi * loc_step
            k = sc // loc_S
            return 2 * (A_hi[k] + (((sc - k * loc_S) * (A_hi[k + 1] - A_hi[k]) + loc_S - 1) // loc_S))
        if u_fp >= 0:
            sc = u_fp * loc_step
            k = sc // loc_S
            return pi_half_hi_fp - (A_lo[k] + ((sc - k * loc_S) * D_lo[k]) // loc_S)
        mu = -u_fp
        if mu >= half_S:
            v_lo = loc_isqrt(((loc_S - mu) * loc_S) // 2)
            if v_lo >= half_S:
                al = 2 * A_lo[loc_N]
            else:
                sc = v_lo * loc_step
                k = sc // loc_S
                al = 2 * (A_lo[k] + ((sc - k * loc_S) * D_lo[k]) // loc_S)
        else:
            sc = mu * loc_step
            k = sc // loc_S
            al = pi_half_lo_fp - (A_hi[k] + (((sc - k * loc_S) * (A_hi[k + 1] - A_hi[k]) + loc_S - 1) // loc_S))
            if al < 0:
                al = 0
        return pi_hi_fp - al

    def acos_lo_hi_pair(u_lo_fp, u_hi_fp):
        if u_lo_fp >= half_S and u_hi_fp < loc_S:
            v_lo = loc_isqrt(((loc_S - u_hi_fp) * loc_S) // 2)
            if v_lo >= half_S:
                ac_lo = 2 * A_lo[loc_N]
            else:
                sc = v_lo * loc_step
                k = sc // loc_S
                ac_lo = 2 * (A_lo[k] + ((sc - k * loc_S) * D_lo[k]) // loc_S)
            v_hi = loc_isqrt_ceil(((loc_S - u_lo_fp) * loc_S + 1) // 2)
            if v_hi >= half_S:
                ac_hi = 2 * A_hi[loc_N]
            else:
                sc = v_hi * loc_step
                k = sc // loc_S
                ac_hi = 2 * (A_hi[k] + (((sc - k * loc_S) * (A_hi[k + 1] - A_hi[k]) + loc_S - 1) // loc_S))
            return ac_lo, ac_hi
        return acos_lo(u_hi_fp), acos_hi(u_lo_fp)

    def circle_inter_tilde_lo(r1_fp, r2_fp, d_fp):
        """Exact LOWER bound on |B(0, r1) cap B(d*e1, r2)| / pi scaled by S."""
        check(d_fp >= 0, "circle_inter_tilde_lo requires d_fp >= 0")
        if r1_fp <= 0 or r2_fp <= 0 or d_fp >= r1_fp + r2_fp:
            return 0
        diff = r1_fp - r2_fp
        adiff = diff if diff >= 0 else -diff
        if d_fp <= adiff:
            rm = r1_fp if r1_fp < r2_fp else r2_fp
            return (rm * rm) // loc_S
        r1_2 = r1_fp * r1_fp
        r2_2 = r2_fp * r2_fp
        d_2 = d_fp * d_fp
        den1 = 2 * d_fp * r1_fp
        den2 = 2 * d_fp * r2_fp
        n1 = (d_2 + r1_2 - r2_2) * loc_S
        n2 = (d_2 + r2_2 - r1_2) * loc_S
        u1_hi = -((-n1) // den1)
        u2_hi = -((-n2) // den2)
        if u1_hi > loc_S:
            u1_hi = loc_S
        elif u1_hi < -loc_S:
            u1_hi = -loc_S
        if u2_hi > loc_S:
            u2_hi = loc_S
        elif u2_hi < -loc_S:
            u2_hi = -loc_S
        W = (d_fp + r1_fp + r2_fp) * (d_fp + r1_fp - r2_fp) * (d_fp - r1_fp + r2_fp) * (r1_fp + r2_fp - d_fp)
        half_sq_hi = (loc_isqrt_ceil(W) + 2 * loc_S - 1) // (2 * loc_S)
        area_lo = (r1_2 * acos_lo(u1_hi)) // loc_S2 + (r2_2 * acos_lo(u2_hi)) // loc_S2 - half_sq_hi
        if area_lo <= 0:
            return 0
        return (area_lo * loc_S) // pi_hi_fp

    def circle_inter_tilde_hi(r1_fp, r2_fp, d_fp):
        """Exact UPPER bound on |B(0, r1) cap B(d*e1, r2)| / pi scaled by S."""
        check(d_fp >= 0, "circle_inter_tilde_hi requires d_fp >= 0")
        if r1_fp <= 0 or r2_fp <= 0 or d_fp >= r1_fp + r2_fp:
            return 0
        diff = r1_fp - r2_fp
        adiff = diff if diff >= 0 else -diff
        if d_fp <= adiff:
            rm = r1_fp if r1_fp < r2_fp else r2_fp
            return (rm * rm + loc_S - 1) // loc_S
        r1_2 = r1_fp * r1_fp
        r2_2 = r2_fp * r2_fp
        d_2 = d_fp * d_fp
        den1 = 2 * d_fp * r1_fp
        den2 = 2 * d_fp * r2_fp
        u1_lo = ((d_2 + r1_2 - r2_2) * loc_S) // den1
        u2_lo = ((d_2 + r2_2 - r1_2) * loc_S) // den2
        if u1_lo > loc_S:
            u1_lo = loc_S
        elif u1_lo < -loc_S:
            u1_lo = -loc_S
        if u2_lo > loc_S:
            u2_lo = loc_S
        elif u2_lo < -loc_S:
            u2_lo = -loc_S
        W = (d_fp + r1_fp + r2_fp) * (d_fp + r1_fp - r2_fp) * (d_fp - r1_fp + r2_fp) * (r1_fp + r2_fp - d_fp)
        half_sq_lo = loc_isqrt(W) // (2 * loc_S)
        area_hi = (
            (r1_2 * acos_hi(u1_lo) + loc_S2 - 1) // loc_S2
            + (r2_2 * acos_hi(u2_lo) + loc_S2 - 1) // loc_S2
            - half_sq_lo
        )
        if area_hi <= 0:
            return 0
        rm = r1_fp if r1_fp < r2_fp else r2_fp
        cap = (rm * rm + loc_S - 1) // loc_S
        val = (area_hi * loc_S + pi_lo_fp - 1) // pi_lo_fp
        return cap if val > cap else val

    def A_tilde_lo(s_fp, c_fp):
        if c_fp <= 0:
            return 0
        if s_fp >= loc_S + c_fp:
            return (c_fp * c_fp) // loc_S
        diff_sc = loc_S - c_fp if loc_S >= c_fp else c_fp - loc_S
        if s_fp <= diff_sc:
            if c_fp <= loc_S:
                return 0
            val = (c_fp * c_fp) // loc_S - loc_S
            return val if val > 0 else 0
        val = (c_fp * c_fp) // loc_S - circle_inter_tilde_hi(loc_S, c_fp, s_fp)
        return val if val > 0 else 0

    def A_tilde_hi(s_fp, c_fp):
        if c_fp <= 0:
            return 0
        if s_fp >= loc_S + c_fp:
            return (c_fp * c_fp + loc_S - 1) // loc_S
        diff_sc = loc_S - c_fp if loc_S >= c_fp else c_fp - loc_S
        if s_fp <= diff_sc:
            if c_fp <= loc_S:
                return 0
            return (c_fp * c_fp + loc_S - 1) // loc_S - loc_S
        c2_hi = (c_fp * c_fp + loc_S - 1) // loc_S
        val = c2_hi - circle_inter_tilde_lo(loc_S, c_fp, s_fp)
        if val < 0:
            return 0
        return c2_hi if val > c2_hi else val

    return (
        asin_lb_half,
        asin_ub_half,
        cos_ub_monotone,
        acos_lo,
        acos_hi,
        acos_lo_hi_pair,
        circle_inter_tilde_lo,
        circle_inter_tilde_hi,
        A_tilde_lo,
        A_tilde_hi,
    )


# ---------------------------------------------------------------------------
# Exact zero-float 2D multi-slab tangent-half-plane lower bound on V_cut_tilde
# ---------------------------------------------------------------------------

def slab_cut_tilde_lo(b1_fp, s0_fp, u0_fp, c_lo_fp, pi_hi_fp):
    """Exact LOWER bound on |(B(e1, b1) setminus B(0, 1)) cap B(z(s0, u0), c_lo)| / pi scaled by S."""
    loc_S = S
    loc_S2 = S2
    loc_isqrt = isqrt
    loc_isqrt_ceil = isqrt_ceil

    check(s0_fp >= 0 and -loc_S <= u0_fp <= loc_S, "slab_cut_tilde_lo domain violated")
    if b1_fp <= 0 or c_lo_fp <= 0:
        return 0
    zx_pt = (s0_fp * u0_fp) // loc_S
    u0_sq_hi = (u0_fp * u0_fp + loc_S - 1) // loc_S
    one_m_u2_lo = loc_S - u0_sq_hi
    zy_lo = 0 if one_m_u2_lo <= 0 else (s0_fp * loc_isqrt(one_m_u2_lo * loc_S)) // loc_S
    u0_sq_lo = (u0_fp * u0_fp) // loc_S
    one_m_u2_hi = loc_S - u0_sq_lo
    zy_hi = 0 if one_m_u2_hi <= 0 else (s0_fp * loc_isqrt_ceil(one_m_u2_hi * loc_S) + loc_S - 1) // loc_S
    zy_pt = zy_lo
    c_r = c_lo_fp - (2 + (zy_hi - zy_lo))
    if c_r <= 0:
        return 0

    vx = zx_pt - loc_S
    vy = zy_pt
    d2_raw = vx * vx + vy * vy
    if d2_raw == 0:
        return 0
    b_plus_c = b1_fp + c_r
    if d2_raw >= b_plus_c * b_plus_c:
        return 0
    d_lo = loc_isqrt(d2_raw)
    d_hi = loc_isqrt_ceil(d2_raw)
    if d_lo == 0:
        return 0

    t_lo = -b1_fp if -b1_fp > d_hi - c_r else d_hi - c_r
    t_hi = b1_fp if b1_fp < d_lo + c_r else d_lo + c_r
    if t_hi <= t_lo + 40:
        return 0

    b1_sq = b1_fp * b1_fp
    cr_sq = c_r * c_r
    t_star = (d2_raw + b1_sq - cr_sq) // (2 * d_lo)

    span_t = t_hi - t_lo
    nodes = [
        t_lo + (2 * span_t) // 100,
        t_lo + (18 * span_t) // 100,
        t_lo + (42 * span_t) // 100,
        t_lo + (68 * span_t) // 100,
        t_lo + (88 * span_t) // 100,
        t_lo + (98 * span_t) // 100,
    ]
    if nodes[0] < t_star < nodes[-1]:
        nodes.append(t_star)
        nodes.sort()

    Rs = []
    for t_fp in nodes:
        r1_sq = b1_sq - t_fp * t_fp
        if r1_sq <= 0:
            Rs.append(0)
            continue
        dt_a = d_lo - t_fp
        dt_b = d_hi - t_fp
        dt2 = dt_a * dt_a
        dt2_b = dt_b * dt_b
        if dt2_b > dt2:
            dt2 = dt2_b
        r2_sq = cr_sq - dt2
        if r2_sq <= 0:
            Rs.append(0)
            continue
        Rs.append(loc_isqrt(r1_sq if r1_sq < r2_sq else r2_sq))

    ux_ap = (vx * loc_S) // d_lo
    uy_ap = (vy * loc_S) // d_lo
    wx_ap = -uy_ap
    wy_ap = ux_ap

    area_2S2 = 0
    for j in range(len(nodes) - 1):
        Ra = Rs[j]
        Rb = Rs[j + 1]
        if Ra <= 0 or Rb <= 0:
            continue
        ta = nodes[j]
        tb = nodes[j + 1]
        dt = tb - ta
        if dt <= 0:
            continue
        tm = (ta + tb) // 2
        px0 = loc_S + (tm * ux_ap) // loc_S
        py0 = (tm * uy_ap) // loc_S
        full_2area = 2 * dt * (Ra + Rb)

        best_2area = 0
        n2 = px0 * px0 + py0 * py0
        if n2 > 0:
            N_hi = loc_isqrt_ceil(n2)
            A_n = vx * px0 + vy * py0
            B_n = -vy * px0 + vx * py0
            C_rhs = d_hi * (N_hi - px0) * loc_S
            rhs_a = C_rhs - ta * A_n
            if B_n == 0:
                La = 2 * Ra if rhs_a <= 0 else 0
            elif B_n > 0:
                yc = -((-rhs_a) // B_n)
                La = 0 if yc >= Ra else (2 * Ra if yc <= -Ra else Ra - yc)
            else:
                yc = (-rhs_a) // (-B_n)
                La = 0 if yc <= -Ra else (2 * Ra if yc >= Ra else yc + Ra)
            if La > 0:
                rhs_b = C_rhs - tb * A_n
                if B_n == 0:
                    Lb = 2 * Rb if rhs_b <= 0 else 0
                elif B_n > 0:
                    yc = -((-rhs_b) // B_n)
                    Lb = 0 if yc >= Rb else (2 * Rb if yc <= -Rb else Rb - yc)
                else:
                    yc = (-rhs_b) // (-B_n)
                    Lb = 0 if yc <= -Rb else (2 * Rb if yc >= Rb else yc + Rb)
                if Lb > 0:
                    best_2area = dt * (La + Lb)

        if best_2area < full_2area:
            pu = ux_ap + tm
            if pu * pu < loc_S2:
                sq = loc_isqrt(loc_S2 - pu * pu)
                y1 = -wx_ap - sq
                y2 = -wx_ap + sq
                for nx, ny in (
                    (px0 + (y1 * wx_ap) // loc_S, py0 + (y1 * wy_ap) // loc_S),
                    (px0 + (y2 * wx_ap) // loc_S, py0 + (y2 * wy_ap) // loc_S),
                ):
                    n2 = nx * nx + ny * ny
                    if n2 == 0:
                        continue
                    N_hi = loc_isqrt_ceil(n2)
                    A_n = vx * nx + vy * ny
                    B_n = -vy * nx + vx * ny
                    C_rhs = d_hi * (N_hi - nx) * loc_S

                    rhs_a = C_rhs - ta * A_n
                    if B_n == 0:
                        La = 2 * Ra if rhs_a <= 0 else 0
                    elif B_n > 0:
                        yc = -((-rhs_a) // B_n)
                        La = 0 if yc >= Ra else (2 * Ra if yc <= -Ra else Ra - yc)
                    else:
                        yc = (-rhs_a) // (-B_n)
                        La = 0 if yc <= -Ra else (2 * Ra if yc >= Ra else yc + Ra)
                    if La <= 0:
                        continue

                    rhs_b = C_rhs - tb * A_n
                    if B_n == 0:
                        Lb = 2 * Rb if rhs_b <= 0 else 0
                    elif B_n > 0:
                        yc = -((-rhs_b) // B_n)
                        Lb = 0 if yc >= Rb else (2 * Rb if yc <= -Rb else Rb - yc)
                    else:
                        yc = (-rhs_b) // (-B_n)
                        Lb = 0 if yc <= -Rb else (2 * Rb if yc >= Rb else yc + Rb)
                    if Lb <= 0:
                        continue

                    cand_2area = dt * (La + Lb)
                    if cand_2area > best_2area:
                        best_2area = cand_2area
        area_2S2 += best_2area

    if area_2S2 <= 0:
        return 0
    return area_2S2 // (2 * pi_hi_fp)


# ---------------------------------------------------------------------------
# Exact zero-float 3-disc blossom overlap lower bound (vertical strips on x >= 1/2)
# ---------------------------------------------------------------------------

def strip_3disc_blossom_ov_lo(rx_fp, rz_in_fp, zx_fp, zy_fp, pi_hi_fp, nstrip=10):
    """Exact LOWER bound on |(B(e1, rx) setminus B(0, rx)) cap B((zx, zy), rz_in)| / pi scaled by S.
    Uses nstrip disjoint vertical tangent-trapezoid strips on x >= 1/2:
      - convex inner trapezoid of L = B(e1, rx) cap B((zx, zy), rz_in)
      - intersected with disjoint Cauchy-Schwarz exterior tangent half-planes H_+, H_- of B(0, rx)
        on each strip [xa, xb] <= rx, or full trapezoid area on strips with xa >= rx.
    """
    if rx_fp <= 0 or rz_in_fp <= 0:
        return 0
    loc_S = S
    xlo = loc_S // 2
    if loc_S - rx_fp > xlo:
        xlo = loc_S - rx_fp
    if zx_fp - rz_in_fp > xlo:
        xlo = zx_fp - rz_in_fp
    xhi = loc_S + rx_fp
    if zx_fp + rz_in_fp < xhi:
        xhi = zx_fp + rz_in_fp
    xlo += 1
    xhi -= 1
    if xhi <= xlo + nstrip:
        return 0

    span = xhi - xlo
    xs = [xlo + (span * k) // nstrip for k in range(nstrip + 1)]
    if xlo < rx_fp < xhi:
        xs.append(rx_fp)
        xs.sort()

    rx2 = rx_fp * rx_fp
    rz2 = rz_in_fp * rz_in_fp
    loc_isqrt = isqrt
    loc_isqrt_ceil = isqrt_ceil
    pts = []
    for x in xs:
        d2 = x - loc_S if x >= loc_S else loc_S - x
        d3 = x - zx_fp if x >= zx_fp else zx_fp - x
        if d2 >= rx_fp or d3 >= rz_in_fp:
            pts.append(None)
        else:
            r2 = loc_isqrt(rx2 - d2 * d2)
            r3 = loc_isqrt(rz2 - d3 * d3)
            yl = -r2 if -r2 >= zy_fp - r3 else zy_fp - r3
            yh = r2 if r2 <= zy_fp + r3 else zy_fp + r3
            pts.append((yl, yh) if yh > yl else None)

    area_2S2 = 0
    for k in range(len(xs) - 1):
        pa = pts[k]
        pb = pts[k + 1]
        if pa is None or pb is None:
            continue
        xa = xs[k]
        xb = xs[k + 1]
        dx = xb - xa
        if dx <= 0:
            continue
        yla, yha = pa
        ylb, yhb = pb
        if xa >= rx_fp:
            area_2S2 += ((yha - yla) + (yhb - ylb)) * dx
        else:
            xm = (xa + xb) // 2
            ym = loc_isqrt_ceil(rx2 - xm * xm)
            if ym <= 0:
                # Unreachable since rx_fp is inserted as a strip node (so xb <= rx_fp => xm < rx_fp);
                # fail conservatively (drop strip) rather than adding full area.
                continue
            R_hi = loc_isqrt_ceil(xm * xm + ym * ym)
            rhs = rx_fp * R_hi
            yta = -((-(rhs - xa * xm)) // ym)
            ytb = -((-(rhs - xb * xm)) // ym)
            if yta > 0 and ytb > 0:
                ua = yha - (yla if yla >= yta else yta)
                ub = yhb - (ylb if ylb >= ytb else ytb)
                if ua > 0 and ub > 0:
                    area_2S2 += (ua + ub) * dx
                da = (yha if yha <= -yta else -yta) - yla
                db = (yhb if yhb <= -ytb else -ytb) - ylb
                if da > 0 and db > 0:
                    area_2S2 += (da + db) * dx
    if area_2S2 <= 0:
        return 0
    return area_2S2 // (2 * pi_hi_fp)


def inter3_01_eb_zc_lo(b_fp, c_fp, zx_fp, zy_fp, pi_hi_fp, nstrip=8):
    """Exact LOWER bound on |B(0, 1) cap B(e1, b) cap B((zx, zy), c)| / pi scaled by S.
    Caller contract: (zx_fp, zy_fp) is an exact integer point and c_fp already accounts for
    any center-rounding shrinkage (so B((zx_fp, zy_fp), c_fp) lies inside the true disc).
    The closed intersection of 3 discs is convex, so vertical trapezoids with floor-isqrt
    chord endpoints lie inside the closed intersection of all three discs.
    """
    if b_fp <= 0 or c_fp <= 0:
        return 0
    loc_S = S
    loc_S2 = S2
    xlo = -loc_S
    if loc_S - b_fp > xlo:
        xlo = loc_S - b_fp
    if zx_fp - c_fp > xlo:
        xlo = zx_fp - c_fp
    xhi = loc_S
    if loc_S + b_fp < xhi:
        xhi = loc_S + b_fp
    if zx_fp + c_fp < xhi:
        xhi = zx_fp + c_fp
    xlo += 1
    xhi -= 1
    if xhi <= xlo + nstrip:
        return 0
    span = xhi - xlo
    b2 = b_fp * b_fp
    c2 = c_fp * c_fp
    loc_isqrt = isqrt
    pts = []
    for k in range(nstrip + 1):
        x = xlo + (span * k) // nstrip
        d0 = x if x >= 0 else -x
        d1 = x - loc_S if x >= loc_S else loc_S - x
        d2 = x - zx_fp if x >= zx_fp else zx_fp - x
        if d0 >= loc_S or d1 >= b_fp or d2 >= c_fp:
            pts.append(None)
        else:
            r0 = loc_isqrt(loc_S2 - d0 * d0)
            r1 = loc_isqrt(b2 - d1 * d1)
            r2 = loc_isqrt(c2 - d2 * d2)
            rm = r0 if r0 <= r1 else r1
            yl = -rm if -rm >= zy_fp - r2 else zy_fp - r2
            yh = rm if rm <= zy_fp + r2 else zy_fp + r2
            pts.append((yl, yh) if yh > yl else None)
    area_2S2 = 0
    for k in range(nstrip):
        pa = pts[k]
        pb = pts[k + 1]
        if pa is None or pb is None:
            continue
        xa = xlo + (span * k) // nstrip
        xb = xlo + (span * (k + 1)) // nstrip
        area_2S2 += ((pa[1] - pa[0]) + (pb[1] - pb[0])) * (xb - xa)
    if area_2S2 <= 0:
        return 0
    return area_2S2 // (2 * pi_hi_fp)


# ---------------------------------------------------------------------------
# Exact zero-float closed-form angular band area & 3D simplex gap-cell volume
# ---------------------------------------------------------------------------

def phi_rect_2S2(u1, v1, u2, v2, c):
    """Exact integer 2 * Area({(x, y) in [u1, v1] x [u2, v2] : x - y >= c}) scaled by S^2."""
    H = v2 - u2
    if H <= 0:
        return 0
    a = u1 - c - u2
    b = v1 - c - u2
    if b <= a:
        return 0
    res = 0
    r0 = a if a > 0 else 0
    r1 = b if b < H else H
    if r1 > r0:
        res += r1 * r1 - r0 * r0
    f0 = a if a > H else H
    if b > f0:
        res += 2 * H * (b - f0)
    return res


def band_omega_area_lo(a1_lo, a1_hi, a2_lo, a2_hi, beta_hi, pi_lo_fp):
    """Exact LOWER bound on Area({(th1, th2) in [-pi, pi]^2 : |th1| in [a1_lo, a1_hi],
    |th2| in [a2_lo, a2_hi], dist_S1(th1, th2) >= beta_hi}) scaled by S.
    Returns result already reduced to S^1 scale (res // S).
    Uses shrunk circumference P = 2 * pi_lo_fp <= 2 * pi (conservative for opposite-sign
    far-side circular distance!).
    """
    check(a1_lo >= 0 and a2_lo >= 0, "band_omega_area_lo requires nonnegative lower angles")
    if a1_hi > pi_lo_fp:
        a1_hi = pi_lo_fp
    if a2_hi > pi_lo_fp:
        a2_hi = pi_lo_fp
    if a1_hi <= a1_lo or a2_hi <= a2_lo or beta_hi >= pi_lo_fp:
        return 0
    if beta_hi < 0:
        beta_hi = 0
    P = 2 * pi_lo_fp
    H2 = a2_hi - a2_lo
    H1 = a1_hi - a1_lo

    # Term 1: phi_rect_2S2(a1_lo, a1_hi, a2_lo, a2_hi, beta_hi)
    a = a1_lo - beta_hi - a2_lo
    b = a1_hi - beta_hi - a2_lo
    res = 0
    if b > a:
        r0 = a if a > 0 else 0
        r1 = b if b < H2 else H2
        if r1 > r0:
            res += r1 * r1 - r0 * r0
        f0 = a if a > H2 else H2
        if b > f0:
            res += 2 * H2 * (b - f0)

    # Term 2: phi_rect_2S2(a2_lo, a2_hi, a1_lo, a1_hi, beta_hi)
    a = a2_lo - beta_hi - a1_lo
    b = a2_hi - beta_hi - a1_lo
    if b > a:
        r0 = a if a > 0 else 0
        r1 = b if b < H1 else H1
        if r1 > r0:
            res += r1 * r1 - r0 * r0
        f0 = a if a > H1 else H1
        if b > f0:
            res += 2 * H1 * (b - f0)

    # Term 3: opp = phi_rect_2S2(P - a2_hi, P - a2_lo, a1_lo, a1_hi, beta_hi)
    #             - phi_rect_2S2(P - a2_hi, P - a2_lo, a1_lo, a1_hi, P - beta_hi)
    u2 = P - a2_hi
    v2 = P - a2_lo
    opp = 0
    a = u2 - beta_hi - a1_lo
    b = v2 - beta_hi - a1_lo
    if b > a:
        r0 = a if a > 0 else 0
        r1 = b if b < H1 else H1
        if r1 > r0:
            opp += r1 * r1 - r0 * r0
        f0 = a if a > H1 else H1
        if b > f0:
            opp += 2 * H1 * (b - f0)
    c_far = P - beta_hi
    a = u2 - c_far - a1_lo
    b = v2 - c_far - a1_lo
    if b > a:
        r0 = a if a > 0 else 0
        r1 = b if b < H1 else H1
        if r1 > r0:
            opp -= r1 * r1 - r0 * r0
        f0 = a if a > H1 else H1
        if b > f0:
            opp -= 2 * H1 * (b - f0)
    if opp > 0:
        res += opp
    return res // S if res > 0 else 0


def tri_rect_vol_hi_fp(L_hi, a0, a1, b0, b1):
    """Exact CEILING bound on int_{[a0,a1]x[b0,b1], g1+g2<=L_hi} (L_hi - g1 - g2) dg1 dg2
    scaled by S! Uses exact cubic inclusion-exclusion F(x, y) = max(0, L - x - y)^3 / 6.
    """
    check(a0 <= a1 and b0 <= b1, "tri_rect_vol_hi_fp requires a0 <= a1 and b0 <= b1")
    t00 = L_hi - a0 - b0
    if t00 <= 0:
        return 0
    num = t00 * t00 * t00
    t10 = L_hi - a1 - b0
    if t10 > 0:
        num -= t10 * t10 * t10
    t01 = L_hi - a0 - b1
    if t01 > 0:
        num -= t01 * t01 * t01
    t11 = L_hi - a1 - b1
    if t11 > 0:
        num += t11 * t11 * t11
    if num <= 0:
        return 0
    den = 6 * S2
    return (num + den - 1) // den


def min_chord_dist_lo_fp(s1_0, s1_1, s2_0, s2_1, cos_hi_fp):
    """Exact O(1) LOWER bound on sqrt(s1^2 + s2^2 - 2*s1*s2*cos(ang)) for s1 in [s1_0, s1_1],
    s2 in [s2_0, s2_1], and cos(ang) <= cos_hi_fp / S.
    Uses degree-2 homogeneity of Q(s1, s2) = s1^2 + s2^2 - 2*c*s1*s2 >= 0: its minimum on
    any positive rectangle [s1_0, s1_1] x [s2_0, s2_1] MUST lie on {s1 = s1_0} U {s2 = s2_0}.
    """
    check(0 <= s1_0 <= s1_1 and 0 <= s2_0 <= s2_1, "min_chord_dist_lo_fp requires 0 <= s1_0 <= s1_1, 0 <= s2_0 <= s2_1")
    loc_S = S
    if cos_hi_fp <= 0:
        d2 = s1_0 * s1_0 + s2_0 * s2_0 + (2 * s1_0 * s2_0 * (-cos_hi_fp)) // loc_S
        return isqrt(d2)
    if cos_hi_fp >= loc_S:
        # Minimum of |s1 - s2| on [s1_0, s1_1] x [s2_0, s2_1]
        if s1_1 < s2_0:
            return s2_0 - s1_1
        if s2_1 < s1_0:
            return s1_0 - s2_1
        return 0
    s1_0_sq = s1_0 * s1_0
    s2_0_sq = s2_0 * s2_0
    q00 = s1_0_sq + s2_0_sq - (2 * s1_0 * s2_0 * cos_hi_fp + loc_S - 1) // loc_S
    # Edge s1 = s1_0: parabola vertex at s2* = s1_0 * c
    p1 = s1_0 * cos_hi_fp
    if p1 <= s2_0 * loc_S:
        q1 = q00
    elif p1 >= s2_1 * loc_S:
        q1 = s1_0_sq + s2_1 * s2_1 - (2 * s1_0 * s2_1 * cos_hi_fp + loc_S - 1) // loc_S
    else:
        q1 = (s1_0_sq * (S2 - cos_hi_fp * cos_hi_fp)) // S2
    # Edge s2 = s2_0: parabola vertex at s1* = s2_0 * c
    p2 = s2_0 * cos_hi_fp
    if p2 <= s1_0 * loc_S:
        q2 = q00
    elif p2 >= s1_1 * loc_S:
        q2 = s1_1 * s1_1 + s2_0_sq - (2 * s1_1 * s2_0 * cos_hi_fp + loc_S - 1) // loc_S
    else:
        q2 = (s2_0_sq * (S2 - cos_hi_fp * cos_hi_fp)) // S2
    best = q1 if q1 <= q2 else q2
    return isqrt(best) if best > 0 else 0


# ---------------------------------------------------------------------------
# Pure-integer monotone blossom exclusion radii & 2D envelope area A_2D
# ---------------------------------------------------------------------------

def blossom_radii_hi_fp(a_num, a_den, b0_num, b0_den, s1_lo_fp, s1_hi_fp, t1_hi_fp):
    """Pure-integer exact CEILING fixed-point bounds (rx_hi_fp, rz_hi_fp) on the monotone
    blossom exclusion radii rho_x(s, t), rho_z(s, t) for z_T^(loc+) in R^2.
    """
    oma = a_den - a_num
    omb = b0_den - b0_num

    d2a = 2 * a_den
    num_yz1 = (a_den + a_num) * s1_hi_fp - a_num * S
    yz1_hi = (num_yz1 + d2a - 1) // d2a if num_yz1 >= 0 else -((-num_yz1) // d2a)
    d2b = 2 * b0_den
    yz2_hi = ((b0_den + b0_num) * s1_hi_fp + d2b - 1) // d2b
    yz_hi = yz1_hi if yz1_hi < yz2_hi else yz2_hi

    tx2_hi = S + 2 * t1_hi_fp
    bx_cap_hi = (tx2_hi * b0_den + omb - 1) // omb
    num_xe = tx2_hi * a_den - a_num * S
    bx_eri_hi = (num_xe + oma - 1) // oma if num_xe >= 0 else -((-num_xe) // oma)
    bx_one_hi = bx_cap_hi if bx_cap_hi < bx_eri_hi else bx_eri_hi
    rx_hi = s1_hi_fp
    if tx2_hi > rx_hi:
        rx_hi = tx2_hi
    if bx_one_hi > rx_hi:
        rx_hi = bx_one_hi

    tz2_hi = 2 * (yz_hi + t1_hi_fp)
    bz_cap_hi = (tz2_hi * b0_den + omb - 1) // omb
    num_ze = tz2_hi * a_den - a_num * s1_lo_fp
    bz_eri_hi = (num_ze + oma - 1) // oma if num_ze >= 0 else -((-num_ze) // oma)
    bz_one_hi = bz_cap_hi if bz_cap_hi < bz_eri_hi else bz_eri_hi
    rz_hi = s1_hi_fp
    if tz2_hi > rz_hi:
        rz_hi = tz2_hi
    if bz_one_hi > rz_hi:
        rz_hi = bz_one_hi

    return rx_hi, rz_hi


# ---------------------------------------------------------------------------
# Exact rational finite-graph 2D Edmonds odd-cut verifier (self-test + NCs)
# ---------------------------------------------------------------------------

def exact_check_finite_edmonds_6pt(a_frac, b0_frac, omit_two_blossom_guard=False):
    """Exact Fraction verification on a concrete 6-point 2D configuration consisting of
    two tight SL3 triples T1 = {0, 1, 2} and T2 = {3, 4, 5} separated by distance 10.
    All 6 points lie on the x-axis (1D embedded in R^2), so EVERY Euclidean distance is
    an exact integer (ZERO irrationals, ZERO floats). Exact MinMatch = 12.
    """
    xs = [Fraction(0), Fraction(1), Fraction(3), Fraction(13), Fraction(15), Fraction(16)]
    n = 6
    dist = [[abs(xs[i] - xs[j]) for j in range(n)] for i in range(n)]
    r = [min(dist[i][j] for j in range(n) if j != i) for i in range(n)]
    h = [min(dist[i][j] - a_frac * r[j] for j in range(n) if j != i) for i in range(n)]
    half = Fraction(1, 2)
    p = [half * (a_frac * r[i] + h[i]) for i in range(n)]
    y = [min(p[i], half * (Fraction(1) + b0_frac) * r[i]) for i in range(n)]

    T_list = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                T = (i, j, k)
                ds = sorted([dist[i][j], dist[i][k], dist[j][k]])
                d_int = ds[1]
                r_out = min(dist[u][q] for u in T for q in range(n) if q not in T)
                if d_int < r_out:
                    T_list.append(T)
    check(T_list == [(0, 1, 2), (3, 4, 5)], "Unexpected SL3 triples on 6-point self-test")

    in_b = {}
    for idx, T in enumerate(T_list):
        for u in T:
            check(u not in in_b, "Blossom disjointness violated on 6-point self-test")
            in_b[u] = idx

    z_vals = []
    for T in T_list:
        Tset = set(T)
        if omit_two_blossom_guard:
            zv = min(dist[u][q] - y[u] - y[q] for u in T for q in range(n) if q not in Tset)
        else:
            cands = []
            for u in T:
                r_out_u = min(dist[u][q] for q in range(n) if q not in Tset)
                b_two = half * r_out_u
                b_cap = half * (Fraction(1) - b0_frac) * r_out_u
                b_eri = half * (Fraction(1) - a_frac) * r_out_u + half * a_frac * r[u]
                b_one = b_cap if b_cap > b_eri else b_eri
                phi_u = b_two if b_two < b_one else b_one
                cands.append(phi_u - y[u])
            zv = min(cands)
        z_vals.append(zv if zv > 0 else Fraction(0))

    for i in range(n):
        for j in range(i + 1, n):
            lhs = y[i] + y[j]
            bi = in_b.get(i, -1)
            bj = in_b.get(j, -1)
            if bi != bj:
                if bi != -1:
                    lhs += z_vals[bi]
                if bj != -1:
                    lhs += z_vals[bj]
            check(
                lhs <= dist[i][j],
                f"Two-blossom crossing edge violated on ({i},{j}): lhs={lhs} > dist={dist[i][j]}",
            )
    # Exhaustively compute exact minimum-weight perfect matching over all 15 pairings of {0..5}
    def min_pm(rem):
        if not rem:
            return Fraction(0)
        first = rem[0]
        rest = rem[1:]
        best = None
        for idx, partner in enumerate(rest):
            w = dist[first][partner] + min_pm(rest[:idx] + rest[idx + 1:])
            if best is None or w < best:
                best = w
        return best

    exact_mm = min_pm([0, 1, 2, 3, 4, 5])
    check(exact_mm == Fraction(12), f"Unexpected exact 6-point MinMatch: {exact_mm}")
    dual_total = sum(y) + sum(z_vals)
    check(dual_total <= exact_mm, f"Dual sum {dual_total} > exact MinMatch {exact_mm}")
    return True


# ---------------------------------------------------------------------------
# Exact rational degree-3 finite-support Bonferroni polynomial selector
# ---------------------------------------------------------------------------

def select_optimal_bonf3_coeffs(K_hi, M2_lo_fr, M3_hi_fr, inject_bad_bonf3=False):
    """Select exact rational pair (c2, c3) maximizing c2*M2_lo - c3*M3_hi over a
    certified finite rational menu, verifying in exact Fraction arithmetic on EVERY
    integer N in {0, 1, ..., K_hi} that:
        1 - N + c2*N*(N - 1) - c3*N*(N - 1)*(N - 2) <= 1_{N=0}.
    Validity holds because N <= K_hi deterministically on every realization (packing cap lemma).
    """
    check(K_hi >= 2, f"K_hi must be >= 2, got {K_hi}")
    best_c2 = Fraction(1, K_hi)
    best_c3 = Fraction(0)
    for N in range(K_hi + 1):
        poly0 = Fraction(1) - Fraction(N) + best_c2 * Fraction(N * (N - 1))
        rhs0 = Fraction(1) if N == 0 else Fraction(0)
        check(poly0 <= rhs0, f"Baseline Bonf2 invariant violated at N={N} (K={K_hi})")
    best_val = best_c2 * M2_lo_fr

    c2_set = set()
    for k in range(2, K_hi + 1):
        c2_set.add(Fraction(1, k))
    if K_hi >= 4:
        c2_set.add(Fraction(K_hi * (K_hi - 2) - 3, 3 * K_hi * (K_hi - 3)))
    for num in range(1, 51):
        c2_set.add(Fraction(num, 100))

    inv_K = Fraction(1, K_hi)
    half = Fraction(1, 2)
    c2_menu = sorted(c2 for c2 in c2_set if inv_K < c2 <= half)

    for c2 in c2_menu:
        c3 = Fraction(0)
        for N in range(3, K_hi + 1):
            req = (c2 * Fraction(N) - Fraction(1)) / Fraction(N * (N - 2))
            if req > c3:
                c3 = req
        if inject_bad_bonf3:
            c3 = Fraction(0)
        # Explicit exact integer-by-integer polynomial verification on ALL 0 <= N <= K_hi!
        for N in range(K_hi + 1):
            poly = (
                Fraction(1)
                - Fraction(N)
                + c2 * Fraction(N * (N - 1))
                - c3 * Fraction(N * (N - 1) * (N - 2))
            )
            rhs = Fraction(1) if N == 0 else Fraction(0)
            check(
                poly <= rhs,
                f"Bonf3 polynomial invariant violated at N={N} (K={K_hi}): c2={c2}, c3={c3}, val={poly} > {rhs}",
            )
        val = c2 * M2_lo_fr - c3 * M3_hi_fr
        if val > best_val:
            best_val = val
            best_c2 = c2
            best_c3 = c3
    check(best_c2 >= Fraction(0) and best_c3 >= Fraction(0), "Bonf3 coefficients must be nonnegative")
    return best_c2, best_c3, best_val


# ---------------------------------------------------------------------------
# Main zero-float certification routine
# ---------------------------------------------------------------------------

def certify(
    a_frac=Fraction(17, 20),
    b0_frac=Fraction(1, 2),
    n1_main=6000,
    nx_base=900,
    ns_base_inner=640,
    ns_base_outer=90,
    s_split_base_frac=Fraction(11, 5),
    nx_cut=84,
    ns_cut=76,
    nu_cut=26,
    s_cap_cut_frac=Fraction(3, 1),
    nx_b3_lo=6,
    nx_b3_hi=30,
    sub_m2=4,
    ns_b2=60,
    m_vcut=9,
    s_cap_b2_frac=Fraction(16, 5),
    ns_b3_inner=16,
    ns_b3_outer=4,
    s_split_b3_frac=Fraction(19, 10),
    ngap_b3=2,
    blossom_scale=2,
    target_frac=Fraction(2764, 10000),
    inject_error=None,
    prebuilt_tables=None,
):
    """Run full zero-float certification for C_113a v2 (Capped Eriksson + 3-disc +
    Optimal 3rd-Order Bonferroni + 2D Edmonds 3-Blossom T_SL3).
    """
    t0 = time.monotonic_ns()

    if inject_error == "bad_a":
        a_frac = Fraction(1, 1)
    if inject_error == "bad_b0":
        b0_frac = a_frac
    if inject_error == "neg_grid":
        nx_base = -1
    if inject_error == "raise_target":
        target_frac = Fraction(2780, 10000)

    check(type(a_frac) is Fraction and type(b0_frac) is Fraction, "a and b0 must be exact Fraction")
    check(type(target_frac) is Fraction and target_frac > Fraction(0), "target_frac must be positive Fraction")
    check(Fraction(0) < a_frac < Fraction(1), "a must lie strictly in (0, 1)")
    check(Fraction(0) < b0_frac < a_frac, "b0 must lie strictly in (0, a)")
    check(b0_frac <= 2 * a_frac - Fraction(1), "b0 <= 2*a - 1 required for monotone du/ds2 < 0")
    check(s_split_base_frac > Fraction(1), "s_split_base must exceed 1")
    check(s_split_b3_frac > Fraction(1), "s_split_b3 must exceed 1")
    check(s_cap_cut_frac > Fraction(1) and s_cap_b2_frac > Fraction(1), "s_cap must exceed 1")
    check(n1_main >= 100 and nx_base >= 10 and ns_base_inner >= 10 and ns_base_outer >= 4, "grid too small")
    check(nx_cut >= 2 and ns_cut >= 2 and nu_cut >= 2, "cut grid too small")
    check(
        nx_b3_lo >= 1 and nx_b3_hi >= 2 and sub_m2 >= 1 and ns_b2 >= 2 and m_vcut >= 2 and ns_b3_inner >= 2 and ns_b3_outer >= 1 and ngap_b3 >= 1,
        "bonf3 grid too small",
    )
    check(
        type(n1_main) is int and type(nx_base) is int and type(ns_base_inner) is int and type(ns_base_outer) is int
        and type(blossom_scale) is int and blossom_scale >= 0,
        "grid parameters and blossom_scale must be integers (blossom_scale >= 0)",
    )

    # Built-in exact finite 6-point two-blossom Edmonds dual check
    if inject_error == "two_blossom_crossing":
        exact_check_finite_edmonds_6pt(a_frac, b0_frac, omit_two_blossom_guard=True)
    else:
        exact_check_finite_edmonds_6pt(a_frac, b0_frac, omit_two_blossom_guard=False)

    if inject_error == "overlapping_blossom":
        planted = [(0, 1, 2), (1, 2, 3)]
        seen = set()
        for T in planted:
            for u in T:
                check(u not in seen, "Blossom disjointness violated: overlapping 3-sets")
                seen.add(u)

    # 1. Self-contained pi bracket (exact (1/2)*E[R] = 1/4 in R^2!)
    pi_lo, pi_hi = bracket_pi()
    pi_lo_fp = frac_floor_fp(pi_lo)
    pi_hi_fp = frac_ceil_fp(pi_hi)
    check(PI_FLOOR_EXACT_FP == pi_lo_fp, "PI_FLOOR_EXACT_FP mismatch with bracket_pi")
    pi_half_lo_fp = frac_floor_fp(pi_lo / Fraction(2))
    pi_half_hi_fp = frac_ceil_fp(pi_hi / Fraction(2))

    # 2. Build (or copy prebuilt) and UNCONDITIONALLY verify ALL 5 lookup tables on EVERY run!
    if prebuilt_tables is not None:
        A_lo, A_hi, D_lo, C_lo, C_hi, F52_lo, F52_hi, M52_hi, F72_lo, F72_hi, M72_hi, F92_lo, F92_hi, M92_hi = (
            list(t) for t in prebuilt_tables
        )
    else:
        A_lo, A_hi, D_lo = build_asin_table()
        C_lo, C_hi = build_cos_table()
        F52_lo, F52_hi, M52_hi = build_halfpow_table(5, TAB52_STEP, TAB52_MAX_Y)
        F72_lo, F72_hi, M72_hi = build_halfpow_table(7, TAB72_STEP, TAB72_MAX_Y)
        F92_lo, F92_hi, M92_hi = build_halfpow_table(9, TAB92_STEP, TAB92_MAX_Y)

    if inject_error == "corrupt_asin_table":
        A_hi[ASIN_N] -= 5
    if inject_error == "corrupt_cos_table":
        C_hi[64] -= 50
        C_lo[64] -= 50
    if inject_error == "corrupt_f52_table":
        F52_hi[10] -= 5
    if inject_error == "corrupt_f72_table":
        F72_lo[10] += 5
    if inject_error == "corrupt_f92_table":
        F92_hi[10] -= 5

    verify_asin_table(A_lo, A_hi, D_lo, pi_lo, pi_hi)
    verify_cos_table(C_lo, C_hi, pi_lo_fp, pi_hi_fp)
    verify_halfpow_table(5, TAB52_STEP, TAB52_MAX_Y, F52_lo, F52_hi, M52_hi, "f52")
    verify_halfpow_table(7, TAB72_STEP, TAB72_MAX_Y, F72_lo, F72_hi, M72_hi, "f72")
    verify_halfpow_table(9, TAB92_STEP, TAB92_MAX_Y, F92_lo, F92_hi, M92_hi, "f92")

    (
        asin_lb_half,
        asin_ub_half,
        cos_ub_monotone,
        acos_lo,
        acos_hi,
        acos_lo_hi_pair,
        circle_inter_tilde_lo,
        circle_inter_tilde_hi,
        A_tilde_lo,
        A_tilde_hi,
    ) = make_trig_and_area_ops(A_lo, A_hi, D_lo, C_lo, C_hi, pi_lo_fp, pi_hi_fp, pi_half_lo_fp, pi_half_hi_fp)

    loc_S = S
    loc_S2 = S2
    H2_8_COS = (loc_S + 8 * COS_STEP * COS_STEP - 1) // (8 * COS_STEP * COS_STEP) + 2

    def cos_sin_fast_fp(th_fp):
        """Exact O(1) table-interpolated (cos_lo, cos_hi, sin_lo, sin_hi) on [0, pi_lo_fp],
        using |cos''(x)| <= 1 => linear interpolation error <= h^2 / 8 = 1 / (8 * COS_STEP^2).
        """
        check(0 <= th_fp <= pi_lo_fp, "cos_sin_fast_fp requires 0 <= th_fp <= pi_lo_fp")
        sc = th_fp * COS_STEP
        k = sc // loc_S
        if k >= COS_MAX_K:
            k = COS_MAX_K - 1
            rem = loc_S
        else:
            rem = sc - k * loc_S
        c0l = C_lo[k]
        c1l = C_lo[k + 1]
        clo = c0l + (rem * (c1l - c0l)) // loc_S - H2_8_COS
        if clo < -loc_S:
            clo = -loc_S
        c0h = C_hi[k]
        c1h = C_hi[k + 1]
        chi = c0h - ((rem * (c0h - c1h)) // loc_S) + H2_8_COS
        if chi > loc_S:
            chi = loc_S
        ac_lo = -clo if clo < 0 else clo
        ac_hi = -chi if chi < 0 else chi
        cmax = ac_lo if ac_lo >= ac_hi else ac_hi
        cmin = 0 if (clo <= 0 <= chi) else (ac_lo if ac_lo <= ac_hi else ac_hi)
        slo = isqrt(loc_S2 - cmax * cmax) if cmax < loc_S else 0
        shi = isqrt_ceil(loc_S2 - cmin * cmin) if cmin < loc_S else 0
        return clo, chi, slo, shi

    def f52_ub(y_fp):
        check(y_fp >= 0, "f52_ub requires y_fp >= 0")
        scaled = y_fp * TAB52_STEP
        k = scaled // loc_S
        if k >= TAB52_N:
            return f52_exact_hi(y_fp)
        fh_k = F52_hi[k]
        return fh_k - ((scaled - k * loc_S) * (fh_k - F52_hi[k + 1])) // loc_S

    def f52_lb(y_fp):
        check(y_fp >= 0, "f52_lb requires y_fp >= 0")
        scaled = y_fp * TAB52_STEP
        k = scaled // loc_S
        if k >= TAB52_N:
            return f52_exact_lo(y_fp)
        val = F52_lo[k] - ((scaled - k * loc_S) * M52_hi[k] + loc_S - 1) // loc_S
        return val if val > 0 else 0

    def f72_ub(y_fp):
        check(y_fp >= 0, "f72_ub requires y_fp >= 0")
        scaled = y_fp * TAB72_STEP
        k = scaled // loc_S
        if k >= TAB72_N:
            return f72_exact_hi(y_fp)
        fh_k = F72_hi[k]
        return fh_k - ((scaled - k * loc_S) * (fh_k - F72_hi[k + 1])) // loc_S

    def f72_lb(y_fp):
        check(y_fp >= 0, "f72_lb requires y_fp >= 0")
        scaled = y_fp * TAB72_STEP
        k = scaled // loc_S
        if k >= TAB72_N:
            return f72_exact_lo(y_fp)
        val = F72_lo[k] - ((scaled - k * loc_S) * M72_hi[k] + loc_S - 1) // loc_S
        return val if val > 0 else 0

    def f92_ub(y_fp):
        check(y_fp >= 0, "f92_ub requires y_fp >= 0")
        scaled = y_fp * TAB92_STEP
        k = scaled // loc_S
        if k >= TAB92_N:
            return f92_exact_hi(y_fp)
        fh_k = F92_hi[k]
        return fh_k - ((scaled - k * loc_S) * (fh_k - F92_hi[k + 1])) // loc_S

    def f92_lb(y_fp):
        check(y_fp >= 0, "f92_lb requires y_fp >= 0")
        scaled = y_fp * TAB92_STEP
        k = scaled // loc_S
        if k >= TAB92_N:
            return f92_exact_lo(y_fp)
        val = F92_lo[k] - ((scaled - k * loc_S) * M92_hi[k] + loc_S - 1) // loc_S
        return val if val > 0 else 0

    t_setup = time.monotonic_ns()

    # 3. Term 1: 1D exact lower bound on I_main(b0)
    dx1_frac = b0_frac / Fraction(n1_main)
    main_sum_fp = 0
    for i in range(1, n1_main + 1):
        x1 = dx1_frac * Fraction(i)
        b1_fp = frac_floor_fp(Fraction(1) - x1 / a_frac)
        B1_lo = A_tilde_lo(loc_S, b1_fp)
        term_hi = f32_exact_hi(B1_lo)
        if loc_S > term_hi:
            main_sum_fp += loc_S - term_hi
    I_main_lo = Fraction(main_sum_fp, loc_S) * dx1_frac
    t_main = time.monotonic_ns()

    # 4. Term 2: 2D exact upper bound on I_base(b0) (two-zone graded + uniform s-partition)
    dx_b_frac = b0_frac / Fraction(nx_base)
    one_m_a = Fraction(1) - a_frac
    inv_a_lo = frac_floor_fp(Fraction(1) / a_frac)
    inv_a_hi = frac_ceil_fp(Fraction(1) / a_frac)

    W_bi = ns_base_inner * ns_base_inner
    W_bi_frac = Fraction(W_bi)
    C_bi = [j * j for j in range(ns_base_inner + 1)]
    w_bi = [2 * j + 1 for j in range(ns_base_inner)]
    s_split_m1_frac = s_split_base_frac - Fraction(1)
    s_split_lo_fp = frac_floor_fp(s_split_base_frac)
    s_split_hi_fp = frac_ceil_fp(s_split_base_frac)
    ns_bo_frac = Fraction(ns_base_outer)

    I_base_hi = Fraction(0)
    loc_F52_lo = F52_lo
    loc_F52_hi = F52_hi
    loc_M52_hi = M52_hi
    loc_step52 = TAB52_STEP
    loc_tab52_n = TAB52_N
    loc_isqrt = isqrt

    def eval_base_box_hi(s0_fp, s_mid_hi_fp, b1_fp, B0_hi):
        c_lo_fp = b1_fp + ((s0_fp - loc_S) * inv_a_lo) // loc_S
        s0_sq = s0_fp * s0_fp
        c2_raw = c_lo_fp * c_lo_fp
        u1_num = s0_sq + loc_S2 - c2_raw
        two_s0 = 2 * s0_fp
        u1_lo = u1_num // two_s0
        u1_hi = -((-u1_num) // two_s0)
        if u1_hi > loc_S:
            u1_hi = loc_S
        elif u1_hi < -loc_S:
            u1_hi = -loc_S
        if u1_lo < -loc_S:
            u1_lo = -loc_S
        elif u1_lo > loc_S:
            u1_lo = loc_S
        th0_lo_fp, a1_hi_fp = acos_lo_hi_pair(u1_lo, u1_hi)
        ang_hi_fp = 3 * (loc_S - (th0_lo_fp * loc_S) // pi_hi_fp)
        if ang_hi_fp <= 0:
            return 0
        if c_lo_fp <= 0:
            A_lo_fp = 0
        elif s0_fp >= loc_S + c_lo_fp:
            A_lo_fp = c2_raw // loc_S
        else:
            diff_sc = loc_S - c_lo_fp if loc_S >= c_lo_fp else c_lo_fp - loc_S
            if s0_fp <= diff_sc:
                A_lo_fp = 0 if c_lo_fp <= loc_S else (c2_raw // loc_S - loc_S)
            else:
                u2_lo = ((s0_sq + c2_raw - loc_S2) * loc_S) // (two_s0 * c_lo_fp)
                if u2_lo < -loc_S:
                    u2_lo = -loc_S
                elif u2_lo > loc_S:
                    u2_lo = loc_S
                W = (
                    (s0_fp + loc_S + c_lo_fp)
                    * (s0_fp + loc_S - c_lo_fp)
                    * (s0_fp - loc_S + c_lo_fp)
                    * (loc_S + c_lo_fp - s0_fp)
                )
                half_sq_lo = loc_isqrt(W) // (2 * loc_S)
                L_hi = a1_hi_fp + (c2_raw * acos_hi(u2_lo) + loc_S2 - 1) // loc_S2 - half_sq_lo
                if L_hi < 0:
                    L_hi = 0
                val_a = (c2_raw // loc_S) - (L_hi * loc_S + pi_lo_fp - 1) // pi_lo_fp
                A_lo_fp = val_a if val_a > 0 else 0
        geom_hi_fp = (ang_hi_fp * s_mid_hi_fp + loc_S - 1) // loc_S
        sc1 = A_lo_fp * loc_step52
        k1 = sc1 // loc_S
        if k1 >= loc_tab52_n:
            fa_ub = f52_exact_hi(A_lo_fp)
        else:
            fh1 = loc_F52_hi[k1]
            fa_ub = fh1 - ((sc1 - k1 * loc_S) * (fh1 - loc_F52_hi[k1 + 1])) // loc_S
        ab_fp = A_lo_fp + B0_hi
        sc2 = ab_fp * loc_step52
        k2 = sc2 // loc_S
        if k2 >= loc_tab52_n:
            fab_lb = f52_exact_lo(ab_fp)
        else:
            v2 = loc_F52_lo[k2] - ((sc2 - k2 * loc_S) * loc_M52_hi[k2] + loc_S - 1) // loc_S
            fab_lb = v2 if v2 > 0 else 0
        F_hi_fp = fa_ub - fab_lb
        if F_hi_fp <= 0:
            return 0
        return (geom_hi_fp * F_hi_fp + loc_S - 1) // loc_S

    for ix in range(nx_base):
        x0_frac = dx_b_frac * Fraction(ix)
        x1_frac = dx_b_frac * Fraction(ix + 1)
        b0_fp = frac_ceil_fp(Fraction(1) - x0_frac / a_frac)
        b1_fp = frac_floor_fp(Fraction(1) - x1_frac / a_frac)
        B0_hi = A_tilde_hi(loc_S, b0_fp)

        m1_m1_frac = x1_frac / one_m_a
        z1_len_frac = m1_m1_frac if m1_m1_frac <= s_split_m1_frac else s_split_m1_frac
        z1_lo_fp = frac_floor_fp(z1_len_frac)
        z1_hi_fp = frac_ceil_fp(z1_len_frac)
        # Adaptive ns_bi_loc proportional to sqrt(z1_len / s_split_m1) (constant ds for quadratic grading!)
        if z1_len_frac >= s_split_m1_frac:
            ns_bi_loc = ns_base_inner
            W_bi_loc = W_bi
            W_bi_loc_fr = W_bi_frac
            C_bi_loc = C_bi
            w_bi_loc = w_bi
        else:
            r_bi = (ns_base_inner * ns_base_inner * z1_len_frac) / s_split_m1_frac
            ns_bi_loc = isqrt_ceil((r_bi.numerator + r_bi.denominator - 1) // r_bi.denominator)
            if ns_bi_loc < 32:
                ns_bi_loc = 32
            if ns_bi_loc > ns_base_inner:
                ns_bi_loc = ns_base_inner
            W_bi_loc = ns_bi_loc * ns_bi_loc
            W_bi_loc_fr = Fraction(W_bi_loc)
            C_bi_loc = [j * j for j in range(ns_bi_loc + 1)]
            w_bi_loc = [2 * j + 1 for j in range(ns_bi_loc)]
        row_z1_fp = 0
        two_W_bi = 2 * W_bi_loc
        for js in range(ns_bi_loc):
            s0_fp = loc_S + (z1_lo_fp * C_bi_loc[js]) // W_bi_loc
            s_mid_hi_fp = loc_S + (z1_hi_fp * (C_bi_loc[js] + C_bi_loc[js + 1]) + two_W_bi - 1) // two_W_bi
            box_hi_fp = eval_base_box_hi(s0_fp, s_mid_hi_fp, b1_fp, B0_hi)
            if box_hi_fp > 0:
                row_z1_fp += w_bi_loc[js] * box_hi_fp
        I_base_hi += Fraction(row_z1_fp, loc_S) * (z1_len_frac / W_bi_loc_fr) * dx_b_frac

        if m1_m1_frac > s_split_m1_frac:
            z2_len_frac = m1_m1_frac - s_split_m1_frac
            ds2_frac = z2_len_frac / ns_bo_frac
            ds2_lo_fp = frac_floor_fp(ds2_frac)
            row_z2_fp = 0
            for js in range(ns_base_outer):
                s0_fp = s_split_lo_fp + js * ds2_lo_fp
                s_mid_hi_fp = frac_ceil_fp(s_split_base_frac + Fraction(2 * js + 1, 2) * ds2_frac)
                row_z2_fp += eval_base_box_hi(s0_fp, s_mid_hi_fp, b1_fp, B0_hi)
            I_base_hi += Fraction(row_z2_fp, loc_S) * ds2_frac * dx_b_frac
    t_base = time.monotonic_ns()

    # 5. Term 3: 3D exact lower bound on I_cut(b0) (3-disc overlap, multi-slab trapezoids)
    dx_c_frac = b0_frac / Fraction(nx_cut)
    W_cut = ns_cut * ns_cut
    W_cut_frac = Fraction(W_cut)
    C_cut = [j * j for j in range(ns_cut + 1)]
    w_cut = [2 * j + 1 for j in range(ns_cut)]
    s_cap_cut_m1 = s_cap_cut_frac - Fraction(1)

    I_cut_lo = Fraction(0)
    cut_boxes_positive = 0

    for ix in range(1, nx_cut):
        x0_frac = dx_c_frac * Fraction(ix)
        x1_frac = dx_c_frac * Fraction(ix + 1)
        b0_fp = frac_ceil_fp(Fraction(1) - x0_frac / a_frac)
        b1_fp = frac_floor_fp(Fraction(1) - x1_frac / a_frac)
        B0_hi = A_tilde_hi(loc_S, b0_fp)

        m0_m1_frac = x0_frac / one_m_a
        smax_m1_frac = m0_m1_frac if m0_m1_frac <= s_cap_cut_m1 else s_cap_cut_m1
        check(smax_m1_frac <= m0_m1_frac, "I_cut s-domain exceeds m(x0)")
        sm1_lo_fp = frac_floor_fp(smax_m1_frac)
        sm1_hi_fp = frac_ceil_fp(smax_m1_frac)
        if smax_m1_frac >= s_cap_cut_m1:
            ns_c_loc = ns_cut
            W_c_loc = W_cut
            W_c_loc_fr = W_cut_frac
            C_c_loc = C_cut
            w_c_loc = w_cut
        else:
            r_c = (ns_cut * ns_cut * smax_m1_frac) / s_cap_cut_m1
            ns_c_loc = isqrt_ceil((r_c.numerator + r_c.denominator - 1) // r_c.denominator)
            if ns_c_loc < 12:
                ns_c_loc = 12
            if ns_c_loc > ns_cut:
                ns_c_loc = ns_cut
            W_c_loc = ns_c_loc * ns_c_loc
            W_c_loc_fr = Fraction(W_c_loc)
            C_c_loc = [j * j for j in range(ns_c_loc + 1)]
            w_c_loc = [2 * j + 1 for j in range(ns_c_loc)]

        slice_lo_fp = 0
        for js in range(ns_c_loc):
            s0_fp = loc_S + (sm1_lo_fp * C_c_loc[js]) // W_c_loc
            s1_fp = loc_S + (sm1_hi_fp * C_c_loc[js + 1] + W_c_loc - 1) // W_c_loc

            c_lo_fp = b1_fp + ((s0_fp - loc_S) * inv_a_lo) // loc_S
            c_hi_fp = b0_fp + ((s1_fp - loc_S) * inv_a_hi + loc_S - 1) // loc_S
            if c_lo_fp <= 0:
                continue

            U_lo_fp = (s1_fp * s1_fp + loc_S2 - c_hi_fp * c_hi_fp) // (2 * s1_fp)
            if U_lo_fp > loc_S:
                U_lo_fp = loc_S
            if U_lo_fp <= -loc_S:
                continue

            cb = c_lo_fp + b1_fp
            u_start = (s0_fp * s0_fp + loc_S2 - cb * cb) // (2 * s0_fp)
            if u_start < -loc_S:
                u_start = -loc_S
            if U_lo_fp <= u_start + nu_cut:
                continue

            A_hi_fp = A_tilde_hi(s1_fp, c_hi_fp)
            base_ub = f52_ub(A_hi_fp + B0_hi)
            if f52_lb(A_hi_fp) <= base_ub:
                continue
            du_base = (U_lo_fp - u_start) // nu_cut
            if du_base <= 0:
                continue

            th_sum_fp = 0
            u0_k = u_start
            for _ in range(nu_cut):
                u1_k = u0_k + du_base
                dth_lo = acos_lo(u0_k) - acos_hi(u1_k)
                if dth_lo > 0:
                    v_lo_fp = slab_cut_tilde_lo(b1_fp, s0_fp, u0_k, c_lo_fp, pi_hi_fp)
                    if inject_error == "flip_cut_sign":
                        v_lo_fp = B0_hi + loc_S
                    check(v_lo_fp <= B0_hi, "Geometric invariant violated: v_lo > B0_hi")
                    if v_lo_fp > 0:
                        cut_boxes_positive += 1
                        cut_lb = f52_lb(A_hi_fp + B0_hi - v_lo_fp)
                        if cut_lb > base_ub:
                            th_sum_fp += ((cut_lb - base_ub) * dth_lo) // loc_S
                u0_k = u1_k
            if th_sum_fp > 0:
                s_mid_lo_fp = loc_S + (sm1_lo_fp * (C_c_loc[js] + C_c_loc[js + 1])) // (2 * W_c_loc)
                slice_lo_fp += w_c_loc[js] * ((s_mid_lo_fp * th_sum_fp) // loc_S)
        I_cut_lo += (Fraction(3) / pi_hi) * Fraction(slice_lo_fp, loc_S) * (smax_m1_frac / W_c_loc_fr) * dx_c_frac
    t_cut = time.monotonic_ns()

    # 6. Term 4 (NEW): Optimal 3rd-Order Bonferroni on [0, b0]:
    #    1_{N=0} >= 1 - N + c2*N*(N-1) - c3*N*(N-1)*(N-2) for all 0 <= N <= K(b),
    #    with two-zone x-partition ([0, b0/3] coarse + [b0/3, b0] fine where 95% of M2 lives),
    #    fine-subslice V_cut-level shell lower bound M2_lo, and 6-ordering gap-split M3_hi!
    x_split_b3 = b0_frac / Fraction(3)
    dx_b3_lo_fr = x_split_b3 / Fraction(nx_b3_lo)
    dx_b3_hi_fr = (b0_frac - x_split_b3) / Fraction(nx_b3_hi)
    b3_slices = []
    b3_slices.append((dx_b3_lo_fr / Fraction(2), dx_b3_lo_fr, 1))
    for ix in range(1, nx_b3_lo):
        b3_slices.append((dx_b3_lo_fr * Fraction(ix), dx_b3_lo_fr * Fraction(ix + 1), max(1, sub_m2 // 2)))
    for ix in range(nx_b3_hi):
        b3_slices.append((x_split_b3 + dx_b3_hi_fr * Fraction(ix), x_split_b3 + dx_b3_hi_fr * Fraction(ix + 1), sub_m2))

    s_cap_b2_lo_fp = frac_floor_fp(s_cap_b2_frac)
    s_split_b3_fp = frac_floor_fp(s_split_b3_frac)

    I_bonf2_only_lo = Fraction(0)
    I_bonf3_lo = Fraction(0)
    bonf_K_range = [10 ** 9, 0]
    bonf3_slices_upgraded = 0
    bonf3_slice_audit = []
    coeff_m2 = Fraction(15, 4) / (pi_hi * pi_hi)
    coeff_m3 = Fraction(105, 8) / (pi_lo * pi_lo * pi_lo)
    P_hi_fp = 2 * pi_hi_fp
    A_FAST_THRESH = (7 * loc_S) // 2

    def D_cap_hi(b_fp, c_ext_fp, s0_fp, th_fp):
        """Exact UPPER bound on |(B(e1, b) setminus B(0, 1)) cap B(z(s0, th), c_ext)| / pi scaled by S.
        Computes |B(e1, b) cap B(z0, c_ext)|_hi - |B(0, 1) cap B(e1, b) cap B(z0, c_in)|_lo.
        Note: s0_fp and chi are both on the S scale, so 2 * s0_fp * chi is on the S^2 scale!
        """
        clo, chi, slo, shi = cos_sin_fast_fp(th_fp)
        d2_lo = s0_fp * s0_fp + loc_S2 - 2 * s0_fp * chi
        d_lo = loc_isqrt(d2_lo) if d2_lo > 0 else 0
        if d_lo >= b_fp + c_ext_fp:
            return 0
        cap2_hi = circle_inter_tilde_hi(b_fp, c_ext_fp, d_lo)
        zxl = (s0_fp * clo) // loc_S
        zxh = (s0_fp * chi + loc_S - 1) // loc_S
        zyl = (s0_fp * slo) // loc_S
        zyh = (s0_fp * shi + loc_S - 1) // loc_S
        zxm = (zxl + zxh) // 2
        zym = (zyl + zyh) // 2
        eps = (zxh - zxl) + (zyh - zyl) + 4
        c_in = c_ext_fp - eps
        sub3_lo = inter3_01_eb_zc_lo(b_fp, c_in, zxm, zym, pi_hi_fp, 8) if c_in > 0 else 0
        val = cap2_hi - sub3_lo
        return val if val > 0 else 0

    def compute_m2_subslice_lo(sx0_frac, sx1_frac, dx_sub_fr):
        """Exact LOWER bound on int_{sx0}^{sx1} M2(x) dx via sqrt-adaptive shared-node s-grid,
        exact monotone u12_lo, and pre-filtered V_cut angular bands.
        """
        if sx0_frac <= Fraction(0):
            return Fraction(0)
        sb0_fp = frac_ceil_fp(Fraction(1) - sx0_frac / a_frac)
        sb1_fp = frac_floor_fp(Fraction(1) - sx1_frac / a_frac)
        if sb1_fp <= 0:
            return Fraction(0)
        sB1_lo = A_tilde_lo(loc_S, sb1_fp)
        if sB1_lo <= 0:
            return Fraction(0)
        sm0_lo_fp = frac_floor_fp(Fraction(1) + sx0_frac / one_m_a)
        smax2_lo_fp = sm0_lo_fp if sm0_lo_fp <= s_cap_b2_lo_fp else s_cap_b2_lo_fp
        if smax2_lo_fp <= loc_S + 2:
            return Fraction(0)
        sm2_span = smax2_lo_fp - loc_S
        full_span2 = s_cap_b2_lo_fp - loc_S
        # Adaptive ns2_loc proportional to sqrt(sm2_span / full_span2) (constant ds for quadratic grading!)
        if sm2_span >= full_span2 or ns_b2 < 10:
            ns2_loc = ns_b2
        else:
            ns2_loc = isqrt_ceil((ns_b2 * ns_b2 * sm2_span + full_span2 - 1) // full_span2)
            if ns2_loc < 12:
                ns2_loc = 12
            if ns2_loc > ns_b2:
                ns2_loc = ns_b2
        W2_loc = ns2_loc * ns2_loc
        raw2 = [loc_S + (sm2_span * j * j) // W2_loc for j in range(ns2_loc + 1)]
        s2_nodes = [raw2[0]]
        for nd in raw2[1:]:
            if nd > s2_nodes[-1]:
                s2_nodes.append(nd)
        n2_loc = len(s2_nodes) - 1
        if n2_loc < 1:
            return Fraction(0)

        rem_B_lo = [(r * sB1_lo) // m_vcut for r in range(m_vcut + 1)]
        s2_info = []
        for js in range(n2_loc):
            s0_fp = s2_nodes[js]
            s1_fp = s2_nodes[js + 1]
            s_wt_lo = (s1_fp * s1_fp - s0_fp * s0_fp) // (2 * loc_S)
            c_hi_fp = sb0_fp + ((s1_fp - loc_S) * inv_a_hi + loc_S - 1) // loc_S
            A_hi_fp = A_tilde_hi(s1_fp, c_hi_fp)
            u0_lo = (s1_fp * s1_fp + loc_S2 - c_hi_fp * c_hi_fp) // (2 * s1_fp)
            a0_hi = pi_lo_fp if u0_lo <= -loc_S else acos_hi(loc_S if u0_lo > loc_S else u0_lo)
            if a0_hi > pi_lo_fp:
                a0_hi = pi_lo_fp

            gams = [pi_lo_fp] * (m_vcut + 1)
            # Exact zero-inflation nested-ball inclusion: because 0 < a < 1 => dc/ds = 1/a > 1,
            # for every s in [s0, s1] and x in [sx0, sx1]:
            #   |p - z(s1, th)| <= c(x, s) + (s1 - s) = c(x, s1) - (1/a - 1)*(s1 - s) <= c(x, s1) <= c_hi_fp,
            # hence B(z(s, th), c(x, s)) subset B(z(s1, th), c_hi_fp) with ZERO radius inflation!
            d0_disj = sb1_fp + c_hi_fp
            u_disj_lo = (s1_fp * s1_fp + loc_S2 - d0_disj * d0_disj) // (2 * s1_fp)
            if u_disj_lo <= -loc_S:
                th_hi_lim = pi_lo_fp
            else:
                th_hi_lim = acos_hi(loc_S if u_disj_lo > loc_S else u_disj_lo)
                if th_hi_lim < a0_hi:
                    th_hi_lim = a0_hi
                if th_hi_lim > pi_lo_fp:
                    th_hi_lim = pi_lo_fp
            gams[1] = th_hi_lim
            th_prev = a0_hi
            for k in range(m_vcut - 1, 0, -1):
                tgt = rem_B_lo[k]
                if D_cap_hi(sb1_fp, c_hi_fp, s1_fp, th_prev) <= tgt:
                    gk = th_prev
                elif D_cap_hi(sb1_fp, c_hi_fp, s1_fp, th_hi_lim) > tgt:
                    gk = pi_lo_fp
                else:
                    tl = th_prev
                    th = th_hi_lim
                    for _ in range(8):
                        tm = (tl + th) // 2
                        if D_cap_hi(sb1_fp, c_hi_fp, s1_fp, tm) <= tgt:
                            th = tm
                        else:
                            tl = tm
                    gk = th
                    th_prev = tl
                if k < m_vcut - 1 and gk < gams[k + 2]:
                    gk = gams[k + 2]
                gams[k + 1] = gk
            # Pre-filter strictly non-empty angular bands (k, a_lo, a_hi)!
            bands = [(k, gams[k + 1], gams[k]) for k in range(m_vcut) if gams[k] > gams[k + 1]]
            s2_info.append((s0_fp, s1_fp, s_wt_lo, c_hi_fp, A_hi_fp, bands))

        P_lo = 2 * pi_lo_fp
        sub_m2_fp = 0
        for i1 in range(n2_loc):
            s1_0, s1_1, wt1, c1_hi, A1_hi, b1_list = s2_info[i1]
            if not b1_list:
                continue
            s1_0_sq = s1_0 * s1_0
            s1_1_sq = s1_1 * s1_1
            for i2 in range(i1, n2_loc):
                s2_0, s2_1, wt2, c2_hi, A2_hi, b2_list = s2_info[i2]
                if not b2_list:
                    continue
                mult = 1 if i1 == i2 else 2
                # Exact monotone lower bound on u(x, s1, s2) for x in [sx0, sx1], s1 <= s2:
                # du/dx > 0 => x = sx0; du/ds2 < 0 (since b0 <= 2a - 1) => s2 = s2_1;
                # minimize (s1^2 + K)/(2*s1*s2_1) over s1 in [s1_0, s1_1] where K = s2_1^2 - c2_hi^2!
                K_val = s2_1 * s2_1 - c2_hi * c2_hi
                if K_val <= s1_0_sq:
                    u12_lo = ((s1_0_sq + K_val) * loc_S) // (2 * s1_0 * s2_1)
                elif K_val >= s1_1_sq:
                    u12_lo = ((s1_1_sq + K_val) * loc_S) // (2 * s1_1 * s2_1)
                else:
                    u12_lo = (loc_isqrt(K_val) * loc_S) // s2_1
                if u12_lo <= -loc_S:
                    continue
                beta_hi = acos_hi(loc_S if u12_lo > loc_S else u12_lo)
                if beta_hi >= pi_lo_fp:
                    continue
                if beta_hi < 0:
                    beta_hi = 0
                c_far = P_lo - beta_hi

                Y_hi = A1_hi + A2_hi
                f72_Y_lb = f72_lb(Y_hi)
                if (len(b1_list) == 1 and len(b2_list) == 1) or Y_hi >= 6 * loc_S:
                    k1, a1_lo, a1_hi = b1_list[0]
                    k2, a2_lo, a2_hi = b2_list[0]
                    r_idx = m_vcut - k1 - k2
                    if r_idx > 0:
                        dg_lo = f72_Y_lb - f72_ub(Y_hi + rem_B_lo[r_idx])
                        if dg_lo > 0:
                            om_lo = band_omega_area_lo(a1_lo, a1_hi, a2_lo, a2_hi, beta_hi, pi_lo_fp)
                            if om_lo > 0:
                                w12_lo = (wt1 * wt2) // loc_S
                                sub_m2_fp += mult * ((w12_lo * ((dg_lo * om_lo) // loc_S)) // loc_S)
                    continue
                dg_arr = [0] * (m_vcut + 1)
                for r in range(1, m_vcut + 1):
                    v = f72_Y_lb - f72_ub(Y_hi + rem_B_lo[r])
                    dg_arr[r] = v if v > 0 else 0

                pair_acc = 0
                for k1, a1_lo, a1_hi in b1_list:
                    k2_lim = m_vcut - k1
                    H1 = a1_hi - a1_lo
                    for k2, a2_lo, a2_hi in b2_list:
                        if k2 >= k2_lim:
                            break
                        dg_lo = dg_arr[k2_lim - k2]
                        if dg_lo <= 0:
                            continue
                        # Inlined band_omega_area_lo (exact same arithmetic, avoids 2M Python call frames!)
                        H2 = a2_hi - a2_lo
                        res = 0
                        aa = a1_lo - beta_hi - a2_lo
                        bb = a1_hi - beta_hi - a2_lo
                        if bb > 0:
                            r0 = aa if aa > 0 else 0
                            r1 = bb if bb < H2 else H2
                            if r1 > r0:
                                res += r1 * r1 - r0 * r0
                            f0 = aa if aa > H2 else H2
                            if bb > f0:
                                res += 2 * H2 * (bb - f0)
                        aa = a2_lo - beta_hi - a1_lo
                        bb = a2_hi - beta_hi - a1_lo
                        if bb > 0:
                            r0 = aa if aa > 0 else 0
                            r1 = bb if bb < H1 else H1
                            if r1 > r0:
                                res += r1 * r1 - r0 * r0
                            f0 = aa if aa > H1 else H1
                            if bb > f0:
                                res += 2 * H1 * (bb - f0)
                        u2 = P_lo - a2_hi
                        v2 = P_lo - a2_lo
                        opp = 0
                        aa = u2 - beta_hi - a1_lo
                        bb = v2 - beta_hi - a1_lo
                        if bb > 0:
                            r0 = aa if aa > 0 else 0
                            r1 = bb if bb < H1 else H1
                            if r1 > r0:
                                opp += r1 * r1 - r0 * r0
                            f0 = aa if aa > H1 else H1
                            if bb > f0:
                                opp += 2 * H1 * (bb - f0)
                        aa = u2 - c_far - a1_lo
                        bb = v2 - c_far - a1_lo
                        if bb > 0:
                            r0 = aa if aa > 0 else 0
                            r1 = bb if bb < H1 else H1
                            if r1 > r0:
                                opp -= r1 * r1 - r0 * r0
                            f0 = aa if aa > H1 else H1
                            if bb > f0:
                                opp -= 2 * H1 * (bb - f0)
                        if opp > 0:
                            res += opp
                        if res > 0:
                            pair_acc += (dg_lo * (res // loc_S)) // loc_S
                if pair_acc > 0:
                    w12_lo = (wt1 * wt2) // loc_S
                    sub_m2_fp += mult * ((w12_lo * pair_acc) // loc_S)
        return coeff_m2 * Fraction(sub_m2_fp, loc_S) * dx_sub_fr

    for x0_frac, x1_frac, sub_loc in b3_slices:
        dx_slice_frac = x1_frac - x0_frac
        b0_fp = frac_ceil_fp(Fraction(1) - x0_frac / a_frac)
        b1_fp = frac_floor_fp(Fraction(1) - x1_frac / a_frac)
        if b1_fp <= 0:
            continue
        B0_hi = A_tilde_hi(loc_S, b0_fp)

        asin_b1_lo = asin_lb_half(b1_fp // 2)
        if asin_b1_lo <= 0:
            continue
        K_hi = (pi_hi_fp // asin_b1_lo) - 1
        if inject_error == "corrupt_packing_cap":
            K_hi = 1
        check(K_hi >= 5 and (K_hi + 2) * asin_b1_lo > pi_hi_fp, f"Packing cap invariant violated: K_hi={K_hi}")
        if K_hi < bonf_K_range[0]:
            bonf_K_range[0] = K_hi
        if K_hi > bonf_K_range[1]:
            bonf_K_range[1] = K_hi

        # --- Subterm 4A: Fine sub-sliced V_cut-level shell LOWER bound on M2([x0, x1]) ---
        dx_sub_loc = dx_slice_frac / Fraction(sub_loc)
        M2_lo_slice = Fraction(0)
        for isub in range(sub_loc):
            sx0 = x0_frac + dx_sub_loc * Fraction(isub)
            sx1 = sx0 + dx_sub_loc
            M2_lo_slice += compute_m2_subslice_lo(sx0, sx1, dx_sub_loc)
        I_bonf2_only_lo += M2_lo_slice / Fraction(K_hi)

        # --- Subterm 4B: Exact 6-ordering gap-split simplex UPPER bound on M3([x0, x1]) ---
        # Adaptive exact shared-node two-zone partition of [1, m(x1)]!
        m1_frac = Fraction(1) + x1_frac / one_m_a
        m1_lo_fp = frac_floor_fp(m1_frac)
        m1_hi_fp = frac_ceil_fp(m1_frac)
        if m1_lo_fp <= s_split_b3_fp:
            span_sp = s_split_b3_fp - loc_S
            n_in_loc = (ns_b3_inner * (m1_lo_fp - loc_S) + span_sp - 1) // span_sp
            if n_in_loc < 5:
                n_in_loc = 5
            if n_in_loc > ns_b3_inner:
                n_in_loc = ns_b3_inner
            raw_nodes = [loc_S + ((m1_lo_fp - loc_S) * j) // n_in_loc for j in range(n_in_loc)]
            raw_nodes.append(m1_hi_fp)
        else:
            raw_nodes = [loc_S + ((s_split_b3_fp - loc_S) * j) // ns_b3_inner for j in range(ns_b3_inner)]
            raw_nodes.extend(
                s_split_b3_fp + ((m1_lo_fp - s_split_b3_fp) * j) // ns_b3_outer for j in range(ns_b3_outer)
            )
            raw_nodes.append(m1_hi_fp)
        s_nodes = [raw_nodes[0]]
        for nd in raw_nodes[1:]:
            if nd > s_nodes[-1]:
                s_nodes.append(nd)
        n_b3 = len(s_nodes) - 1
        check(s_nodes[0] == loc_S and s_nodes[-1] == m1_hi_fp and n_b3 >= 1, "Invalid M3 s-node partition")

        s3_info = []
        for js in range(n_b3):
            s0_fp = s_nodes[js]
            s1_fp = s_nodes[js + 1]
            check(s0_fp <= m1_lo_fp, "M3 lower s-node exceeds m(x1)")
            c_lo_fp = b1_fp + ((s0_fp - loc_S) * inv_a_lo) // loc_S
            check(c_lo_fp <= s0_fp, "c_lo > s0 violates convexity of u(x1, s1, s2)")
            A_lo_fp = A_tilde_lo(s0_fp, c_lo_fp)
            r_half_fp = c_lo_fp // 2
            A_half_fp = A_tilde_lo(s0_fp, r_half_fp)
            u_hi_num = s0_fp * s0_fp + loc_S2 - c_lo_fp * c_lo_fp
            u_hi = -((-u_hi_num) // (2 * s0_fp))
            if u_hi > loc_S:
                u_hi = loc_S
            elif u_hi < -loc_S:
                u_hi = -loc_S
            a0_lo = acos_lo(u_hi)
            s_wt_fp = ((s1_fp * s1_fp - s0_fp * s0_fp) + 2 * loc_S - 1) // (2 * loc_S)
            s3_info.append((s0_fp, s1_fp, c_lo_fp, A_lo_fp, a0_lo, s_wt_fp, r_half_fp, A_half_fp))

        # Exact monotone pairwise beta_lo[i][j] + precomputed O(n_b3^2) gap segments!
        beta_lo_mat = [[0] * n_b3 for _ in range(n_b3)]
        pair_segs_fine = [[None] * n_b3 for _ in range(n_b3)]
        pair_segs_coarse = [[None] * n_b3 for _ in range(n_b3)]
        for i in range(n_b3):
            si0, si1, ci_lo, _, _, _, _, _ = s3_info[i]
            for j in range(i, n_b3):
                sj0, sj1, cj_lo, _, _, _, _, _ = s3_info[j]
                if i == j:
                    uij_hi = loc_S - (loc_S * ci_lo * ci_lo) // (2 * si0 * si0)
                else:
                    check(si1 <= sj0, "M3 off-diagonal box overlap")
                    n_a = (si0 * si0 + sj0 * sj0 - cj_lo * cj_lo) * loc_S
                    ua = -((-n_a) // (2 * si0 * sj0))
                    n_b = (si1 * si1 + sj0 * sj0 - cj_lo * cj_lo) * loc_S
                    ub = -((-n_b) // (2 * si1 * sj0))
                    uij_hi = ua if ua >= ub else ub
                if uij_hi > loc_S:
                    uij_hi = loc_S
                elif uij_hi < -loc_S:
                    uij_hi = -loc_S
                blo = acos_lo(uij_hi)
                beta_lo_mat[i][j] = blo
                beta_lo_mat[j][i] = blo

                cm_lo = ci_lo if ci_lo >= cj_lo else cj_lo
                csum = ci_lo + cj_lo
                ud = (loc_S * (si0 * si0 + sj0 * sj0 - csum * csum)) // (2 * si0 * sj0)
                if ud < -loc_S:
                    ud = -loc_S
                elif ud > loc_S:
                    ud = loc_S
                gd = acos_hi(ud) - blo
                if gd < 0:
                    gd = 0

                def build_segs(ng_val):
                    ks = [0]
                    for kg in range(1, ng_val + 1):
                        kv = (gd * kg) // ng_val
                        if kv > ks[-1]:
                            ks.append(kv)
                    segs = []
                    for k in range(len(ks)):
                        ga = ks[k]
                        gb = ks[k + 1] if k + 1 < len(ks) else P_hi_fp
                        if k == 0:
                            d_lo = cm_lo
                        else:
                            ang = blo + ga
                            if ang > pi_lo_fp:
                                ang = pi_lo_fp
                            d_lo = min_chord_dist_lo_fp(si0, si1, sj0, sj1, cos_ub_monotone(ang))
                            if d_lo < cm_lo:
                                d_lo = cm_lo
                        ih = 0 if d_lo >= csum else circle_inter_tilde_hi(ci_lo, cj_lo, d_lo)
                        segs.append((ga, gb, d_lo, ih))
                    return segs

                sf = build_segs(ngap_b3)
                sc = build_segs(1) if ngap_b3 > 1 else sf
                pair_segs_fine[i][j] = sf
                pair_segs_fine[j][i] = sf
                pair_segs_coarse[i][j] = sc
                pair_segs_coarse[j][i] = sc

        A_SKIP_THRESH = 8 * loc_S
        x_m3_fp = 0
        for i1 in range(n_b3):
            s1_0, s1_1, c1_lo, A1_lo, a1_lo, wt1, _, _ = s3_info[i1]
            for i3 in range(i1, n_b3):
                s3_0, s3_1, c3_lo, A3_lo, a3_lo, wt3, _, _ = s3_info[i3]
                mult13 = 6 if i1 == i3 else 12
                b13_lo = beta_lo_mat[i1][i3]
                cm13_lo = c1_lo if c1_lo >= c3_lo else c3_lo
                c13_sum = c1_lo + c3_lo
                wt13 = (wt1 * wt3 + loc_S - 1) // loc_S
                a13_sum = a1_lo + a3_lo
                A13_sum = A1_lo + A3_lo
                max13_A = A1_lo if A1_lo >= A3_lo else A3_lo
                ang13_cap = a13_sum if a13_sum >= b13_lo else b13_lo
                if ang13_cap > pi_lo_fp:
                    ang13_cap = pi_lo_fp
                d13_cap = min_chord_dist_lo_fp(s1_0, s1_1, s3_0, s3_1, cos_ub_monotone(ang13_cap))
                if d13_cap < cm13_lo:
                    d13_cap = cm13_lo
                i13_cap = 0 if d13_cap >= c13_sum else circle_inter_tilde_hi(c1_lo, c3_lo, d13_cap)
                for i2 in range(n_b3):
                    s2_0, s2_1, c2_lo, A2_lo, a2_lo, wt2, r2_half, A2_half = s3_info[i2]
                    b12_lo = beta_lo_mat[i1][i2]
                    b23_lo = beta_lo_mat[i2][i3]
                    gap_lo = b12_lo + b23_lo
                    if b13_lo > gap_lo:
                        gap_lo = b13_lo
                    gap_hi = P_hi_fp - a13_sum
                    if P_hi_fp - b13_lo < gap_hi:
                        gap_hi = P_hi_fp - b13_lo
                    if gap_hi <= gap_lo:
                        continue
                    L_hi = P_hi_fp - a13_sum - b12_lo - b23_lo
                    if L_hi <= 0:
                        continue

                    base_max_A = max13_A if max13_A >= A2_lo else A2_lo
                    if base_max_A >= A_SKIP_THRESH:
                        vol_full = (L_hi * L_hi * L_hi + 6 * loc_S2 - 1) // (6 * loc_S2)
                        f9_hi = f92_ub(base_max_A) - f92_lb(base_max_A + B0_hi)
                        if f9_hi > 0:
                            cell_acc = (vol_full * f9_hi + loc_S - 1) // loc_S
                            wt123 = (wt13 * wt2 + loc_S - 1) // loc_S
                            x_m3_fp += mult13 * ((wt123 * cell_acc + loc_S - 1) // loc_S)
                        continue

                    sum_A_lo = A13_sum + A2_lo
                    f9_sumA = f92_ub(sum_A_lo) - f92_lb(sum_A_lo + B0_hi)
                    if sum_A_lo < A_FAST_THRESH:
                        segs1 = pair_segs_fine[i1][i2]
                        segs2 = pair_segs_fine[i2][i3]
                    else:
                        segs1 = pair_segs_coarse[i1][i2]
                        segs2 = pair_segs_coarse[i2][i3]

                    c12_sum = c1_lo + c2_lo
                    c23_sum = c2_lo + c3_lo
                    cm12_lo = c1_lo if c1_lo >= c2_lo else c2_lo
                    cm23_lo = c2_lo if c2_lo >= c3_lo else c3_lo
                    cell_acc = 0
                    for g1_a, g1_b_raw, d12_raw, i12_raw in segs1:
                        if g1_a >= L_hi:
                            break
                        g1_b = g1_b_raw if g1_b_raw < L_hi else L_hi
                        A1_shr_raw = -1
                        r1_shr_raw = 0
                        for g2_a, g2_b_raw, d23_raw, i23_raw in segs2:
                            if g1_a + g2_a >= L_hi:
                                break
                            g2_b = g2_b_raw if g2_b_raw < L_hi else L_hi
                            vol_hi = tri_rect_vol_hi_fp(L_hi, g1_a, g1_b, g2_a, g2_b)
                            if vol_hi <= 0:
                                continue

                            # Exact S^1 wrap-around lower bounds on pairwise circular distances:
                            # On S^1 with 0 < a1 <= th1 < th2 < th3 <= 2*pi - a3,
                            #   2*pi - (th2 - th1) = th1 + (th3 - th2) + (2*pi - th3) >= a1 + a3 + b23 + g2_a,
                            #   2*pi - (th3 - th2) = th1 + (th2 - th1) + (2*pi - th3) >= a1 + a3 + b12 + g1_a.
                            # Note: b12_lo, b23_lo, b13_lo are circular-distance lower bounds
                            # (dist_S1(th_i, th_j) >= b_ij_lo from |z_i - z_j| >= max(c_i, c_j)).
                            wrap12 = a13_sum + b23_lo + g2_a
                            if b12_lo + g1_a <= wrap12 and b12_lo + g1_a <= pi_lo_fp:
                                d12 = d12_raw
                                i12 = i12_raw
                                use_raw12 = True
                            else:
                                ang12 = wrap12 if wrap12 < b12_lo + g1_a else (b12_lo + g1_a)
                                if ang12 < b12_lo:
                                    ang12 = b12_lo
                                if ang12 > pi_lo_fp:
                                    ang12 = pi_lo_fp
                                d12 = min_chord_dist_lo_fp(s1_0, s1_1, s2_0, s2_1, cos_ub_monotone(ang12))
                                if d12 < cm12_lo:
                                    d12 = cm12_lo
                                i12 = 0 if d12 >= c12_sum else circle_inter_tilde_hi(c1_lo, c2_lo, d12)
                                use_raw12 = False

                            wrap23 = a13_sum + b12_lo + g1_a
                            if b23_lo + g2_a <= wrap23 and b23_lo + g2_a <= pi_lo_fp:
                                d23 = d23_raw
                                i23 = i23_raw
                            else:
                                ang23 = wrap23 if wrap23 < b23_lo + g2_a else (b23_lo + g2_a)
                                if ang23 < b23_lo:
                                    ang23 = b23_lo
                                if ang23 > pi_lo_fp:
                                    ang23 = pi_lo_fp
                                d23 = min_chord_dist_lo_fp(s2_0, s2_1, s3_0, s3_1, cos_ub_monotone(ang23))
                                if d23 < cm23_lo:
                                    d23 = cm23_lo
                                i23 = 0 if d23 >= c23_sum else circle_inter_tilde_hi(c2_lo, c3_lo, d23)

                            ang13_a = b12_lo + b23_lo + g1_a + g2_a
                            if ang13_a >= a13_sum:
                                d13 = d13_cap
                                i13 = i13_cap
                            else:
                                ang13 = ang13_a if ang13_a >= b13_lo else b13_lo
                                if ang13 > pi_lo_fp:
                                    ang13 = pi_lo_fp
                                d13 = min_chord_dist_lo_fp(s1_0, s1_1, s3_0, s3_1, cos_ub_monotone(ang13))
                                if d13 < cm13_lo:
                                    d13 = cm13_lo
                                i13 = 0 if d13 >= c13_sum else circle_inter_tilde_hi(c1_lo, c3_lo, d13)

                            if i12 == 0 and i23 == 0 and i13 == 0:
                                f9_hi = f9_sumA
                            else:
                                V_ie = sum_A_lo - i12 - i23 - i13
                                V_lo = base_max_A if base_max_A >= V_ie else V_ie
                                if V_lo < sum_A_lo:
                                    if use_raw12:
                                        if A1_shr_raw < 0:
                                            r1_shr_raw = c1_lo if c1_lo <= d12 - r2_half else (d12 - r2_half)
                                            if r1_shr_raw < 0:
                                                r1_shr_raw = 0
                                            A1_shr_raw = A_tilde_lo(s1_0, r1_shr_raw)
                                        r1_shr = r1_shr_raw
                                        A1_shr = A1_shr_raw
                                    else:
                                        r1_shr = c1_lo if c1_lo <= d12 - r2_half else (d12 - r2_half)
                                        if r1_shr < 0:
                                            r1_shr = 0
                                        A1_shr = A_tilde_lo(s1_0, r1_shr)
                                    r3_shr = c3_lo
                                    if d23 - r2_half < r3_shr:
                                        r3_shr = d23 - r2_half
                                    if d13 - r1_shr < r3_shr:
                                        r3_shr = d13 - r1_shr
                                    V_disj = A1_shr + A2_half + (A_tilde_lo(s3_0, r3_shr) if r3_shr > 0 else 0)
                                    if V_disj > V_lo:
                                        V_lo = V_disj
                                f9_hi = f92_ub(V_lo) - f92_lb(V_lo + B0_hi)
                            if f9_hi > 0:
                                cell_acc += (vol_hi * f9_hi + loc_S - 1) // loc_S
                    if cell_acc > 0:
                        wt123 = (wt13 * wt2 + loc_S - 1) // loc_S
                        x_m3_fp += mult13 * ((wt123 * cell_acc + loc_S - 1) // loc_S)

        M3_hi_slice = coeff_m3 * Fraction(x_m3_fp, loc_S) * dx_slice_frac

        c2_opt, c3_opt, best_slice = select_optimal_bonf3_coeffs(
            K_hi, M2_lo_slice, M3_hi_slice, inject_bad_bonf3=(inject_error == "corrupt_bonf3_poly")
        )
        if c2_opt > Fraction(1, K_hi):
            bonf3_slices_upgraded += 1
        bonf3_slice_audit.append({
            "x0": str(x0_frac),
            "x1": str(x1_frac),
            "K_hi": K_hi,
            "c2": str(c2_opt),
            "c3": str(c3_opt),
            "M2_lo": fmt_frac(M2_lo_slice, 10),
            "M3_hi": fmt_frac_ceil(M3_hi_slice, 10),
            "gain_lo": fmt_frac(best_slice, 10),
        })
        I_bonf3_lo += best_slice
    t_bonf3 = time.monotonic_ns()

    # 7. Term 5 (NEW): 2D Pairwise-Disjoint Edmonds 3-Blossom T_SL3(V) with 3-zone graded t-grid!
    a_num, a_den = a_frac.numerator, a_frac.denominator
    b0_num, b0_den = b0_frac.numerator, b0_frac.denominator

    def eval_blossom_2d_rect(sa, sb, ns_z, ta, tb, nt_z):
        ds_z = (sb - sa) / Fraction(ns_z)
        dt_z = (tb - ta) / Fraction(nt_z)
        t1_hi_list = [frac_ceil_fp(ta + dt_z * Fraction(it + 1)) for it in range(nt_z)]
        acc = Fraction(0)
        cells = 0
        for isig in range(ns_z):
            s0_fr = sa + ds_z * Fraction(isig)
            s1_fr = s0_fr + ds_z
            s1_lo_fp = frac_floor_fp(s1_fr)
            s1_hi_fp = frac_ceil_fp(s1_fr)
            s_wt_fr = (s1_fr * s1_fr - s0_fr * s0_fr) / Fraction(2)
            inv_2s1_lo = loc_S2 // (2 * s1_hi_fp)
            ang_lo_fp = pi_lo_fp + 2 * asin_lb_half(inv_2s1_lo)
            row_sum = 0
            for t1_hi_fp in t1_hi_list:
                rx_hi, rz_hi = blossom_radii_hi_fp(a_num, a_den, b0_num, b0_den, s1_lo_fp, s1_hi_fp, t1_hi_fp)
                sum_sq_hi = (2 * rx_hi * rx_hi + rz_hi * rz_hi + loc_S - 1) // loc_S
                At_hi = sum_sq_hi - circle_inter_tilde_lo(rx_hi, rx_hi, loc_S) - circle_inter_tilde_lo(rx_hi, rz_hi, s1_hi_fp)
                check(At_hi >= loc_S, "Geometric invariant violated: A_2D_tilde_hi < 1")
                row_sum += f52_lb(At_hi - loc_S)
                cells += 1
            acc += (Fraction(3, 4) / pi_hi) * Fraction(ang_lo_fp, loc_S) * s_wt_fr * Fraction(row_sum, loc_S) * dt_z
        return acc, cells

    def eval_blossom_3d_rect(sa, sb, ns_z, ta, tb, nt_z, nth_z):
        ds_z = (sb - sa) / Fraction(ns_z)
        dt_z = (tb - ta) / Fraction(nt_z)
        t1_hi_list = [frac_ceil_fp(ta + dt_z * Fraction(it + 1)) for it in range(nt_z)]
        acc = Fraction(0)
        cells = 0
        for isig in range(ns_z):
            s0_fr = sa + ds_z * Fraction(isig)
            s1_fr = s0_fr + ds_z
            s0_lo_fp = frac_floor_fp(s0_fr)
            s1_lo_fp = frac_floor_fp(s1_fr)
            s1_hi_fp = frac_ceil_fp(s1_fr)
            # Midpoint set inclusion: for all s in [s0, s1], |s - sm| <= (s1_hi - s0_lo + 1)//2,
            # so B(z(sm, th1), rz_hi - half_ds) subset B(z(s, th1), rz_hi) with HALF the shrinkage!
            sm_fp = (s0_lo_fp + s1_hi_fp) // 2
            ds_shift_hi = (s1_hi_fp - s0_lo_fp + 1) // 2
            s_wt_fr = (s1_fr * s1_fr - s0_fr * s0_fr) / Fraction(2)

            inv_2s1_lo = loc_S2 // (2 * s1_hi_fp)
            th_start_hi = acos_hi(inv_2s1_lo)
            if th_start_hi >= pi_lo_fp:
                continue
            dth_lo = (pi_lo_fp - th_start_hi) // nth_z
            if dth_lo <= 0:
                continue

            th_pts = []
            for kt in range(nth_z):
                th1_k = th_start_hi + (kt + 1) * dth_lo
                clo, chi, slo, shi = cos_sin_exact_fp(th1_k)
                zxl = (sm_fp * clo) // loc_S
                zxh = (sm_fp * chi + loc_S - 1) // loc_S + 1
                zyl = (sm_fp * slo) // loc_S
                zyh = (sm_fp * shi + loc_S - 1) // loc_S + 1
                zxm = (zxl + zxh) // 2
                zym = (zyl + zyh) // 2
                eps_z = (zxh - zxl) + (zyh - zyl) + 4
                th_pts.append((zxm, zym, eps_z))

            row_sum = 0
            for t1_hi_fp in t1_hi_list:
                rx_hi, rz_hi = blossom_radii_hi_fp(a_num, a_den, b0_num, b0_den, s1_lo_fp, s1_hi_fp, t1_hi_fp)
                sum_sq_hi = (2 * rx_hi * rx_hi + rz_hi * rz_hi + loc_S - 1) // loc_S
                A2d_hi = sum_sq_hi - circle_inter_tilde_lo(rx_hi, rx_hi, loc_S) - circle_inter_tilde_lo(rx_hi, rz_hi, s1_hi_fp)
                check(A2d_hi >= loc_S, "Geometric invariant violated: A_2D_tilde_hi < 1 in hot 3D")
                for zxm, zym, eps_z in th_pts:
                    rz_in = rz_hi - ds_shift_hi - eps_z
                    ov_lo = strip_3disc_blossom_ov_lo(rx_hi, rz_in, zxm, zym, pi_hi_fp, 10) if rz_in > 0 else 0
                    A3d_hi = A2d_hi - ov_lo
                    check(A3d_hi >= loc_S, "Geometric invariant violated: A_3D_tilde_hi < 1")
                    row_sum += f52_lb(A3d_hi - loc_S)
                    cells += 1
            acc += (Fraction(3, 2) / pi_hi) * s_wt_fr * Fraction(dth_lo, loc_S) * Fraction(row_sum, loc_S) * dt_z
        return acc, cells

    # Multi-zone disjoint partition of (sigma, t) in [1, 11/2] x [0, 3]:
    #   Hot 3-disc blossom core: [1, 13/5] x [0, 11/10] (2 s-zones x 4 graded t-zones)
    #   2D envelope tail:        [1, 13/5] x [11/10, 3] U [13/5, 11/2] x [0, 3] (graded t-zones)
    hot_s_zones = [
        (Fraction(1), Fraction(3, 2), max(4, 26 * blossom_scale)),
        (Fraction(3, 2), Fraction(13, 5), max(4, 15 * blossom_scale)),
    ]
    hot_t_zones = [
        (Fraction(0), Fraction(1, 25), max(3, 10 * blossom_scale), max(4, 8 * blossom_scale)),
        (Fraction(1, 25), Fraction(4, 25), max(3, 12 * blossom_scale), max(4, 8 * blossom_scale)),
        (Fraction(4, 25), Fraction(1, 2), max(3, 10 * blossom_scale), max(4, 6 * blossom_scale)),
        (Fraction(1, 2), Fraction(11, 10), max(3, 5 * blossom_scale), max(3, 3 * blossom_scale)),
    ]

    C_blossom_hot_2d_lo = Fraction(0)
    C_blossom_hot_3d_lo = Fraction(0)
    blossom_3d_cells = 0
    for sa, sb, ns_z in hot_s_zones:
        for ta, tb, nt_z, nth_z in hot_t_zones:
            v2, _ = eval_blossom_2d_rect(sa, sb, ns_z, ta, tb, nt_z)
            v3, c3 = eval_blossom_3d_rect(sa, sb, ns_z, ta, tb, nt_z, nth_z)
            C_blossom_hot_2d_lo += v2
            C_blossom_hot_3d_lo += v3 if v3 >= v2 else v2
            blossom_3d_cells += c3

    tail_rects = [
        (Fraction(1), Fraction(13, 5), max(4, 22 * blossom_scale), Fraction(11, 10), Fraction(3, 1), max(4, 20 * blossom_scale)),
        (Fraction(13, 5), Fraction(11, 2), max(4, 22 * blossom_scale), Fraction(0), Fraction(3, 25), max(4, 14 * blossom_scale)),
        (Fraction(13, 5), Fraction(11, 2), max(4, 22 * blossom_scale), Fraction(3, 25), Fraction(3, 5), max(4, 14 * blossom_scale)),
        (Fraction(13, 5), Fraction(11, 2), max(4, 22 * blossom_scale), Fraction(3, 5), Fraction(3, 1), max(4, 16 * blossom_scale)),
    ]
    C_blossom_tail = Fraction(0)
    blossom_tail_cells = 0
    for sa, sb, ns_z, ta, tb, nt_z in tail_rects:
        vt, ct = eval_blossom_2d_rect(sa, sb, ns_z, ta, tb, nt_z)
        C_blossom_tail += vt
        blossom_tail_cells += ct

    C_blossom_2d_total = C_blossom_hot_2d_lo + C_blossom_tail
    C_blossom_lo = C_blossom_hot_3d_lo + C_blossom_tail
    t_blossom = time.monotonic_ns()

    # 8. Combine exact rational bounds: (1/2) * E[R] = 1/4 EXACTLY in R^2!
    half_ER = Fraction(1, 4)
    for acc_name, acc_val in (
        ("I_main_lo", I_main_lo),
        ("I_base_hi", I_base_hi),
        ("I_cut_lo", I_cut_lo),
        ("I_bonf2_only_lo", I_bonf2_only_lo),
        ("I_bonf3_lo", I_bonf3_lo),
        ("C_blossom_2d_total", C_blossom_2d_total),
        ("C_blossom_lo", C_blossom_lo),
    ):
        check(type(acc_val) is Fraction, f"Exact Fraction type guard violated for {acc_name}")

    C_base_lo = half_ER * (Fraction(1) + I_main_lo - I_base_hi)
    C_3disc_lo = half_ER * (Fraction(1) + I_main_lo - I_base_hi + I_cut_lo)
    C_bonf2_lo = half_ER * (Fraction(1) + I_main_lo - I_base_hi + I_cut_lo + I_bonf2_only_lo)
    C_vert_b3_lo = half_ER * (Fraction(1) + I_main_lo - I_base_hi + I_cut_lo + I_bonf3_lo)
    C_total_lo = C_vert_b3_lo + C_blossom_lo

    check(
        C_total_lo >= target_frac,
        f"Certification failed: certified lower bound < target "
        f"({fmt_frac(C_total_lo, 10)} < {fmt_frac(target_frac, 10)})",
    )

    c_total_exact_str = f"{C_total_lo.numerator}/{C_total_lo.denominator}"
    c_total_sha256 = hashlib.sha256(c_total_exact_str.encode("ascii")).hexdigest()
    elapsed = time.monotonic_ns() - t0
    return {
        "a": str(a_frac),
        "b0": str(b0_frac),
        "grid": {
            "n1_main": n1_main,
            "nx_base": nx_base,
            "ns_base_inner": ns_base_inner,
            "ns_base_outer": ns_base_outer,
            "nx_cut": nx_cut,
            "ns_cut": ns_cut,
            "nu_cut": nu_cut,
            "nx_b3_lo": nx_b3_lo,
            "nx_b3_hi": nx_b3_hi,
            "sub_m2": sub_m2,
            "ns_b2": ns_b2,
            "m_vcut": m_vcut,
            "ns_b3_inner": ns_b3_inner,
            "ns_b3_outer": ns_b3_outer,
            "ngap_b3": ngap_b3,
            "blossom_hot_3d_cells": blossom_3d_cells,
            "blossom_tail_2d_cells": blossom_tail_cells,
        },
        "constants": {
            "pi_lo": fmt_frac(pi_lo, 50),
            "pi_hi": fmt_frac_ceil(pi_hi, 50),
            "half_ER_exact": "1/4 = 0.25",
        },
        "components": {
            "I_main_lo": fmt_frac(I_main_lo, 12),
            "I_base_hi": fmt_frac_ceil(I_base_hi, 12),
            "I_cut_lo": fmt_frac(I_cut_lo, 12),
            "I_bonf2_only_lo": fmt_frac(I_bonf2_only_lo, 12),
            "I_bonf3_lo": fmt_frac(I_bonf3_lo, 12),
            "C_base_only_lo": fmt_frac(C_base_lo, 10),
            "C_cut_gain_lo": fmt_frac(half_ER * I_cut_lo, 10),
            "C_3disc_only_lo": fmt_frac(C_3disc_lo, 10),
            "C_bonf2_gain_lo": fmt_frac(half_ER * I_bonf2_only_lo, 10),
            "C_bonf2_total_lo": fmt_frac(C_bonf2_lo, 10),
            "C_bonf3_gain_lo": fmt_frac(half_ER * I_bonf3_lo, 10),
            "C_vert_total_lo": fmt_frac(C_vert_b3_lo, 10),
            "C_blossom_2d_lo": fmt_frac(C_blossom_2d_total, 10),
            "C_blossom_hybrid_lo": fmt_frac(C_blossom_lo, 10),
            "C_total_lo": fmt_frac(C_total_lo, 10),
            "C_total_lo_20d": fmt_frac(C_total_lo, 20),
            "C_total_lo_exact_num": str(C_total_lo.numerator),
            "C_total_lo_exact_den": str(C_total_lo.denominator),
            "C_total_lo_exact_num_digits": len(str(C_total_lo.numerator)),
            "C_total_lo_exact_den_digits": len(str(C_total_lo.denominator)),
            "C_total_lo_exact_sha256": c_total_sha256,
            "target": fmt_frac(target_frac, 10),
            "cut_boxes_positive": cut_boxes_positive,
            "bonf_K_range": bonf_K_range,
            "bonf3_slices_upgraded": bonf3_slices_upgraded,
        },
        "bonf3_slices": bonf3_slice_audit,
        "timings_ms": {
            "setup_ms": (t_setup - t0) // 10 ** 6,
            "main_ms": (t_main - t_setup) // 10 ** 6,
            "base_ms": (t_base - t_main) // 10 ** 6,
            "cut_ms": (t_cut - t_base) // 10 ** 6,
            "bonf3_ms": (t_bonf3 - t_cut) // 10 ** 6,
            "blossom_ms": (t_blossom - t_bonf3) // 10 ** 6,
            "total_ms": elapsed // 10 ** 6,
        },
        "certified": True,
        "_exact_C_total_lo": C_total_lo,
    }


def run_controls(prod_c_total_lo):
    """Run 2 positive baseline/guard controls + 15 label-matched, fault-isolated planted-error
    negative controls (ZERO assert statements; safe under python3 -B -O -I -S -W error).
    """
    positives = []
    negatives = []
    pi_lo, pi_hi = bracket_pi()
    pi_lo_fp = frac_floor_fp(pi_lo)
    pi_hi_fp = frac_ceil_fp(pi_hi)

    # Positive Control 1: Empty / disjoint geometry guards return exact 0
    check(slab_cut_tilde_lo(S // 2, 2 * S, -S, S // 2, pi_hi_fp) == 0, "PC1 slab disjoint failed")
    check(slab_cut_tilde_lo(S // 2, S, S // 2, 0, pi_hi_fp) == 0, "PC1 slab zero radius failed")
    check(strip_3disc_blossom_ov_lo(S, 0, -S, S, pi_hi_fp, 10) == 0, "PC1 strip zero radius failed")
    check(band_omega_area_lo(pi_lo_fp, pi_lo_fp, S // 4, S // 2, S // 4, pi_lo_fp) == 0, "PC1 band empty failed")
    check(band_omega_area_lo(S // 4, S // 2, S // 4, S // 2, pi_lo_fp, pi_lo_fp) == 0, "PC1 band pi beta failed")
    positives.append({
        "case": "empty_geometry_guards",
        "description": "Disjoint / zero-radius 2D slabs, strips, and pi-clamped band polygons return exact 0",
        "passed": True,
    })

    # Build immutable baseline tables once; certify() copies them on entry so no fault leaks across controls
    A_lo, A_hi, D_lo = build_asin_table()
    C_lo, C_hi = build_cos_table()
    F52_lo, F52_hi, M52_hi = build_halfpow_table(5, TAB52_STEP, TAB52_MAX_Y)
    F72_lo, F72_hi, M72_hi = build_halfpow_table(7, TAB72_STEP, TAB72_MAX_Y)
    F92_lo, F92_hi, M92_hi = build_halfpow_table(9, TAB92_STEP, TAB92_MAX_Y)
    shared_tables = (A_lo, A_hi, D_lo, C_lo, C_hi, F52_lo, F52_hi, M52_hi, F72_lo, F72_hi, M72_hi, F92_lo, F92_hi, M92_hi)

    coarse_kw = dict(
        n1_main=200,
        nx_base=24,
        ns_base_inner=16,
        ns_base_outer=6,
        nx_cut=6,
        ns_cut=6,
        nu_cut=4,
        nx_b3_lo=2,
        nx_b3_hi=4,
        sub_m2=1,
        ns_b2=6,
        m_vcut=4,
        ns_b3_inner=4,
        ns_b3_outer=2,
        ngap_b3=1,
        blossom_scale=0,
        target_frac=Fraction(26, 100),
        prebuilt_tables=shared_tables,
    )

    # Positive Control 2: Unmodified coarse grid passes cleanly against 0.2600 (proves NCs do not fail vacuously!)
    base_res = certify(**coarse_kw)
    check(base_res["certified"] is True, "PC2 unmodified coarse baseline failed")
    positives.append({
        "case": "coarse_baseline_pass",
        "description": "Unmodified coarse grid passes against target 0.2600 (non-vacuity baseline)",
        "passed": True,
        "coarse_C_total_lo": base_res["components"]["C_total_lo"],
    })

    # NC 1: Target rejection through certify() itself AND against the production certified bound!
    prod_target_hi = Fraction(2780, 10000)
    check(prod_c_total_lo < prod_target_hi, "Production C_total_lo unexpectedly exceeded 0.2780")
    rejected = False
    reason = ""
    try:
        certify(inject_error="raise_target", **coarse_kw)
    except ValueError as exc:
        rejected = True
        reason = str(exc)
    check(rejected and "certified lower bound < target" in reason, f"NC raise_target mismatch: {reason}")
    negatives.append({
        "case": "raise_target",
        "description": "certify() rejects target raised to 0.2780 (production bound also strictly < 0.2780)",
        "expected_match": "certified lower bound < target",
        "production_C_total_lo": fmt_frac(prod_c_total_lo, 10),
        "rejected": True,
        "error": reason,
    })

    # NCs 2-14: Fault-isolated, label-matched planted-error controls on the verified coarse baseline
    cases = [
        ("two_blossom_crossing", "Omitted 2-blossom crossing guard on 6-point dual-triple cloud", "Two-blossom crossing edge violated"),
        ("overlapping_blossom", "Overlapping 3-sets (0,1,2) and (1,2,3) violate disjointness", "Blossom disjointness violated"),
        ("bad_a", "Invalid parameter a = 1 outside (0, 1)", "a must lie strictly in (0, 1)"),
        ("bad_b0", "Invalid cap b0 = a outside (0, a)", "b0 must lie strictly in (0, a)"),
        ("neg_grid", "Negative grid size nx_base = -1 under -O", "grid too small"),
        ("flip_cut_sign", "Corrupted v_lo > B0_hi geometric invariant violation", "v_lo > B0_hi"),
        ("corrupt_f52_table", "Perturbed f52 lookup table entry F52_hi[10]", "f52 table hi invariant violated"),
        ("corrupt_f72_table", "Perturbed f72 lookup table entry F72_lo[10]", "f72 table lo invariant violated"),
        ("corrupt_f92_table", "Perturbed f92 lookup table entry F92_hi[10]", "f92 table hi invariant violated"),
        ("corrupt_asin_table", "Perturbed arcsin lookup table endpoint v=1/2", "Arcsin table invariant violated at endpoint"),
        ("corrupt_cos_table", "Order-preserving value shift (-50 on both C_lo[64], C_hi[64])", "Cos node value check failed"),
        ("corrupt_packing_cap", "Forced packing cap K_hi = 1 below deterministic bound", "Packing cap invariant violated"),
        ("corrupt_bonf3_poly", "Zeroed c3 with c2 > 1/K violating degree-3 Bonferroni polynomial", "Bonf3 polynomial invariant violated"),
    ]
    for key, desc, expected in cases:
        rejected = False
        reason = ""
        try:
            certify(inject_error=key, **coarse_kw)
        except ValueError as exc:
            rejected = True
            reason = str(exc)
        if not rejected:
            raise RuntimeError(f"NEGATIVE CONTROL FAILED TO REJECT: {key}")
        if expected not in reason:
            raise RuntimeError(f"NEGATIVE CONTROL {key} REJECTED FOR WRONG REASON: expected {expected!r}, got {reason!r}")
        negatives.append({
            "case": key,
            "description": desc,
            "expected_match": expected,
            "rejected": True,
            "error": reason,
        })

    # NC 15: Domain guard negative control on cos_sin_exact_fp for ceil(pi*S) > floor(pi*S)
    rejected = False
    reason = ""
    try:
        cos_sin_exact_fp(PI_FLOOR_EXACT_FP + 1)
    except ValueError as exc:
        rejected = True
        reason = str(exc)
    check(rejected and "angle out of range" in reason, f"NC cos_sin_domain mismatch: {reason}")
    negatives.append({
        "case": "cos_sin_exact_gt_pi",
        "description": "cos_sin_exact_fp rejects ceil(pi*S) > floor(pi*S) where sin < 0",
        "expected_match": "angle out of range",
        "rejected": True,
        "error": reason,
    })

    return positives, negatives


def main():
    out = certify()
    prod_c_total_lo = out.pop("_exact_C_total_lo")
    pos, neg = run_controls(prod_c_total_lo)

    script_path = os.path.abspath(__file__)
    with open(script_path, "rb") as f:
        script_sha256 = hashlib.sha256(f.read()).hexdigest()

    certificate = {
        "problem": "C_113a",
        "title": "Planar random Euclidean minimum matching constant (Capped Eriksson + 3-Disc + Finite-Support 3rd-Order Bonferroni + 2D Edmonds 3-Blossom v2)",
        "prior_records": {
            "live_main_headline": "0.27357*",
            "live_main_ref": "[Eri2026-MM]",
            "live_main_exact_rational": "68848456021124329303/251658240000000000000",
            "live_main_continuum_limit": "0.27381",
            "v1_zero_float_record": "0.2745041131",
            "v1_continuum_limit": "0.2748355",
            "optimizationproblems_head": "493c2489c7ae6dd56f355bd0479dca263d648c72",
        },
        "verifier_sha256": script_sha256,
        "result": out,
        "positive_controls": pos,
        "negative_controls": neg,
    }

    witness_path = os.path.join(os.path.dirname(script_path), "witness_113a_blossom.json")
    with open(witness_path, "w", encoding="ascii") as f:
        json.dump(certificate, f, indent=2, sort_keys=True)
        f.write("\n")

    n_neg_rej = sum(1 for r in neg if r["rejected"])
    n_pos_ok = sum(1 for r in pos if r["passed"])
    print("CERTIFIED C_113a LOWER BOUND (ZERO-FLOAT EDMONDS 3-BLOSSOM + 3RD-ORDER BONFERRONI V2)")
    print(f"  a = {out['a']}, b0 = {out['b0']}")
    print(f"  pi bracket:      [{out['constants']['pi_lo']}, {out['constants']['pi_hi']}]")
    print(f"  (1/2)*E[R]     = {out['constants']['half_ER_exact']}")
    print(f"  I_main_lo      = {out['components']['I_main_lo']}")
    print(f"  I_base_hi      = {out['components']['I_base_hi']}")
    print(f"  I_cut_lo       = {out['components']['I_cut_lo']} (pos boxes: {out['components']['cut_boxes_positive']})")
    print(f"  I_bonf2_only   = {out['components']['I_bonf2_only_lo']}")
    print(f"  I_bonf3_lo     = {out['components']['I_bonf3_lo']} (K in {out['components']['bonf_K_range']}, upgraded slices: {out['components']['bonf3_slices_upgraded']})")
    print(f"  Base-only     >= {out['components']['C_base_only_lo']}")
    print(f"  + 3-disc cut  >= +{out['components']['C_cut_gain_lo']}  (3-disc total >= {out['components']['C_3disc_only_lo']})")
    print(f"  + 2nd Bonf    >= +{out['components']['C_bonf2_gain_lo']}  (with 2nd Bonf >= {out['components']['C_bonf2_total_lo']})")
    print(f"  + 3rd Bonf    >= +{out['components']['C_bonf3_gain_lo']}  (vertex total >= {out['components']['C_vert_total_lo']})")
    print(f"  + 2D SL3 Blos >= +{out['components']['C_blossom_hybrid_lo']}  (2D env: +{out['components']['C_blossom_2d_lo']})")
    print(f"  TOTAL LB      >= {out['components']['C_total_lo']}  (target {out['components']['target']}: PASS)")
    print(f"  Timings (ms)   = {out['timings_ms']}")
    print(f"  Pos controls   = {n_pos_ok}/{len(pos)} PASSED")
    print(f"  Neg controls   = {n_neg_rej}/{len(neg)} LABEL-MATCHED REJECTED")
    print(f"  Verifier SHA256= {script_sha256}")
    print(f"  Witness        = {witness_path}")


if __name__ == "__main__":
    main()
