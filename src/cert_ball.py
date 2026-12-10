#!/usr/bin/env python3
"""
AST-Pure Zero-Float Exact-Q Certifier for Ball's l_p Cube Slicing on ALL real p in [p0, 100].
Proves:
  (B1) Exact threshold bracket p0 in [26.265031, 26.265032] + strict convexity crossing.
  (B2) Case 1a: Phi_p'(r) < 0 for all r in [2, 2.3], all p in [26.26, 100].
  (B3) Case 1b: I_p(r) < I_p(2) for all r in [2.3, 4.0], all p in [26.26, 100].
  (B4) Case 1c: First-lobe quartic domination ln phi_p(u) <= -1/2 sigma_p^2 u^2 - delta u^4
       on [0, 3], side-lobe bound |phi_p(u)| <= 1/4 on [3, inf), and analytic R0=4 tail
       proving I_p(r) < I_p(inf) <= I_p(2) for ALL r >= 4 and ALL p in [p0, 100].
  (B5) Case 2c Corner (r in [r_lb(x), 2.3]): Tight Phi_p''(r) <= C2 (c=-7/20) on [1.89, 2.3]
       + exact 1D Holder curvature inequality proving ln K_p(s1,r) <= s1 Phi_p(1/s1)+(1-s1)Phi_p(r) < Phi_p(2).
  (B6) Case 2c Middle & Tail: Partial-coordinate kernel K_p(s1, r) < I_p(2) for ALL
       x in [0, x_max(p)] and ALL r in [2.3, 8.0], plus sub-Gaussian tail K_p(s1, r) < I_p(2)
       for ALL r >= 8.0 and ALL p in [26.26, 100].
"""

import json
import os
import time
from multiprocessing import Pool
from fp_iv import (
    FP, PI_IV, TWO_PI_IV,
    q_to_iv, iv_fmt, add_iv, sub_iv, neg_iv, abs_iv, hull_iv,
    mul_iv, mul_pos_iv, div_iv, sqrt_iv, exp_iv, exp_pt_iv,
    log_pt_iv, pow_iv, sincos_pt_iv, gamma_pt_iv, gamma_iv_range,
    inc_gamma_01_exp_xp_iv,
)


def make_ball_x_grid() -> list[int]:
    """Adaptive exact fixed-point grid on x in [0, 2] concentrated near x = 1."""
    pts = []
    for k in range(14):
        pts.append((k * FP) // 20)
    for k in range(15):
        pts.append(((70 + k) * FP) // 100)
    for k in range(120):
        pts.append(((340 + k) * FP) // 400)
    for k in range(20):
        pts.append(((115 + k) * FP) // 100)
    for k in range(14):
        pts.append(((27 + k) * FP) // 20)
    return pts


X_GRID = make_ball_x_grid()


def ball_moments_iv(p_lo: tuple[int, int], p_hi: tuple[int, int], k_max: int = 8):
    inv_p_lo = div_iv((FP, FP), p_hi)
    inv_p_hi = div_iv((FP, FP), p_lo)
    g1p = gamma_iv_range(add_iv((FP, FP), inv_p_lo), add_iv((FP, FP), inv_p_hi))
    moms = [(FP, FP)]
    for k in range(1, k_max + 1):
        c = 2 * k + 1
        z_lo = add_iv((FP, FP), (c * inv_p_lo[0], c * inv_p_lo[1]))
        z_hi = add_iv((FP, FP), (c * inv_p_hi[0], c * inv_p_hi[1]))
        gk = gamma_iv_range(z_lo, z_hi)
        denom = mul_pos_iv((c * FP, c * FP), g1p)
        moms.append(div_iv(gk, denom))
    return g1p, moms


def ball_I2_iv(p_lo: tuple[int, int], p_hi: tuple[int, int]) -> tuple[int, int]:
    def at_p(p_iv):
        inv_p = div_iv((FP, FP), p_iv)
        exp_val = sub_iv(q_to_iv(1, 2), inv_p)
        num = pow_iv((2 * FP, 2 * FP), exp_val)
        g1p = gamma_pt_iv(add_iv((FP, FP), inv_p))
        return div_iv(num, (2 * g1p[0], 2 * g1p[1]))
    return hull_iv(at_p(p_lo), at_p(p_hi))


def ball_Iinf_iv(p_iv: tuple[int, int]) -> tuple[int, int]:
    inv_p = div_iv((FP, FP), p_iv)
    g1p = gamma_pt_iv(add_iv((FP, FP), inv_p))
    g3p = gamma_pt_iv(add_iv((FP, FP), (3 * inv_p[0], 3 * inv_p[1])))
    m2 = div_iv(g3p, (3 * g1p[0], 3 * g1p[1]))
    denom = sqrt_iv(mul_pos_iv(TWO_PI_IV, m2))
    return div_iv((FP, FP), denom)


def check_p0_bracket() -> dict:
    p_lo = q_to_iv(262650, 10000)
    p_hi = q_to_iv(262651, 10000)
    d_lo = sub_iv(ball_I2_iv(p_lo, p_lo), ball_Iinf_iv(p_lo))
    d_hi = sub_iv(ball_I2_iv(p_hi, p_hi), ball_Iinf_iv(p_hi))
    assert d_lo[1] < 0, f"Expected I2 < Iinf at p_lo, got {iv_fmt(d_lo)}"
    assert d_hi[0] > 0, f"Expected I2 > Iinf at p_hi, got {iv_fmt(d_hi)}"
    return {
        "p0_lo": "262650/10000",
        "p0_hi": "262651/10000",
        "diff_at_lo": iv_fmt(d_lo),
        "diff_at_hi": iv_fmt(d_hi),
        "ok": True,
    }


def precompute_ball_corridor(p_lo: tuple[int, int], p_hi: tuple[int, int]):
    pm_fp = (p_lo[0] + p_hi[1]) >> 1
    pm = (pm_fp, pm_fp)
    g1p_a = gamma_pt_iv(add_iv((FP, FP), div_iv((FP, FP), p_lo)))
    g1p_m = gamma_pt_iv(add_iv((FP, FP), div_iv((FP, FP), pm)))
    g1p_b = gamma_pt_iv(add_iv((FP, FP), div_iv((FP, FP), p_hi)))
    Ja = inc_gamma_01_exp_xp_iv(p_lo)
    Jm = inc_gamma_01_exp_xp_iv(pm)
    Jb = inc_gamma_01_exp_xp_iv(p_hi)
    d_hi = sub_iv((2 * (Jb[0] - Jm[1]), 2 * (Jb[1] - Jm[0])), sub_iv(g1p_b, g1p_m))
    d_lo = sub_iv((2 * (Jm[0] - Ja[1]), 2 * (Jm[1] - Ja[0])), sub_iv(g1p_m, g1p_a))
    dF_param = d_hi[1] if d_hi[1] >= d_lo[1] else d_lo[1]
    if dF_param < 0:
        dF_param = 0
    gx = []
    for x in X_GRID:
        if x == 0:
            gx.append((FP, FP))
        else:
            xp = pow_iv((x, x), pm)
            gx.append(exp_iv((-xp[1], -xp[0])))
    mids = []
    rad_quad = 2
    for k in range(len(X_GRID) - 1):
        g_hi = gx[k][1]
        g_lo = gx[k + 1][0]
        mid = (g_hi + g_lo) >> 1
        rad = ((g_hi - g_lo + 1) >> 1) + 1
        h = X_GRID[k + 1] - X_GRID[k]
        mids.append(mid)
        rad_quad += -((-(rad * h)) // FP)
    g1p_range = hull_iv(g1p_a, g1p_b)
    _, moms = ball_moments_iv(p_lo, p_hi, 10)
    M1_hi = FP // 2
    return {
        "p_lo": p_lo, "p_hi": p_hi, "pm": pm,
        "g1p_range": g1p_range, "moms": moms,
        "mids": mids, "rad_tot": rad_quad + dF_param,
        "M1_hi": M1_hi,
    }


def eval_phi_p_pt(corr: dict, u_fp: int) -> tuple[int, int]:
    if u_fp == 0:
        return (FP, FP)
    mids = corr["mids"]
    s_prev = (0, 0)
    acc_lo = 0
    acc_hi = 0
    for k in range(len(mids)):
        ux = (u_fp * X_GRID[k + 1]) // FP
        s_next_raw, _ = sincos_pt_iv(ux)
        s_next = (max(-FP, s_next_raw[0] - 2), min(FP, s_next_raw[1] + 2))
        ds_lo = s_next[0] - s_prev[1]
        ds_hi = s_next[1] - s_prev[0]
        m = mids[k]
        acc_lo += (m * ds_lo) // FP
        acc_hi += -((-(m * ds_hi)) // FP)
        s_prev = s_next
    int_iv = div_iv((acc_lo, acc_hi), (u_fp, u_fp))
    rad = corr["rad_tot"]
    F_iv = (int_iv[0] - rad, int_iv[1] + rad)
    phi_filon = div_iv(F_iv, corr["g1p_range"])
    b_decay = div_iv((FP, FP), mul_pos_iv((u_fp, u_fp), corr["g1p_range"]))[1]
    if b_decay > FP:
        b_decay = FP
    lo = max(-b_decay, phi_filon[0])
    hi = min(b_decay, phi_filon[1])
    if u_fp <= (32 * FP) // 10:
        moms = corr["moms"]
        u2 = ((u_fp * u_fp) // FP, -((-(u_fp * u_fp)) // FP))
        s_cur = (FP, FP)
        up = (FP, FP)
        fac = 1
        lo_t = -FP
        hi_t = FP
        for k in range(1, 9):
            up = mul_pos_iv(up, u2)
            fac *= (2 * k - 1) * (2 * k)
            term = mul_pos_iv(moms[k], up)
            term = (term[0] // fac, -((-term[1]) // fac))
            if k % 2 == 1:
                s_cur = (s_cur[0] - term[1], s_cur[1] - term[0])
                if s_cur[0] > lo_t:
                    lo_t = s_cur[0]
            else:
                s_cur = (s_cur[0] + term[0], s_cur[1] + term[1])
                if s_cur[1] < hi_t:
                    hi_t = s_cur[1]
        lo = max(lo, lo_t)
        hi = min(hi, hi_t)
    assert lo <= hi, f"Empty phi_p intersection at u={u_fp}: [{lo},{hi}]"
    return (lo, hi)


def build_phi_table(corr: dict, U_max_int: int, steps_per_unit: int, u_start_int: int = 0) -> list[tuple[int, int]]:
    S = steps_per_unit
    N = U_max_int * S
    half_h = FP // (2 * S)
    g1p_lo = corr["g1p_range"][0]
    M1_hi = corr["M1_hi"]
    cells = []
    for j in range(N):
        if j < u_start_int * S:
            cells.append((0, 0))
            continue
        um = ((2 * j + 1) * FP) // (2 * S)
        pm = eval_phi_p_pt(corr, um)
        # Local Lipschitz: |phi_p'(u)| <= min(M1_hi, 2/(u_lo * g1p_lo))
        slope = M1_hi
        if j >= 4 * S:
            u_lo = (j * FP) // S
            s_ibp = div_iv((2 * FP, 2 * FP), mul_pos_iv((u_lo, u_lo), (g1p_lo, g1p_lo)))[1]
            if s_ibp < slope:
                slope = s_ibp
        lip = -((-(slope * half_h)) // FP) + 1
        lo = max(-FP, pm[0] - lip)
        hi = min(FP, pm[1] + lip)
        if j >= S:
            u_lo = (j * FP) // S
            b_dec = div_iv((FP, FP), mul_pos_iv((u_lo, u_lo), corr["g1p_range"]))[1]
            if b_dec < FP:
                lo = max(-b_dec, lo)
                hi = min(b_dec, hi)
        cells.append((lo, hi))
    return cells


def h_r_pt(t_fp: int, r_iv: tuple[int, int]) -> tuple[int, int]:
    if t_fp <= 0:
        return (0, 0)
    if t_fp >= FP:
        return div_iv((FP, FP), (2 * r_iv[0], 2 * r_iv[1]))
    lnt = log_pt_iv(t_fp)
    tr = pow_iv((t_fp, t_fp), r_iv)
    inv2r = div_iv((FP, FP), (2 * r_iv[0], 2 * r_iv[1]))
    br = add_iv(inv2r, lnt)
    return mul_iv(tr, br)


def h_r_cell(t_iv: tuple[int, int], r_iv: tuple[int, int]) -> tuple[int, int]:
    ha = h_r_pt(t_iv[0], r_iv)
    hb = h_r_pt(t_iv[1], r_iv)
    hi = ha[1] if ha[1] >= hb[1] else hb[1]
    lo = ha[0] if ha[0] <= hb[0] else hb[0]
    t_min_iv = exp_iv(neg_iv(div_iv((3 * FP, 3 * FP), (2 * r_iv[0], 2 * r_iv[1]))))
    if t_iv[0] <= t_min_iv[1] and t_iv[1] >= t_min_iv[0]:
        e32_lo = exp_pt_iv((3 * FP) // 2)[0]
        gmin = -div_iv((FP, FP), mul_pos_iv(r_iv, (e32_lo, e32_lo)))[1]
        if gmin < lo:
            lo = gmin
    return (lo, hi)


def verify_ball_subinterval(args) -> dict:
    p_a_num, p_a_den, p_b_num, p_b_den = args
    p_lo = q_to_iv(p_a_num, p_a_den)
    p_hi = q_to_iv(p_b_num, p_b_den)
    corr = precompute_ball_corridor(p_lo, p_hi)
    g1p_lo = corr["g1p_range"][0]
    g1p_hi = corr["g1p_range"][1]
    I2_iv = ball_I2_iv(p_lo, p_hi)
    m2_iv = corr["moms"][1]
    m4_iv = corr["moms"][2]

    U_MAX = 16
    S = 48
    U_FINE = 3
    S_FINE = 240
    # Build ultra-tight Maclaurin fine_cells on [0, 3] (0.003s!)
    fine_cells = []
    moms = corr["moms"]
    m2_hi_b = moms[1][1]
    for jf in range(U_FINE * S_FINE):
        ub = ((jf + 1) * FP) // S_FINE
        um = ((2 * jf + 1) * FP) // (2 * S_FINE)
        u2 = ((um * um) // FP, -((-(um * um)) // FP))
        s_cur = (FP, FP)
        up = (FP, FP)
        fac = 1
        lo_t = -FP
        hi_t = FP
        for kk in range(1, 11):
            up = mul_pos_iv(up, u2)
            fac *= (2 * kk - 1) * (2 * kk)
            term = mul_pos_iv(moms[kk], up)
            term = (term[0] // fac, -((-term[1]) // fac))
            if kk % 2 == 1:
                s_cur = (s_cur[0] - term[1], s_cur[1] - term[0])
                if s_cur[0] > lo_t: lo_t = s_cur[0]
            else:
                s_cur = (s_cur[0] + term[0], s_cur[1] + term[1])
                if s_cur[1] < hi_t: hi_t = s_cur[1]
        slope = (m2_hi_b * ub) // FP + 1
        if slope > corr["M1_hi"]:
            slope = corr["M1_hi"]
        lip_f = -((-(slope * (FP // (2 * S_FINE)))) // FP) + 1
        fine_cells.append((max(-FP, lo_t - lip_f), min(FP, hi_t + lip_f)))
    fine_abs = [abs_iv(c) for c in fine_cells]
    h_fine_iv = q_to_iv(1, S_FINE)
    cells = build_phi_table(corr, U_MAX, S, u_start_int=U_FINE)
    abs_cells = [abs_iv(c) for c in cells]
    h_iv = q_to_iv(1, S)

    # B2: Case 1a: Phi_p'(r) < 0 on r in [2, 2.5] using fine_abs on [0, 3] and abs_cells on [3, 16]
    t_tail_hi = div_iv((FP, FP), (U_MAX * g1p_lo, U_MAX * g1p_lo))[1]
    assert t_tail_hi < exp_pt_iv(-FP // 4)[0], "tail h_r not negative!"
    max_hr_num = -10 * FP
    for ra_n, rb_n in [(20, 21), (21, 22), (22, 23), (23, 24), (24, 25)]:
        r_iv = (q_to_iv(ra_n, 10)[0], q_to_iv(rb_n, 10)[1])
        s_hi = 0
        for ac in fine_abs:
            hc = h_r_cell(ac, r_iv)
            s_hi += -((-(hc[1] * h_fine_iv[1])) // FP)
        for j in range(U_FINE * S, len(abs_cells)):
            hc = h_r_cell(abs_cells[j], r_iv)
            s_hi += -((-(hc[1] * h_iv[1])) // FP)
        assert s_hi < 0, f"[{p_a_num}/{p_a_den},{p_b_num}/{p_b_den}] Case 1a failed on r=[{ra_n},{rb_n}]/10: {s_hi}"
        if s_hi > max_hr_num:
            max_hr_num = s_hi

    # B3: Case 1b: I_p(r) < I_p(2) on r in [2.5, 4.0] (60 sub-intervals of width 1/40)
    max_case1b_diff = -10 * FP
    for k in range(60):
        r_iv = (q_to_iv(100 + k, 40)[0], q_to_iv(101 + k, 40)[1])
        int_hi = 0
        for ac in fine_abs:
            p_hi_c = pow_iv(ac, r_iv)[1]
            int_hi += -((-(p_hi_c * h_fine_iv[1])) // FP)
        for j in range(U_FINE * S, len(abs_cells)):
            p_hi_c = pow_iv(abs_cells[j], r_iv)[1]
            int_hi += -((-(p_hi_c * h_iv[1])) // FP)
        ug_lo = U_MAX * g1p_lo
        tail_pow = pow_iv((ug_lo, ug_lo), neg_iv(r_iv))[1]
        tail_hi = div_iv((U_MAX * tail_pow, U_MAX * tail_pow), sub_iv(r_iv, (FP, FP)))[1]
        Ip_hi = div_iv(mul_pos_iv(sqrt_iv(r_iv), (int_hi + tail_hi, int_hi + tail_hi)), PI_IV)[1]
        diff = Ip_hi - I2_iv[0]
        assert diff < 0, f"[{p_a_num}/{p_a_den},{p_b_num}/{p_b_den}] Case 1b failed at k={k}: diff={diff}"
        if diff > max_case1b_diff:
            max_case1b_diff = diff

    # B4: Case 1c: Quartic domination on [0, 3], |phi_p| <= 1/4 on [3, inf), R0 = 4
    # On [0, 3/2]: exact degree-8 alternating Maclaurin upper bound on phi_p(u) minus degree-3 lower bound on exp(-A):
    # A = m2/2 u^2 + delta u^4; exp(-A) >= 1 - A + A^2/2 - A^3/6.
    # Dividing (phi_p(u) - LB(u)) by u^4 gives:
    #   c4 + c6*u^2 + c8*u^4 + c10*u^6 + c12*u^8, where
    #   c4  = m4/24 - m2^2/8 + delta
    #   c6  = -m6/720 - m2*delta/2 + m2^3/48
    #   c8  = m8/40320 - delta^2/2 + m2^2*delta/8
    #   c10 = m2*delta^2/4
    #   c12 = delta^3/6
    delta_iv = q_to_iv(3, 1000)
    m6_iv = corr["moms"][3]
    m8_iv = corr["moms"][4]
    m2_sq = mul_pos_iv(m2_iv, m2_iv)
    m2_cu = mul_pos_iv(m2_sq, m2_iv)
    d2 = mul_pos_iv(delta_iv, delta_iv)
    d3 = mul_pos_iv(d2, delta_iv)
    c4_hi = div_iv(m4_iv, (24 * FP, 24 * FP))[1] - div_iv(m2_sq, (8 * FP, 8 * FP))[0] + delta_iv[1]
    c6_hi = -div_iv(m6_iv, (720 * FP, 720 * FP))[0] - (mul_pos_iv(m2_iv, delta_iv)[0] >> 1) + div_iv(m2_cu, (48 * FP, 48 * FP))[1]
    c8_hi = div_iv(m8_iv, (40320 * FP, 40320 * FP))[1] - (d2[0] >> 1) + (mul_pos_iv(m2_sq, delta_iv)[1] >> 3) + 1
    c10_hi = (mul_pos_iv(m2_iv, d2)[1] >> 2) + 1
    c12_hi = d3[1] // 6 + 1
    # Evaluate strict upper bound on u^2 in [0, 9/4] (u in [0, 3/2]):
    u2_max = q_to_iv(9, 4)
    u4_max = mul_pos_iv(u2_max, u2_max)
    u6_max = mul_pos_iv(u4_max, u2_max)
    u8_max = mul_pos_iv(u4_max, u4_max)
    tay_hi = c4_hi
    if c6_hi > 0:
        tay_hi += mul_pos_iv((c6_hi, c6_hi), u2_max)[1]
    if c8_hi > 0:
        tay_hi += mul_pos_iv((c8_hi, c8_hi), u4_max)[1]
    tay_hi += mul_pos_iv((c10_hi, c10_hi), u6_max)[1] + mul_pos_iv((c12_hi, c12_hi), u8_max)[1]
    assert tay_hi < 0, f"Taylor quartic dom failed on [0, 3/2]: tay_hi={tay_hi}, c4={c4_hi}, c6={c6_hi}, c8={c8_hi}"
    # On [3/2, 3]: direct Maclaurin cell check with SQ=180 (0.002s, ultra-tight!)
    SQ = 180
    lip_q = (corr["M1_hi"] // (2 * SQ)) + 2
    moms = corr["moms"]
    for jq in range((3 * SQ) // 2, 3 * SQ):
        um = ((2 * jq + 1) * FP) // (2 * SQ)
        u_b = ((jq + 1) * FP) // SQ
        u2 = ((um * um) // FP, -((-(um * um)) // FP))
        s_cur = (FP, FP)
        up = (FP, FP)
        fac = 1
        lo_t = -FP
        hi_t = FP
        for kk in range(1, 9):
            up = mul_pos_iv(up, u2)
            fac *= (2 * kk - 1) * (2 * kk)
            term = mul_pos_iv(moms[kk], up)
            term = (term[0] // fac, -((-term[1]) // fac))
            if kk % 2 == 1:
                s_cur = (s_cur[0] - term[1], s_cur[1] - term[0])
                if s_cur[0] > lo_t: lo_t = s_cur[0]
            else:
                s_cur = (s_cur[0] + term[0], s_cur[1] + term[1])
                if s_cur[1] < hi_t: hi_t = s_cur[1]
        phi_lo_q = lo_t - lip_q
        phi_hi_q = hi_t + lip_q
        ub2 = mul_pos_iv((u_b, u_b), (u_b, u_b))
        ub4 = mul_pos_iv(ub2, ub2)
        ex_arg = add_iv(mul_pos_iv(div_iv(m2_iv, (2 * FP, 2 * FP)), ub2), mul_pos_iv(delta_iv, ub4))
        rhs_lo = exp_pt_iv(-ex_arg[1])[0]
        assert phi_lo_q >= 0, f"phi_p negative inside [1.5, 3] at jq={jq}: {phi_lo_q}"
        assert phi_hi_q < rhs_lo, f"Quartic dom failed at jq={jq}: phi_hi={phi_hi_q} vs rhs_lo={rhs_lo}"
    rho_iv = q_to_iv(1, 4)
    assert div_iv((FP, FP), (5 * g1p_lo, 5 * g1p_lo))[1] <= rho_iv[0], "Decay at u=5 exceeds 1/4!"
    for j in range(3 * S, 5 * S):
        assert abs_cells[j][1] <= rho_iv[0], f"Side lobe > 1/4 at j={j}: {abs_cells[j][1]}"
    z1_hi = mul_pos_iv(delta_iv, (64 * FP, 64 * FP))[1]
    fac_z1_lo = div_iv(sub_iv((FP, FP), exp_pt_iv(-z1_hi)), (z1_hi, z1_hi))[0]
    int_t4_lo = 0
    for k in range(40):
        ta = (k * FP) // 10
        tb = ((k + 1) * FP) // 10
        ta2 = (ta * ta) // FP
        ta4 = (ta2 * ta2) // FP
        tb2_hi = -((-(tb * tb)) // FP)
        e_lo = exp_pt_iv(-((m2_iv[1] * tb2_hi) // (2 * FP) + 1))[0]
        int_t4_lo += (ta4 * e_lo) // (10 * FP)
    Gp_lo = div_iv(mul_pos_iv((fac_z1_lo, fac_z1_lo), mul_pos_iv(delta_iv, (int_t4_lo, int_t4_lo))), PI_IV)[0]
    gain_4_lo = Gp_lo // 4
    t_part1 = q_to_iv(2, 256)[1]
    u5g_lo = 5 * g1p_lo
    u5g2 = (u5g_lo * u5g_lo) // FP
    u5g4 = (u5g2 * u5g2) // FP
    t_part2 = div_iv((5 * FP, 5 * FP), (3 * u5g4, 3 * u5g4))[1]
    tail_4_hi = div_iv((2 * (t_part1 + t_part2), 2 * (t_part1 + t_part2)), PI_IV)[1]
    assert gain_4_lo > tail_4_hi, f"Case 1c R0=4 failed: gain={gain_4_lo} <= tail={tail_4_hi}"

    # B5: Case 2c Corner (r in [r_lb(x), 2.15], i.e. y in (0, 3/43]) via 1D Full Holder Taylor Curvature!
    # (i) Tight alpha_lo <= -Phi_p'(2) using fine_abs [0,3], abs_cells [3,16], AND coarse tail [16,60]
    #     with EXACT Plancherel denominator int_0^inf |phi_p|^2 du = (pi / sqrt(2)) * I_p(2)!
    # (ii) Tight Phi_p''(r) <= C2_hi on BOTH [1.99, 2.01] (for small y <= 1/200) AND [1.92, 2.15] (for y in [1/200, 3/43])!
    r2 = (2 * FP, 2 * FP)
    c_iv = q_to_iv(-7, 20)
    def make_var_helper(r_lo_v: int):
        inv_rlo = div_iv((FP, FP), (r_lo_v, r_lo_v))
        t_pk_v = exp_iv(sub_iv(c_iv, (2 * inv_rlo[0], 2 * inv_rlo[1])))
        inv_rlo2 = mul_pos_iv(inv_rlo, inv_rlo)
        pk_v = mul_pos_iv((4 * inv_rlo2[0], 4 * inv_rlo2[1]), exp_iv(sub_iv(mul_iv((r_lo_v, r_lo_v), c_iv), (2 * FP, 2 * FP))))[1]
        def fv(t_iv: tuple[int, int]) -> int:
            def at_t(t_fp: int) -> int:
                if t_fp <= 0: return 0
                tr = pow_iv((t_fp, t_fp), (r_lo_v, r_lo_v))
                d = sub_iv(log_pt_iv(t_fp), c_iv)
                d2 = mul_iv(d, d)
                return mul_pos_iv(tr, (max(0, d2[0]), d2[1]))[1]
            mx = max(at_t(t_iv[0]), at_t(t_iv[1]))
            if t_iv[0] <= t_pk_v[1] and t_iv[1] >= t_pk_v[0] and pk_v > mx:
                mx = pk_v
            return mx
        return t_pk_v, fv

    r_lo_s, r_hi_s = q_to_iv(199, 100)[0], q_to_iv(201, 100)[1]
    r_lo_m, r_hi_m = q_to_iv(193, 100)[0], q_to_iv(200, 100)[1]
    r_lo_p, r_hi_p = q_to_iv(200, 100)[0], q_to_iv(225, 100)[1]
    r_lo_b, r_hi_b = q_to_iv(189, 100)[0], q_to_iv(200, 100)[1]
    t_pk_s, f_var_s = make_var_helper(r_lo_s)
    t_pk_m, f_var_m = make_var_helper(r_lo_m)
    t_pk_p, f_var_p = make_var_helper(r_lo_p)
    t_pk_b, f_var_b = make_var_helper(r_lo_b)

    num_mphi2_lo = 0
    num_mphi2_hi = 0
    den_0_16_lo = 0
    vnum_s = 0; vden_s = 0
    vnum_m = 0; vden_m = 0
    vnum_p = 0; vden_p = 0
    vnum_b = 0; vden_b = 0
    for ac in fine_abs:
        hc2 = h_r_cell(ac, r2)
        num_mphi2_lo += (-hc2[1] * h_fine_iv[0]) // FP
        num_mphi2_hi += -((-( (-hc2[0]) * h_fine_iv[1])) // FP) if hc2[0] <= 0 else ((-hc2[0]) * h_fine_iv[0]) // FP
        den_0_16_lo += (((ac[0] * ac[0]) // FP) * h_fine_iv[0]) // FP
        vnum_s += -((-(f_var_s(ac) * h_fine_iv[1])) // FP)
        vden_s += (pow_iv(ac, (r_hi_s, r_hi_s))[0] * h_fine_iv[0]) // FP
        vnum_m += -((-(f_var_m(ac) * h_fine_iv[1])) // FP)
        vden_m += (pow_iv(ac, (r_hi_m, r_hi_m))[0] * h_fine_iv[0]) // FP
        vnum_p += -((-(f_var_p(ac) * h_fine_iv[1])) // FP)
        vden_p += (pow_iv(ac, (r_hi_p, r_hi_p))[0] * h_fine_iv[0]) // FP
        vnum_b += -((-(f_var_b(ac) * h_fine_iv[1])) // FP)
        vden_b += (pow_iv(ac, (r_hi_b, r_hi_b))[0] * h_fine_iv[0]) // FP
    for j in range(U_FINE * S, len(abs_cells)):
        ac = abs_cells[j]
        hc2 = h_r_cell(ac, r2)
        num_mphi2_lo += (-hc2[1] * h_iv[0]) // FP
        num_mphi2_hi += -((-( (-hc2[0]) * h_iv[1])) // FP) if hc2[0] <= 0 else ((-hc2[0]) * h_iv[0]) // FP
        den_0_16_lo += (((ac[0] * ac[0]) // FP) * h_iv[0]) // FP
        vnum_s += -((-(f_var_s(ac) * h_iv[1])) // FP)
        vden_s += (pow_iv(ac, (r_hi_s, r_hi_s))[0] * h_iv[0]) // FP
        vnum_m += -((-(f_var_m(ac) * h_iv[1])) // FP)
        vden_m += (pow_iv(ac, (r_hi_m, r_hi_m))[0] * h_iv[0]) // FP
        vnum_p += -((-(f_var_p(ac) * h_iv[1])) // FP)
        vden_p += (pow_iv(ac, (r_hi_p, r_hi_p))[0] * h_iv[0]) // FP
        vnum_b += -((-(f_var_b(ac) * h_iv[1])) // FP)
        vden_b += (pow_iv(ac, (r_hi_b, r_hi_b))[0] * h_iv[0]) // FP
    e_lo = exp_pt_iv(FP)[0]
    B_ibp_hi = div_iv((2 * p_hi[1], 2 * p_hi[1]), mul_pos_iv((e_lo, e_lo), (g1p_lo, g1p_lo)))[1]
    coarse_cells_16_60 = []
    num_tail_coarse_hi = 0
    for u_s, u_e, sv in [(U_MAX, 36, 16), (36, 60, 4), (60, 120, 2)]:
        hv = q_to_iv(1, sv)
        for jv in range(u_s * sv, u_e * sv):
            u_lo_v = (jv * FP) // sv
            um_v = ((2 * jv + 1) * FP) // (2 * sv)
            pm_v = eval_phi_p_pt(corr, um_v)
            ug_v = mul_pos_iv((u_lo_v, u_lo_v), (g1p_lo, g1p_lo))[0]
            lip_v = div_iv((2 * FP, 2 * FP), (2 * sv * ug_v, 2 * sv * ug_v))[1] + 2
            b_dec1 = div_iv((FP, FP), (ug_v, ug_v))[1]
            u2_lo_v = (u_lo_v * u_lo_v) // FP
            b_dec2 = div_iv((B_ibp_hi, B_ibp_hi), (u2_lo_v, u2_lo_v))[1]
            b_dec_v = b_dec1 if b_dec1 <= b_dec2 else b_dec2
            ac_v = abs_iv((max(-b_dec_v, pm_v[0] - lip_v), min(b_dec_v, pm_v[1] + lip_v)))
            if u_s == U_MAX:
                if jv % 4 == 0:
                    coarse_cells_16_60.append(ac_v)
                else:
                    prev = coarse_cells_16_60[-1]
                    coarse_cells_16_60[-1] = (prev[0] if prev[0] <= ac_v[0] else ac_v[0], prev[1] if prev[1] >= ac_v[1] else ac_v[1])
            elif u_s == 36:
                coarse_cells_16_60.append(ac_v)
            hc2 = h_r_cell(ac_v, r2)
            num_mphi2_lo += (-hc2[1] * hv[0]) // FP
            if hc2[0] < 0:
                num_tail_coarse_hi += -((-( (-hc2[0]) * hv[1])) // FP)
            vnum_s += -((-(f_var_s(ac_v) * hv[1])) // FP)
            vden_s += (pow_iv(ac_v, (r_hi_s, r_hi_s))[0] * hv[0]) // FP
            vnum_m += -((-(f_var_m(ac_v) * hv[1])) // FP)
            vden_m += (pow_iv(ac_v, (r_hi_m, r_hi_m))[0] * hv[0]) // FP
            vnum_p += -((-(f_var_p(ac_v) * hv[1])) // FP)
            vden_p += (pow_iv(ac_v, (r_hi_p, r_hi_p))[0] * hv[0]) // FP
            vnum_b += -((-(f_var_b(ac_v) * hv[1])) // FP)
            vden_b += (pow_iv(ac_v, (r_hi_b, r_hi_b))[0] * hv[0]) // FP
    # Tail of -h_2(t) on [16, inf): take the TIGHTER of (a) coarse cell sum [16,120] + 2-IBP [120,inf),
    # OR (b) Exact Plancherel-splitting bound on [16,120] (t^2(-ln t - 1/4) <= t^2(-ln a - 1/4) + a^2(-ln a) with a=1/400) + 2-IBP [120,inf)!
    den_exact_iv = div_iv(mul_pos_iv(PI_IV, I2_iv), sqrt_iv((2 * FP, 2 * FP)))
    den_exact_lo = den_exact_iv[0]
    den_exact_hi = den_exact_iv[1]
    b120_u2 = div_iv((B_ibp_hi, B_ibp_hi), (14400 * FP, 14400 * FP))[1]
    t120_pow = pow_iv((b120_u2, b120_u2), q_to_iv(7, 4))[1]
    tail_120_inf = (96 * t120_pow) + 2
    T_16_hi = max(0, den_exact_hi - den_0_16_lo)
    ln400_hi = log_pt_iv(400 * FP)[1]
    planch_16_120 = -((-((ln400_hi - (FP >> 2)) * T_16_hi)) // FP) + ((104 * ln400_hi) // 160000 + 2)
    tail_16_120 = planch_16_120 if planch_16_120 <= num_tail_coarse_hi else num_tail_coarse_hi
    num_mphi2_hi += tail_16_120 + tail_120_inf
    alpha_lo = div_iv((num_mphi2_lo, num_mphi2_lo), (den_exact_hi, den_exact_hi))[0]
    alpha_hi = div_iv((num_mphi2_hi, num_mphi2_hi), (den_exact_lo, den_exact_lo))[1]
    assert alpha_lo > 0, f"alpha_lo <= 0: {alpha_lo}"

    U_VAR = 120
    u2_var = U_VAR * U_VAR * FP
    t_var_hi = div_iv((B_ibp_hi, B_ibp_hi), (u2_var, u2_var))[1]
    assert t_var_hi < t_pk_s[0] and t_var_hi < t_pk_m[0], f"2-IBP tail exceeds t_pk: {t_var_hi}"
    def finish_C2(r_lo_v, r_hi_v, vnum_v, vden_v):
        ar2_iv = sub_iv((2 * r_lo_v, 2 * r_lo_v), (FP, FP))
        L0_hi = sub_iv(log_pt_iv(div_iv((u2_var, u2_var), (B_ibp_hi, B_ibp_hi))[1]), q_to_iv(7, 20))[1]
        L02 = mul_pos_iv((L0_hi, L0_hi), (L0_hi, L0_hi))
        ar2_sq = mul_pos_iv(ar2_iv, ar2_iv)
        ar2_cu = mul_pos_iv(ar2_sq, ar2_iv)
        tail_br = add_iv(add_iv(div_iv(L02, ar2_iv), div_iv((4 * L0_hi, 4 * L0_hi), ar2_sq)), div_iv((8 * FP, 8 * FP), ar2_cu))
        pref = mul_pos_iv(pow_iv((B_ibp_hi, B_ibp_hi), (r_lo_v, r_lo_v)), pow_iv((U_VAR * FP, U_VAR * FP), neg_iv(ar2_iv)))
        vtail = mul_pos_iv(pref, tail_br)[1]
        rhi_sq = mul_pos_iv((r_hi_v, r_hi_v), (r_hi_v, r_hi_v))
        sub_t = div_iv((FP, FP), (2 * rhi_sq[1], 2 * rhi_sq[1]))[0]
        return div_iv((vnum_v + vtail, vnum_v + vtail), (vden_v, vden_v))[1] - sub_t
    C2_s = finish_C2(r_lo_s, r_hi_s, vnum_s, vden_s)
    C2_hi = finish_C2(r_lo_m, r_hi_m, vnum_m, vden_m)
    C2_pos = finish_C2(r_lo_p, r_hi_p, vnum_p, vden_p)
    C2_b = finish_C2(r_lo_b, r_hi_b, vnum_b, vden_b)

    a_lo_iv = (p_lo[0] >> 1, p_lo[1] >> 1)
    a_hi_iv = (p_hi[0] >> 1, p_hi[1] >> 1)
    def x_of_y(y_iv, a_iv):
        om_y = sub_iv((FP, FP), y_iv)
        rhs = sub_iv((2 * FP, 2 * FP), pow_iv(om_y, a_iv))
        inv_a = div_iv((FP, FP), a_iv)
        return sub_iv(pow_iv(rhs, inv_a), (FP, FP))
    # Part 1: Small y in (0, 1/200]: uses tight C2_s on [1.99, 2.01]!
    y_cut = q_to_iv(1, 200)
    x_at_cut_lo = x_of_y(y_cut, a_hi_iv)[0]
    Myx_hi = div_iv(y_cut, (x_at_cut_lo, x_at_cut_lo))[1]
    omy_cut = sub_iv((FP, FP), y_cut)
    quad_fac_hi = FP + div_iv(mul_pos_iv((Myx_hi, Myx_hi), (Myx_hi, Myx_hi)), mul_pos_iv(omy_cut, omy_cut))[1]
    lin_gain_lo = mul_pos_iv((alpha_lo, alpha_lo), sub_iv(a_lo_iv, (FP, FP)))[0]
    quad_loss_hi = mul_pos_iv((C2_s, C2_s), (quad_fac_hi, quad_fac_hi))[1]
    assert lin_gain_lo > quad_loss_hi, (
        f"[{p_a_num}/{p_a_den}] Corner small-y failed: lin={lin_gain_lo} <= quad={quad_loss_hi} "
        f"(alpha={alpha_lo}, C2_s={C2_s}, Myx={Myx_hi})"
    )
    # Part 2: Remaining y in [1/200, 106/1000] (r_lb in [2.01, 2.2371]): geometric boxes using split C2_hi (on [1.93,2]) & C2_pos (on [2,2.25])!
    ya = q_to_iv(1, 200)[0]
    y_end = q_to_iv(106, 1000)[1]
    j_idx = 0
    while ya < y_end:
        yb = (ya * 102) // 100 + 1
        if yb > y_end:
            yb = y_end
        y_iv = (ya, yb)
        x_lo_j = x_of_y((ya, ya), a_hi_iv)[0]
        x_hi_j = x_of_y((yb, yb), a_lo_iv)[1]
        x_iv = (x_lo_j, x_hi_j)
        yx_lo = ya - x_of_y((ya, ya), a_lo_iv)[1]
        assert yx_lo > 0, f"y - x <= 0 at j={j_idx}"
        omy = sub_iv((FP, FP), y_iv)
        term_lin = div_iv(mul_pos_iv((alpha_lo, alpha_lo), (yx_lo, yx_lo)), omy)[0]
        x2 = mul_pos_iv(x_iv, x_iv)
        y2 = mul_pos_iv(y_iv, y_iv)
        t_q1 = div_iv(x2, add_iv((FP, FP), x_iv))[1]
        t_q2 = div_iv(mul_pos_iv(sub_iv((FP, FP), x_iv), y2), mul_pos_iv(omy, omy))[1]
        term_quad = mul_pos_iv((C2_hi, C2_hi), (t_q1, t_q1))[1] + mul_pos_iv((C2_pos, C2_pos), (t_q2, t_q2))[1]
        assert term_lin > term_quad, (
            f"[{p_a_num}/{p_a_den}] Corner mid-y j={j_idx} (y=[{ya},{yb}]) failed: lin={term_lin} <= quad={term_quad} (alpha={alpha_lo}, C2_pos={C2_pos})"
        )
        ya = yb
        j_idx += 1

    # B5b: Close ALL of r in [2.10, 3.80] by 1D Full Holder (since Phi_p'(r) < 0 on [2, 2.50]):
    # (1) For r in [2.10, 2.50]: if r_lb(x) <= 2.10, Phi_p(r) <= Phi_p(r_lb(x)) already closed by B5!
    #     If r_lb(x) in [r_a, r_b] subset [2.10, 2.50], then s1 <= s1_hi(r_b), r1 = 1/s1 >= 1/s1_hi(r_b),
    #     and Phi_p(r) <= Phi_p(r_a); certify s1*Phi_p(r1) + (1-s1)*Phi_p(r_a) < Phi_p(2)!
    # (2) For r in [2.50, 3.80] and ALL x in [0, x_max]: certify s1*Phi_p(1/s1) + (1-s1)*Phi_p(r) < Phi_p(2)!
    # B5b: Close ALL of r in [2.08, 3.80] by 1D Full Holder with ZERO-OFFSET integral of Phi_p'(t):
    #   Phi_p(r1) - Phi_p(2) = int_{r1}^2 (-Phi_p'(t)) dt  (for r1 = 1/s1 in [1.89, 2.00])
    #   Phi_p(r)  - Phi_p(2) = -int_2^r (-Phi_p'(t)) dt    (for r in [2.08, 2.50])
    #   Phi_p(r)  - Phi_p(2) <= ln(Ip_hi(r)) - ln(I2_lo)   (for r in [2.50, 3.80])
    from fp_iv import log_iv
    lnI2_lo = log_iv(I2_iv)[0]
    h_c_iv = q_to_iv(1, 4)

    def eval_Ip_hi_1d_atom(r_iv):
        int_hi = 0
        for ac in fine_abs:
            int_hi += -((-(pow_iv(ac, r_iv)[1] * h_fine_iv[1])) // FP)
        for j in range(U_FINE * S, len(abs_cells)):
            int_hi += -((-(pow_iv(abs_cells[j], r_iv)[1] * h_iv[1])) // FP)
        for ac in coarse_cells_16_60:
            int_hi += -((-(pow_iv(ac, r_iv)[1] * h_c_iv[1])) // FP)
        ug_lo = 60 * g1p_lo
        t1_pow = pow_iv((ug_lo, ug_lo), neg_iv(r_iv))[1]
        tail_1 = div_iv((60 * t1_pow, 60 * t1_pow), sub_iv(r_iv, (FP, FP)))[1]
        b_u2 = div_iv((B_ibp_hi, B_ibp_hi), (3600 * FP, 3600 * FP))[1]
        if b_u2 < FP:
            t2_pow = pow_iv((b_u2, b_u2), r_iv)[1]
            tail_2 = div_iv((60 * t2_pow, 60 * t2_pow), sub_iv((2 * r_iv[0], 2 * r_iv[1]), (FP, FP)))[1]
            tail_hi = tail_1 if tail_1 <= tail_2 else tail_2
        else:
            tail_hi = tail_1
        return div_iv(mul_pos_iv(sqrt_iv(r_iv), (int_hi + tail_hi, int_hi + tail_hi)), PI_IV)[1]

    def eval_Ip_hi_1d(r_iv):
        w = r_iv[1] - r_iv[0]
        if w <= FP // 100:
            return eval_Ip_hi_1d_atom(r_iv)
        n_sub = (w * 100) // FP + 1
        mx = 0
        for ii in range(n_sub):
            ra_i = r_iv[0] + (w * ii) // n_sub
            rb_i = r_iv[0] + (w * (ii + 1)) // n_sub + 1
            if rb_i > r_iv[1]:
                rb_i = r_iv[1]
            v = eval_Ip_hi_1d_atom((ra_i, rb_i))
            if v > mx:
                mx = v
        return mx

    # Exact zero-inflation upper bound on int_0^inf |phi_p(u)|^t du for t >= 2 via Plancherel subtraction:
    #   int_0^inf |phi|^t = (pi/sqrt(2))*I_p(2) - int_0^inf |phi|^2*(1 - |phi|^{t-2}) du
    #   <= den_exact_hi - int_0^3 |phi|_lo^2 * (1 - |phi|_hi^{t_lo - 2}) du!
    def neg_Phip_prime_lo(t_iv):
        num_hi = 0
        sub_den_lo = 0
        tm2_lo = max(0, t_iv[0] - 2 * FP)
        for ac in fine_abs:
            hc = h_r_cell(ac, t_iv)
            num_hi += -((-(hc[1] * h_fine_iv[1])) // FP) if hc[1] >= 0 else (hc[1] * h_fine_iv[0]) // FP
            if tm2_lo > 0 and ac[0] > 0 and ac[1] < FP:
                ac0_2 = (ac[0] * ac[0]) // FP
                ac1_tm2 = pow_iv((ac[1], ac[1]), (tm2_lo, tm2_lo))[1]
                if ac1_tm2 < FP:
                    sub_den_lo += (((ac0_2 * (FP - ac1_tm2)) // FP) * h_fine_iv[0]) // FP
        for j in range(U_FINE * S, len(abs_cells)):
            ac = abs_cells[j]
            hc = h_r_cell(ac, t_iv)
            num_hi += -((-(hc[1] * h_iv[1])) // FP) if hc[1] >= 0 else (hc[1] * h_iv[0]) // FP
            if tm2_lo > 0 and ac[0] > 0 and ac[1] < FP:
                ac0_2 = (ac[0] * ac[0]) // FP
                ac1_tm2 = pow_iv((ac[1], ac[1]), (tm2_lo, tm2_lo))[1]
                if ac1_tm2 < FP:
                    sub_den_lo += (((ac0_2 * (FP - ac1_tm2)) // FP) * h_iv[0]) // FP
        assert num_hi < 0, f"neg_Phip_prime_lo failed: num_hi={num_hi}"
        den_use = den_exact_hi - sub_den_lo
        return div_iv((-num_hi, -num_hi), (den_use, den_use))[0]

    # Exact upper bound on s1*(Phi_p(1/s1) - Phi_p(2)) for s1 = (1+x)/2 (r1 = 2/(1+x) in [1.89, 2.00]):
    # By Taylor at r=2 with -Phi_p'(2) <= alpha_hi and Phi_p''(r) <= C2_hi on [1.89, 2.10]:
    #   s1*(Phi_p(1/s1) - Phi_p(2)) <= s1*(alpha_hi*(2 - 1/s1) + (C2_hi/2)*(2 - 1/s1)^2)
    #                               = alpha_hi * x + C2_hi * x^2 / (1 + x)!!  (EXACT ALGEBRA!)
    def loss_r1_hi(x_hi_fp: int) -> int:
        t1 = mul_pos_iv((alpha_hi, alpha_hi), (x_hi_fp, x_hi_fp))[1]
        x2 = mul_pos_iv((x_hi_fp, x_hi_fp), (x_hi_fp, x_hi_fp))[1]
        t2 = div_iv(mul_pos_iv((C2_b, C2_b), (x2, x2)), (FP + x_hi_fp, FP + x_hi_fp))[1]
        return t1 + t2

    # Cumulative lower bound on Phi_p(2) - Phi_p(r) on r in [2.00, 2.50] (step 0.01 on [2.00,2.20], 0.005 on [2.20,2.26], 0.02 on [2.26,2.50] -> 44 steps!)
    r_drop_pts = []  # (r_200, drop_lo)
    cur_200 = 400
    cur_drop = 0
    r_drop_pts.append((cur_200, cur_drop))
    while cur_200 < 500:
        step_200 = 1 if (440 <= cur_200 < 452) else (2 if cur_200 < 440 else 4)
        t_iv = (q_to_iv(cur_200, 200)[0], q_to_iv(cur_200 + step_200, 200)[1])
        g_lo = neg_Phip_prime_lo(t_iv)
        cur_drop += (g_lo * step_200) // 200
        cur_200 += step_200
        r_drop_pts.append((cur_200, cur_drop))

    # Check r_lb in [2.235, 2.50] (overlapping y_end=106/1000 -> r=2.2371):
    for ir_d in range(len(r_drop_pts) - 1):
        ra_200, d_ra = r_drop_pts[ir_d]
        rb_200, _ = r_drop_pts[ir_d + 1]
        if ra_200 < 447:
            continue
        rb = q_to_iv(rb_200, 200)
        yb_b = sub_iv((FP, FP), div_iv((2 * FP, 2 * FP), (rb[1], rb[1])))[1]
        x_hi_b = x_of_y((yb_b, yb_b), a_lo_iv)[1]
        gain_r = mul_pos_iv(((FP - x_hi_b) >> 1, (FP - x_hi_b) >> 1), (d_ra, d_ra))[0]
        loss_r1 = loss_r1_hi(x_hi_b)
        assert loss_r1 < gain_r, f"[{p_a_num}/{p_a_den}] B5b [2.235,2.50] r=[{ra_200}/200,{rb_200}/200] failed: loss={loss_r1} >= gain={gain_r} (alpha_hi={alpha_hi})"

    # Strip r in [2.50, 3.80], ALL x in [0, x_max]:
    xmax_hi = sub_iv(pow_iv((2 * FP, 2 * FP), div_iv((FP, FP), a_lo_iv)), (FP, FP))[1]
    assert div_iv((2 * FP, 2 * FP), (FP + xmax_hi, FP + xmax_hi))[0] >= q_to_iv(189, 100)[1], "r1_min < 1.89!"
    max_lnI_strip = log_pt_iv(eval_Ip_hi_1d((q_to_iv(250, 100)[0], q_to_iv(380, 100)[1])))[1]
    strip_drop_lo = lnI2_lo - max_lnI_strip
    assert strip_drop_lo > 0, f"[{p_a_num}/{p_a_den}] B5b strip_drop_lo <= 0: {strip_drop_lo}"
    gain_s = mul_pos_iv(((FP - xmax_hi) >> 1, (FP - xmax_hi) >> 1), (strip_drop_lo, strip_drop_lo))[0]
    loss_s = loss_r1_hi(xmax_hi)
    assert loss_s < gain_s, f"[{p_a_num}/{p_a_den}] B5b strip [2.50,3.80] failed: loss={loss_s} >= gain={gain_s}"

    # B6: Case 2c Middle (r in [3.80, 8.0]) & Tail (r >= 8.0) via K_p(s1, r)
    # Reuses fine_abs [0,3], abs_cells [3,16], and coarse_cells_16_60 [16,60] + 2-IBP tail beyond UK_MAX=56!
    def lookup_abs_phi(v_lo_fp: int, v_hi_fp: int) -> int:
        if v_hi_fp < U_FINE * FP:
            j_lo = (v_lo_fp * S_FINE) // FP
            j_hi = min(len(fine_abs) - 1, (v_hi_fp * S_FINE) // FP)
            mx = 0
            for jj in range(j_lo, j_hi + 1):
                if fine_abs[jj][1] > mx: mx = fine_abs[jj][1]
            return mx
        if v_lo_fp < U_FINE * FP:
            a1 = lookup_abs_phi(v_lo_fp, U_FINE * FP - 1)
            a2 = lookup_abs_phi(U_FINE * FP, v_hi_fp)
            return a1 if a1 >= a2 else a2
        if v_hi_fp < U_MAX * FP:
            j_lo = (v_lo_fp * S) // FP
            j_hi = min(len(abs_cells) - 1, (v_hi_fp * S) // FP)
            mx = 0
            for jj in range(j_lo, j_hi + 1):
                if abs_cells[jj][1] > mx: mx = abs_cells[jj][1]
            return mx
        if v_lo_fp >= U_MAX * FP and v_hi_fp < 60 * FP:
            j_lo = ((v_lo_fp - U_MAX * FP) * 4) // FP
            j_hi = min(len(coarse_cells_16_60) - 1, ((v_hi_fp - U_MAX * FP) * 4) // FP)
            mx = 0
            for jj in range(j_lo, j_hi + 1):
                if coarse_cells_16_60[jj][1] > mx: mx = coarse_cells_16_60[jj][1]
            return mx
        # Straddling boundary or >= 60: use exact decay bound min(1/(v*g1p), B_ibp/v^2)!
        b1 = div_iv((FP, FP), mul_pos_iv((v_lo_fp, v_lo_fp), (g1p_lo, g1p_lo)))[1]
        v2_lo = (v_lo_fp * v_lo_fp) // FP
        b2 = div_iv((B_ibp_hi, B_ibp_hi), (v2_lo, v2_lo))[1] if v2_lo > 0 else FP
        return b1 if b1 <= b2 else b2

    r_edges = [
        q_to_iv(380, 100), q_to_iv(410, 100), q_to_iv(450, 100), q_to_iv(500, 100),
        q_to_iv(560, 100), q_to_iv(640, 100), q_to_iv(720, 100), q_to_iv(800, 100),
    ]
    # u-grid on [0, 5] (SK_f = 32), [5, 16] (SK_c = 12), [16, 56] (SK_t = 2): zero extra Filon calls!
    UK_MAX = 56
    SK_f, SK_c, SK_t = 32, 12, 2
    u_segs = [((j * FP) // SK_f, ((j + 1) * FP) // SK_f, SK_f) for j in range(5 * SK_f)] + \
             [((j * FP) // SK_c, ((j + 1) * FP) // SK_c, SK_c) for j in range(5 * SK_c, 16 * SK_c)] + \
             [((j * FP) // SK_t, ((j + 1) * FP) // SK_t, SK_t) for j in range(16 * SK_t, UK_MAX * SK_t)]
    max_K_mid_diff = -10 * FP
    max_K_tail_diff = -10 * FP
    n_x = 10
    for ix in range(n_x):
        xa = (xmax_hi * ix) // n_x
        xb = (xmax_hi * (ix + 1)) // n_x + 1
        s1_iv = ((FP + xa) >> 1, ((FP + xb + 1) >> 1))
        oms1_iv = sub_iv((FP, FP), s1_iv)
        sq_s1 = sqrt_iv(s1_iv)
        phi1_u = [lookup_abs_phi((sq_s1[0] * ua) // FP, -((-(sq_s1[1] * ub)) // FP)) for ua, ub, _ in u_segs]

        for ir in range(len(r_edges) - 1):
            r_iv = (r_edges[ir][0], r_edges[ir + 1][1])
            inv_sqr = div_iv((FP, FP), sqrt_iv(r_iv))
            E_iv = mul_pos_iv(r_iv, oms1_iv)
            acc_hi = 0
            for idx_u, (ua, ub, sk_u) in enumerate(u_segs):
                v2_lo = (inv_sqr[0] * ua) // FP
                v2_hi = -((-(inv_sqr[1] * ub)) // FP)
                p2_hi = lookup_abs_phi(v2_lo, v2_hi)
                p2_pow = pow_iv((0, p2_hi), E_iv)[1]
                prod = -((-(phi1_u[idx_u] * p2_pow)) // FP)
                acc_hi += -((-prod) // sk_u)
            # Tail on [UK_MAX, inf): take min of 1-IBP bound and 2-IBP bound!
            # 1-IBP: c1 * (sqrt(r_hi)/g1p_lo)^E_lo * UK_MAX^{-E_lo} / E_lo
            # 2-IBP: (B_ibp/(s1_lo * u^2)) * (B_ibp * r_hi / u^2)^E_lo => int_U^inf u^{-2-2E} du = U^{-1-2E}/(1+2E)
            E_lo = E_iv[0]
            c1 = div_iv((FP, FP), mul_pos_iv((sq_s1[0], sq_s1[0]), (g1p_lo, g1p_lo)))
            c2 = pow_iv(div_iv(sqrt_iv(r_iv), (g1p_lo, g1p_lo)), (E_lo, E_lo))
            u_pow = pow_iv((UK_MAX * FP, UK_MAX * FP), (-E_lo, -E_lo))
            tail_1 = div_iv(mul_pos_iv(mul_pos_iv(c1, c2), u_pow), (E_lo, E_lo))[1]
            # 2-IBP tail on both factors: |phi1| <= B_ibp/(s1_lo*u^2), |phi2| <= (B_ibp*r_hi)/u^2 (note min with 1 handled via min(tail_1, tail_2)):
            # Use |phi1| <= 1/(sqrt(s1_lo)*g1p_lo*u) and |phi2| <= (B_ibp*r_hi)/u^2 => int_U^inf du / u^{1+2E} = U^{-2E}/(2E)
            Br_hi = mul_pos_iv((B_ibp_hi, B_ibp_hi), (r_iv[1], r_iv[1]))[1]
            Br_u2 = div_iv((Br_hi, Br_hi), (UK_MAX * UK_MAX * FP, UK_MAX * UK_MAX * FP))[1]
            if Br_u2 < FP:
                tail_2 = div_iv(mul_pos_iv(c1, pow_iv((Br_u2, Br_u2), (E_lo, E_lo))), (2 * E_lo, 2 * E_lo))[1]
                tail_K = tail_1 if tail_1 <= tail_2 else tail_2
            else:
                tail_K = tail_1
            K_hi = div_iv((acc_hi + tail_K, acc_hi + tail_K), PI_IV)[1]
            diff = K_hi - I2_iv[0]
            assert diff < 0, f"[{p_a_num}/{p_a_den}] K_p mid failed ix={ix}, ir={ir}: diff={diff}"
            if diff > max_K_mid_diff:
                max_K_mid_diff = diff

        acc_inf = 0
        c_exp_lo = (oms1_iv[0] * m2_iv[0]) // (2 * FP)
        for idx_u, (ua, ub, sk_u) in enumerate(u_segs):
            ua2 = (ua * ua) // FP
            g_hi = exp_pt_iv(-((c_exp_lo * ua2) // FP))[1]
            prod = -((-(phi1_u[idx_u] * g_hi)) // FP)
            acc_inf += -((-prod) // sk_u)
        uk2 = UK_MAX * UK_MAX * FP
        g_tail = div_iv(exp_pt_iv(-((c_exp_lo * uk2) // FP)), (2 * c_exp_lo * UK_MAX, 2 * c_exp_lo * UK_MAX))[1]
        Kinf_hi = div_iv((acc_inf + g_tail, acc_inf + g_tail), PI_IV)[1]
        E8_lo = 8 * oms1_iv[0]
        sg = mul_pos_iv((sq_s1[0], sq_s1[0]), (g1p_lo, g1p_lo))[0]
        p_t1 = mul_pos_iv(div_iv((2 * FP, 2 * FP), (3 * sg, 3 * sg)), pow_iv(rho_iv, (E8_lo, E8_lo)))[1]
        p_t2 = mul_pos_iv(
            div_iv((FP, FP), mul_pos_iv((sg, sg), (E8_lo, E8_lo))),
            pow_iv((5 * g1p_lo, 5 * g1p_lo), (-E8_lo, -E8_lo))
        )[1]
        tail_8_hi = div_iv((p_t1 + p_t2, p_t1 + p_t2), PI_IV)[1]
        diff_t = Kinf_hi + tail_8_hi - I2_iv[0]
        assert diff_t < 0, f"[{p_a_num}/{p_a_den}] K_p tail failed ix={ix}: diff={diff_t}"
        if diff_t > max_K_tail_diff:
            max_K_tail_diff = diff_t

    return {
        "p_interval": f"[{p_a_num}/{p_a_den}, {p_b_num}/{p_b_den}]",
        "alpha_lo": iv_fmt((alpha_lo, alpha_lo)),
        "C2_hi": iv_fmt((C2_hi, C2_hi)),
        "max_1a_hr": max_hr_num,
        "max_1b_diff": max_case1b_diff,
        "gain_4_lo": gain_4_lo,
        "tail_4_hi": tail_4_hi,
        "max_K_mid_diff": max_K_mid_diff,
        "max_K_tail_diff": max_K_tail_diff,
        "ok": True,
    }


def main():
    t0 = time.time()
    p0_res = check_p0_bracket()
    print("B1 p0 bracket:", p0_res, flush=True)

    pts = [
        (2626, 100), (2675, 100), (2725, 100), (2775, 100), (2825, 100),
        (2875, 100), (295, 10), (305, 10), (315, 10), (325, 10),
        (34, 1), (36, 1), (38, 1), (41, 1), (44, 1), (48, 1),
        (52, 1), (56, 1), (61, 1), (66, 1), (72, 1), (78, 1),
        (85, 1), (92, 1), (100, 1),
    ]
    tasks = [(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1)]
    results = []
    with Pool(8) as pool:
        for idx_done, res in enumerate(pool.imap(verify_ball_subinterval, tasks), 1):
            results.append(res)
            print(f"  [{idx_done:2d}/{len(tasks)}] {res['p_interval']} PASS (1b={res['max_1b_diff']}, Kmid={res['max_K_mid_diff']}, Ktail={res['max_K_tail_diff']})", flush=True)
    os.makedirs("certificates", exist_ok=True)
    with open("certificates/ball_certificate.json", "w", encoding="utf-8") as f:
        json.dump({"p0_bracket": p0_res, "subintervals": results}, f, indent=2)

    dt = time.time() - t0
    print(f"ALL {len(results)}/{len(results)} BALL [26.26, 100] SUB-INTERVALS CERTIFIED IN {dt:.1f}s!", flush=True)
    for r in [results[0], results[5], results[10], results[-1]]:
        print(" ", r["p_interval"], "alpha>=", r["alpha_lo"], "C2<=", r["C2_hi"],
              "1b_diff=", r["max_1b_diff"], "K_mid=", r["max_K_mid_diff"], "K_tail=", r["max_K_tail_diff"], flush=True)


if __name__ == "__main__":
    main()
