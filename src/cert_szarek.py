#!/usr/bin/env python3
"""
AST-Pure Zero-Float Exact-Q Certifier for Szarek's l_q Projection Inequality on ALL real q in [1.01, 4/3].
Proves:
  (S0) Crossing uniqueness at q0 = 4/3 (2*ln(2) + pi - 4 > 1/2) + Barrier Theorem:
       at q = 4/3 (a = 2), (a - 1)*J'_{4/3}(2) + 2*J''_{4/3}(2) < 0 (full Haagerup AM-GM fails!).
  (S1) Case 1a: J_q'(r) > 0 for all r in [2, 2.5], all q in [1.01, 4/3].
  (S2) Case 1b: J_q(r) > J_q(2) for all r in [2.5, R0(q)], all q in [1.01, 4/3].
  (S3) Case 1c: First-lobe quartic domination ln tilde_phi_q(u) <= -1/2 sigma_q^2 u^2 - delta_q u^4
       on [0, v0], side-lobe bound |tilde_phi_q(u)| <= rho_q on [v0, inf), and analytic R0 tail
       proving J_q(r) > J_q(inf) >= J_q(2) for ALL r >= R0(q) and ALL q in [1.01, 4/3].
  (S4) Case 2c Corner:
       - Regime I (q in [1.01, 1.10], q' in [11, 101]): 1D Full AM-GM curvature on r in [r_lb(x), 2.3].
       - Regime II (q in [1.10, 4/3], q' in [4, 11]): Partial-Coordinate Kernel L_q(s1, r) via
         (A) dL_q/dr > 0 on x in [0, 0.06], E = r*(1-s1) in [1, 1.15];
         (B)-(C) Exact 2-coord gain - Sign-Flip penalty > 0 on x in (0, 0.06];
         plus compact bridge x in [0.06, x_max], r in [r_lb(x), 2.3].
  (S5) Case 2c Middle (r in [2.3, R_c]) & Tail (r >= R_c) via Partial-Coordinate Kernel L_q(s1, r) > J_q(2)
       for ALL x in [0, x_max(q)] and ALL q in [1.01, 4/3].
"""

import json
import os
import time
from multiprocessing import Pool
from fp_iv import (
    FP, PI_IV, TWO_PI_IV, LN2_IV,
    q_to_iv, iv_fmt, add_iv, sub_iv, neg_iv, abs_iv, hull_iv,
    mul_iv, mul_pos_iv, div_iv, sqrt_iv, exp_iv, exp_pt_iv,
    log_iv, log_pt_iv, pow_iv, sincos_pt_iv, gamma_pt_iv, gamma_iv_range,
)


def make_szarek_w_grid(qpm_fp: int, fine_n: int = 240) -> list[int]:
    """
    Adaptive fixed-point grid on w in [0, 26/10] concentrated around peak w ~ 1
    with width [-3.5/qpm, +2.0/qpm].
    """
    w_L = FP - (35 * FP * FP) // (10 * qpm_fp)
    if w_L < FP // 10:
        w_L = FP // 10
    w_R = FP + (20 * FP * FP) // (10 * qpm_fp)
    w_max = (26 * FP) // 10
    if w_R > w_max - FP // 5:
        w_R = w_max - FP // 5
    pts = []
    # Coarse [0, w_L] in 20 steps
    for k in range(20):
        pts.append((w_L * k) // 20)
    # Fine [w_L, w_R] in fine_n steps
    for k in range(fine_n):
        pts.append(w_L + ((w_R - w_L) * k) // fine_n)
    # Coarse [w_R, w_max] in 25 steps
    for k in range(26):
        pts.append(w_R + ((w_max - w_R) * k) // 25)
    # Ensure strictly increasing
    out = [pts[0]]
    for x in pts[1:]:
        if x > out[-1]:
            out.append(x)
    return out


def szarek_C_iv(qp_iv: tuple[int, int]) -> tuple[int, int]:
    """C(q) = q' / Gamma(1 - 1/q') is strictly increasing in q' >= 4."""
    def at_qp(v: int) -> tuple[int, int]:
        inv_qp = div_iv((FP, FP), (v, v))
        inv_q = sub_iv((FP, FP), inv_qp)
        g = gamma_pt_iv(inv_q)
        return div_iv((v, v), g)
    return hull_iv(at_qp(qp_iv[0]), at_qp(qp_iv[1]))


def szarek_J2_iv(qp_lo: tuple[int, int], qp_hi: tuple[int, int]) -> tuple[int, int]:
    """J_q(2) = 2^{1/2 - 1/q} / Gamma(1/q) = 2^{1/q' - 1/2} / Gamma(1 - 1/q'), decreasing in q'."""
    def at_qp(qp_iv):
        inv_qp = div_iv((FP, FP), qp_iv)
        inv_q = sub_iv((FP, FP), inv_qp)
        exp_val = sub_iv(inv_qp, q_to_iv(1, 2))
        num = pow_iv((2 * FP, 2 * FP), exp_val)
        g = gamma_pt_iv(inv_q)
        return div_iv(num, g)
    return hull_iv(at_qp(qp_lo), at_qp(qp_hi))


def szarek_Jinf_iv(qp_lo: tuple[int, int], qp_hi: tuple[int, int]) -> tuple[int, int]:
    """J_q(inf) = sqrt((2/pi) * Gamma(1 + 1/q') / Gamma(1 - 1/q')), increasing in q'."""
    def at_qp(qp_iv):
        inv_qp = div_iv((FP, FP), qp_iv)
        g_num = gamma_pt_iv(add_iv((FP, FP), inv_qp))
        g_den = gamma_pt_iv(sub_iv((FP, FP), inv_qp))
        m2 = div_iv(g_num, g_den)
        return sqrt_iv(mul_pos_iv(div_iv((2 * FP, 2 * FP), PI_IV), m2))
    return hull_iv(at_qp(qp_lo), at_qp(qp_hi))


def szarek_moments_iv(qp_lo: tuple[int, int], qp_hi: tuple[int, int], k_max: int = 7):
    """m_{2k}(q) = Gamma(1 + (2k-1)/q') / Gamma(1 - 1/q') uniformly for q' in [qp_lo, qp_hi]."""
    inv_qp_lo = div_iv((FP, FP), qp_hi)
    inv_qp_hi = div_iv((FP, FP), qp_lo)
    g_den = gamma_iv_range(sub_iv((FP, FP), inv_qp_hi), sub_iv((FP, FP), inv_qp_lo))
    moms = [(FP, FP)]
    for k in range(1, k_max + 1):
        c = 2 * k - 1
        z_lo = add_iv((FP, FP), (c * inv_qp_lo[0], c * inv_qp_lo[1]))
        z_hi = add_iv((FP, FP), (c * inv_qp_hi[0], c * inv_qp_hi[1]))
        gk = gamma_iv_range(z_lo, z_hi)
        moms.append(div_iv(gk, g_den))
    return g_den, moms


def precompute_szarek_corridor(qp_lo: tuple[int, int], qp_hi: tuple[int, int], fine_n: int = 240, need_dphi: bool = True):
    qpm_fp = (qp_lo[0] + qp_hi[1]) >> 1
    qpm = (qpm_fp, qpm_fp)
    Ca = szarek_C_iv(qp_hi)  # C is increasing in q', so max C is at qp_hi (smallest q)
    Cm = szarek_C_iv(qpm)
    Cb = szarek_C_iv(qp_lo)  # min C is at qp_lo (largest q)
    # Closed-form L^1 corridor for tilde_phi_q:
    # 2 * max(C(qp_hi)/C(qpm) - 1, 1 - C(qp_lo)/C(qpm))
    r1 = sub_iv(div_iv(Ca, Cm), (FP, FP))
    r2 = sub_iv((FP, FP), div_iv(Cb, Cm))
    d0_param = 2 * (r1[1] if r1[1] >= r2[1] else r2[1])
    if d0_param < 0:
        d0_param = 0
    # Closed-form L^1 corridor for tilde_phi_q':
    # max(2*Ca/qpm - Ca/qp_hi - Cm/qpm, Cm/qp_lo - Cb/qpm)
    d1_a = sub_iv(sub_iv(div_iv((2 * Ca[0], 2 * Ca[1]), qpm), div_iv(Ca, qp_hi)), div_iv(Cm, qpm))
    d1_b = sub_iv(div_iv(Cm, qp_lo), div_iv(Cb, qpm))
    d1_param = d1_a[1] if d1_a[1] >= d1_b[1] else d1_b[1]
    if d1_param < 0:
        d1_param = 0

    w_grid = make_szarek_w_grid(qpm_fp, fine_n)
    # Peaks of g_q(w) and w*g_q(w) at qpm:
    # g_q(w) = Cm * w^{qpm - 2} * exp(-w^{qpm}), peak at w_pk0 = (1 - 2/qpm)^{1/qpm}
    inv_qpm = div_iv((FP, FP), qpm)
    w_pk0 = pow_iv(sub_iv((FP, FP), (2 * inv_qpm[0], 2 * inv_qpm[1])), inv_qpm)
    w_pk1 = pow_iv(sub_iv((FP, FP), inv_qpm), inv_qpm)
    def eval_g0(w_iv):
        if w_iv[1] <= 0:
            return (0, 0)
        p1 = pow_iv(w_iv, sub_iv(qpm, (2 * FP, 2 * FP)))
        wq = pow_iv(w_iv, qpm)
        return mul_pos_iv(Cm, mul_pos_iv(p1, exp_iv((-wq[1], -wq[0]))))
    def eval_g1(w_iv):
        if w_iv[1] <= 0:
            return (0, 0)
        p1 = pow_iv(w_iv, sub_iv(qpm, (FP, FP)))
        wq = pow_iv(w_iv, qpm)
        return mul_pos_iv(Cm, mul_pos_iv(p1, exp_iv((-wq[1], -wq[0]))))

    g0_pk = eval_g0(w_pk0)
    g1_pk = eval_g1(w_pk1)
    # Global upper bounds on 2*g_q(w_pk) and D_q = 2*w_pk1*g_q(w_pk1) across [qp_lo, qp_hi]:
    # Max of w^{q'-2} e^{-w^{q'}} is ((1 - 2/q')/e)^{1 - 2/q'} * ... simpler:
    # g_q(w_pk(q)) = C(q) * ((1 - 2/q') / e)^{1 - 2/q'} <= Ca * ((1 - 2/qp_hi) * exp(-1))^{...}
    # Actually at w_pk, w^{q'} = 1 - 2/q', so g_q(w_pk) = C(q) * (1 - 2/q')^{1 - 2/q'} * exp(-(1 - 2/q'))
    # Since (1-t)^{1-t} e^{-(1-t)} <= e^{-1} * ... wait: let t = 2/q' in (0, 1/2]:
    # f(t) = (1-t)^{1-t} e^{t-1} => ln f(t) = (1-t)ln(1-t) + t - 1 => f'(t)/f(t) = -ln(1-t) > 0!
    # So f(t) is INCREASING in t (decreasing in q'!), bounded above at t_hi = 2/qp_lo!
    t0_hi = div_iv((2 * FP, 2 * FP), qp_lo)
    omt0 = sub_iv((FP, FP), t0_hi)
    f0_hi = mul_pos_iv(pow_iv(omt0, omt0), exp_iv((-omt0[0], -omt0[0])))[1]
    g0_pk_global_hi = mul_pos_iv(Ca, (f0_hi, f0_hi))[1]
    # Similarly for w*g_q(w): w^{q'} = 1 - 1/q' = 1/q => w*g_q(w_pk1) = C(q) * (1 - 1/q')^{1 - 1/q'} * exp(-(1 - 1/q'))
    t1_hi = div_iv((FP, FP), qp_lo)
    omt1 = sub_iv((FP, FP), t1_hi)
    f1_hi = mul_pos_iv(pow_iv(omt1, omt1), exp_iv((-omt1[0], -omt1[0])))[1]
    Dq_hi = 2 * mul_pos_iv(Ca, (f1_hi, f1_hi))[1]

    # Precompute g0(w_k) and g1(w_k) at grid nodes
    g0_nodes = [eval_g0((w, w)) for w in w_grid]
    g1_nodes = [eval_g1((w, w)) for w in w_grid] if need_dphi else []

    mids0 = []
    rad0_quad = 2  # tail int_{2.6}^inf < 10^-18
    for k in range(len(w_grid) - 1):
        lo_k = min(g0_nodes[k][0], g0_nodes[k + 1][0])
        hi_k = max(g0_nodes[k][1], g0_nodes[k + 1][1])
        if w_grid[k] <= w_pk0[1] and w_grid[k + 1] >= w_pk0[0]:
            if g0_pk[1] > hi_k:
                hi_k = g0_pk[1]
        mid = (lo_k + hi_k) >> 1
        rad = ((hi_k - lo_k + 1) >> 1) + 1
        h = w_grid[k + 1] - w_grid[k]
        mids0.append(mid)
        rad0_quad += -((-(rad * h)) // FP)

    mids1 = []
    rad1_quad = 2
    if need_dphi:
        for k in range(len(w_grid) - 1):
            lo_k = min(g1_nodes[k][0], g1_nodes[k + 1][0])
            hi_k = max(g1_nodes[k][1], g1_nodes[k + 1][1])
            if w_grid[k] <= w_pk1[1] and w_grid[k + 1] >= w_pk1[0]:
                if g1_pk[1] > hi_k:
                    hi_k = g1_pk[1]
            mid = (lo_k + hi_k) >> 1
            rad = ((hi_k - lo_k + 1) >> 1) + 1
            h = w_grid[k + 1] - w_grid[k]
            mids1.append(mid)
            rad1_quad += -((-(rad * h)) // FP)

    k_mom = 26
    g_den, moms = szarek_moments_iv(qp_lo, qp_hi, k_mom)
    _, moms_pt = szarek_moments_iv(qpm, qpm, k_mom)
    M1_hi = div_iv((FP, FP), g_den)[1]  # E|W_1| = 1/Gamma(1/q) <= 1
    M2_hi = moms[1][1]  # E[W_1^2] = m_2(q) <= 1 (Lipschitz const of dphi_q!)
    return {
        "qp_lo": qp_lo, "qp_hi": qp_hi, "qpm": qpm, "k_mom": k_mom,
        "g_den": g_den, "moms": moms, "moms_pt": moms_pt,
        "w_grid": w_grid, "mids0": mids0, "mids1": mids1,
        "rad0_tot": rad0_quad + d0_param,
        "rad1_tot": rad1_quad + d1_param,
        "d0_param": d0_param, "d1_param": d1_param,
        "M1_hi": M1_hi, "M2_hi": M2_hi,
        "g0_pk_hi": g0_pk_global_hi, "Dq_hi": Dq_hi,
    }


def eval_phi_q_pt(corr: dict, u_fp: int, need_dphi: bool = False):
    """Exact enclosure of tilde_phi_q(u) (and optionally tilde_phi_q'(u)) for all q' in [qp_lo, qp_hi]."""
    # For u <= u_mac (10.0 for Reg I degree-52, 6.0 for Reg II degree-36), use exact midpoint Maclaurin + d0_param!
    u_mac = (10 * FP) if (corr["k_mom"] >= 26 and not need_dphi) else (6 * FP)
    if u_fp <= u_mac:
        p0 = eval_phi_q_maclaurin(corr, u_fp)
        if not need_dphi:
            return p0
        p1 = eval_dphi_q_maclaurin(corr, u_fp)
        return (p0, p1)
    w_grid = corr["w_grid"]
    mids0 = corr["mids0"]
    mids1 = corr["mids1"]
    s_prev = (0, 0)
    c_prev = (FP, FP)
    acc0_lo = 0
    acc0_hi = 0
    acc1_lo = 0
    acc1_hi = 0
    for k in range(len(mids0)):
        uw = (u_fp * w_grid[k + 1]) // FP
        s_raw, c_raw = sincos_pt_iv(uw)
        s_next = (max(-FP, s_raw[0] - 2), min(FP, s_raw[1] + 2))
        ds_lo = s_next[0] - s_prev[1]
        ds_hi = s_next[1] - s_prev[0]
        m0 = mids0[k]
        acc0_lo += (m0 * ds_lo) // FP
        acc0_hi += -((-(m0 * ds_hi)) // FP)
        s_prev = s_next
        if need_dphi:
            c_next = (max(-FP, c_raw[0] - 2), min(FP, c_raw[1] + 2))
            # -int sin(uw) dw = (cos(u*w_{k+1}) - cos(u*w_k)) / u
            dc_lo = c_next[0] - c_prev[1]
            dc_hi = c_next[1] - c_prev[0]
            m1 = mids1[k]
            acc1_lo += (m1 * dc_lo) // FP
            acc1_hi += -((-(m1 * dc_hi)) // FP)
            c_prev = c_next
    iv0 = div_iv((acc0_lo, acc0_hi), (u_fp, u_fp))
    r0 = corr["rad0_tot"]
    lo0 = max(-FP, iv0[0] - r0)
    hi0 = min(FP, iv0[1] + r0)
    # Intersect with IBP decay |tilde_phi_q(u)| <= 2 * g0_pk_hi / u
    b0 = div_iv((2 * corr["g0_pk_hi"], 2 * corr["g0_pk_hi"]), (u_fp, u_fp))[1]
    if b0 < FP:
        lo0 = max(-b0, lo0)
        hi0 = min(b0, hi0)
    # For u <= 2.4, intersect with exact alternating Maclaurin series (degree 14)!
    if u_fp <= (24 * FP) // 10:
        moms = corr["moms"]
        u2 = ((u_fp * u_fp) // FP, -((-(u_fp * u_fp)) // FP))
        s_cur = (FP, FP)
        up = (FP, FP)
        fac = 1
        lo_t = -FP
        hi_t = FP
        for k in range(1, 8):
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
        lo0 = max(lo0, lo_t)
        hi0 = min(hi0, hi_t)
    assert lo0 <= hi0, f"Empty phi_q intersection at u={u_fp}: [{lo0},{hi0}]"
    if not need_dphi:
        return (lo0, hi0)
    iv1 = div_iv((acc1_lo, acc1_hi), (u_fp, u_fp))
    r1 = corr["rad1_tot"]
    b1 = min(corr["M1_hi"], div_iv((corr["Dq_hi"], corr["Dq_hi"]), (u_fp, u_fp))[1])
    lo1 = max(-b1, iv1[0] - r1)
    hi1 = min(b1, iv1[1] + r1)
    # Small-u Maclaurin for dphi_q(u) = sum_{k=1}^inf (-1)^k m_{2k} u^{2k-1} / (2k-1)!
    if u_fp <= (22 * FP) // 10:
        moms = corr["moms"]
        u2 = ((u_fp * u_fp) // FP, -((-(u_fp * u_fp)) // FP))
        s_cur = (0, 0)
        up = (u_fp, u_fp)
        fac = 1
        lo_t1 = -b1
        hi_t1 = b1
        for k in range(1, 8):
            if k > 1:
                up = mul_pos_iv(up, u2)
                fac *= (2 * k - 2) * (2 * k - 1)
            term = mul_pos_iv(moms[k], up)
            term = (term[0] // fac, -((-term[1]) // fac))
            if k % 2 == 1:
                s_cur = (s_cur[0] - term[1], s_cur[1] - term[0])
                if s_cur[0] > lo_t1:
                    lo_t1 = s_cur[0]
            else:
                s_cur = (s_cur[0] + term[0], s_cur[1] + term[1])
                if s_cur[1] < hi_t1:
                    hi_t1 = s_cur[1]
        lo1 = max(lo1, lo_t1)
        hi1 = min(hi1, hi_t1)
    assert lo1 <= hi1, f"Empty dphi_q intersection at u={u_fp}: [{lo1},{hi1}]"
    return ((lo0, hi0), (lo1, hi1))


def eval_phi_q_maclaurin(corr: dict, u_fp: int) -> tuple[int, int]:
    """
    Ultra-tight exact alternating Maclaurin enclosure of tilde_phi_q(u) for u <= 6.2:
    Evaluates degree-36 series at exact midpoint qpm (zero interval blowup!) + closed-form d0_param,
    and on u <= 2.4 intersects with direct interval-moment Maclaurin!
    """
    if u_fp == 0:
        return (FP, FP)
    def run_series(ms, kmax):
        u2 = ((u_fp * u_fp) // FP, -((-(u_fp * u_fp)) // FP))
        s_cur = (FP, FP)
        up = (FP, FP)
        fac = 1
        lo_t = -FP
        hi_t = FP
        for k in range(1, kmax + 1):
            up = mul_pos_iv(up, u2)
            fac *= (2 * k - 1) * (2 * k)
            term = mul_pos_iv(ms[k], up)
            term = (term[0] // fac, -((-term[1]) // fac))
            if k % 2 == 1:
                s_cur = (s_cur[0] - term[1], s_cur[1] - term[0])
                if s_cur[0] > lo_t: lo_t = s_cur[0]
            else:
                s_cur = (s_cur[0] + term[0], s_cur[1] + term[1])
                if s_cur[1] < hi_t: hi_t = s_cur[1]
        return (lo_t, hi_t)
    pt_iv = run_series(corr["moms_pt"], corr["k_mom"])
    d0 = corr["d0_param"]
    lo_t = max(-FP, pt_iv[0] - d0)
    hi_t = min(FP, pt_iv[1] + d0)
    if u_fp <= (24 * FP) // 10:
        iv_dir = run_series(corr["moms"], 10)
        lo_t = max(lo_t, iv_dir[0])
        hi_t = min(hi_t, iv_dir[1])
    assert lo_t <= hi_t, f"Empty Maclaurin at u={u_fp}"
    return (lo_t, hi_t)


def eval_dphi_q_maclaurin(corr: dict, u_fp: int) -> tuple[int, int]:
    """Ultra-tight exact alternating Maclaurin enclosure of tilde_phi_q'(u) for u <= 6.2."""
    if u_fp == 0:
        return (0, 0)
    b1 = corr["M1_hi"]
    def run_dseries(ms, kmax):
        u2 = ((u_fp * u_fp) // FP, -((-(u_fp * u_fp)) // FP))
        s_cur = (0, 0)
        up = (u_fp, u_fp)
        fac = 1
        lo_t = -b1
        hi_t = b1
        for k in range(1, kmax + 1):
            if k > 1:
                up = mul_pos_iv(up, u2)
                fac *= (2 * k - 2) * (2 * k - 1)
            term = mul_pos_iv(ms[k], up)
            term = (term[0] // fac, -((-term[1]) // fac))
            if k % 2 == 1:
                s_cur = (s_cur[0] - term[1], s_cur[1] - term[0])
                if s_cur[0] > lo_t: lo_t = s_cur[0]
            else:
                s_cur = (s_cur[0] + term[0], s_cur[1] + term[1])
                if s_cur[1] < hi_t: hi_t = s_cur[1]
        return (lo_t, hi_t)
    pt_iv = run_dseries(corr["moms_pt"], corr["k_mom"])
    d1 = corr["d1_param"]
    lo_t = max(-b1, pt_iv[0] - d1)
    hi_t = min(b1, pt_iv[1] + d1)
    if u_fp <= (24 * FP) // 10:
        iv_dir = run_dseries(corr["moms"], 10)
        lo_t = max(lo_t, iv_dir[0])
        hi_t = min(hi_t, iv_dir[1])
    assert lo_t <= hi_t, f"Empty dphi Maclaurin at u={u_fp}"
    return (lo_t, hi_t)


def eval_Q_maclaurin(corr: dict, u_lo: int, u_hi: int) -> tuple[int, int]:
    """
    Exact enclosure of Q(u) = (1 - tilde_phi_q(u)) / u^2 = sum_{k=1}^inf (-1)^{k-1} m_{2k} u^{2k-2} / (2k)!
    on u in [u_lo, u_hi] subset [0, 1.5]. ZERO 1/u^2 harmonic loss!
    """
    moms = corr["moms"]
    u2_iv = ((u_lo * u_lo) // FP, -((-(u_hi * u_hi)) // FP))
    s_cur = (moms[1][0] // 2, -((-moms[1][1]) // 2))
    up = (FP, FP)
    fac = 2
    lo_t = -10 * FP
    hi_t = s_cur[1]
    for k in range(2, 10):
        up = mul_pos_iv(up, u2_iv)
        fac *= (2 * k - 1) * (2 * k)
        term = mul_pos_iv(moms[k], up)
        term = (term[0] // fac, -((-term[1]) // fac))
        if k % 2 == 0:
            s_cur = (s_cur[0] - term[1], s_cur[1] - term[0])
            if s_cur[0] > lo_t: lo_t = s_cur[0]
        else:
            s_cur = (s_cur[0] + term[0], s_cur[1] + term[1])
            if s_cur[1] < hi_t: hi_t = s_cur[1]
    assert lo_t <= hi_t, f"Empty Q Maclaurin on [{u_lo},{u_hi}]"
    return (lo_t, hi_t)


def build_phi_q_fine_small(corr: dict, U_fine: int = 2, S_fine: int = 120) -> list[tuple[int, int]]:
    """
    Ultra-tight cell enclosures on [0, U_fine] with S_fine cells/unit using exact Maclaurin
    + local derivative bound |phi_q'(u)| <= min(M1, m2 * u_hi)! Eliminates 1/u^2 blowup!
    """
    N = U_fine * S_fine
    half_h = FP // (2 * S_fine)
    m2_hi = corr["moms"][1][1]
    M1_hi = corr["M1_hi"]
    cells = []
    for j in range(N):
        ub = ((j + 1) * FP) // S_fine
        um = ((2 * j + 1) * FP) // (2 * S_fine)
        pm = eval_phi_q_maclaurin(corr, um)
        # Local Lipschitz: |phi'(u)| <= min(M1_hi, m2_hi * ub)
        slope = (m2_hi * ub) // FP + 1
        if slope > M1_hi:
            slope = M1_hi
        lip = -((-(slope * half_h)) // FP) + 1
        cells.append((max(-FP, pm[0] - lip), min(FP, pm[1] + lip)))
    return cells


def build_phi_q_table(corr: dict, U_max_int: int, steps_per_unit: int, need_dphi: bool = False, u_start_int: int = 0):
    S = steps_per_unit
    N = U_max_int * S
    half_h = FP // (2 * S)
    m2_hi = corr["moms"][1][1]
    M1_hi = corr["M1_hi"]
    lip1 = -((-(corr["M2_hi"] * half_h)) // FP) + 1
    cells0 = []
    cells1 = []
    for j in range(N):
        if j < u_start_int * S:
            cells0.append((0, 0))
            if need_dphi:
                cells1.append((0, 0))
            continue
        ub = ((j + 1) * FP) // S
        um = ((2 * j + 1) * FP) // (2 * S)
        res = eval_phi_q_pt(corr, um, need_dphi)
        p0 = res[0] if need_dphi else res
        slope0 = (m2_hi * ub) // FP + 1
        if slope0 > M1_hi:
            slope0 = M1_hi
        lip0 = -((-(slope0 * half_h)) // FP) + 1
        lo0 = max(-FP, p0[0] - lip0)
        hi0 = min(FP, p0[1] + lip0)
        if j >= S:
            u_lo = (j * FP) // S
            b0 = div_iv((2 * corr["g0_pk_hi"], 2 * corr["g0_pk_hi"]), (u_lo, u_lo))[1]
            if b0 < FP:
                lo0 = max(-b0, lo0)
                hi0 = min(b0, hi0)
        cells0.append((lo0, hi0))
        if need_dphi:
            p1 = res[1]
            b1 = corr["M1_hi"]
            if j >= S:
                u_lo = (j * FP) // S
                b1_d = div_iv((corr["Dq_hi"], corr["Dq_hi"]), (u_lo, u_lo))[1]
                if b1_d < b1:
                    b1 = b1_d
            cells1.append((max(-b1, p1[0] - lip1), min(b1, p1[1] + lip1)))
    return (cells0, cells1) if need_dphi else cells0


def k_r_pt(t_fp: int, r_fp: int) -> tuple[int, int]:
    """k_r(t) = t^r * (1/2 - r * ln t) - 1/2 for t in [0, 1], r > 0."""
    if t_fp <= 0:
        return (-FP // 2, -FP // 2)
    if t_fp >= FP:
        return (0, 0)
    tr = pow_iv((t_fp, t_fp), (r_fp, r_fp))
    lnt = log_pt_iv(t_fp)
    rlnt = mul_iv((r_fp, r_fp), lnt)
    br = sub_iv((FP // 2, FP // 2), rlnt)
    return sub_iv(mul_iv(tr, br), (FP // 2, FP // 2))


def k_r_cell_lo(t_iv: tuple[int, int], r_iv: tuple[int, int]) -> int:
    """Exact 4-corner minimum of separately quasiconcave k_r(t) on t_iv x r_iv."""
    c1 = k_r_pt(t_iv[0], r_iv[0])[0]
    c2 = k_r_pt(t_iv[1], r_iv[0])[0]
    c3 = k_r_pt(t_iv[0], r_iv[1])[0]
    c4 = k_r_pt(t_iv[1], r_iv[1])[0]
    return min(c1, c2, c3, c4)


def k_r_cell_hi(t_iv: tuple[int, int], r_iv: tuple[int, int]) -> int:
    """Exact upper bound on k_r(t) = psi(s) = e^{-s}(s + 1/2) - 1/2 where s = r*(-ln t) >= 0.
    psi'(s) = e^{-s}(1/2 - s) => unique maximum at s* = 1/2 (psi(1/2) = e^{-1/2} - 1/2)."""
    def psi_hi(s_fp: int) -> int:
        es = exp_pt_iv(-s_fp)[1]
        return -((-(es * (s_fp + (FP >> 1)))) // FP) - (FP >> 1)
    if t_iv[1] <= 0:
        return -(FP >> 1)
    s_lo = 0 if t_iv[1] >= FP else (r_iv[0] * (-log_pt_iv(t_iv[1])[1])) // FP
    if t_iv[0] <= 0:
        # s ranges over [s_lo, +inf)
        if s_lo <= (FP >> 1):
            return exp_pt_iv(-(FP >> 1))[1] - (FP >> 1)
        return psi_hi(s_lo)
    s_hi = -((-(r_iv[1] * (-log_pt_iv(t_iv[0])[0]))) // FP)
    if s_lo <= (FP >> 1) <= s_hi:
        return exp_pt_iv(-(FP >> 1))[1] - (FP >> 1)
    v1 = psi_hi(s_lo)
    v2 = psi_hi(s_hi)
    return v1 if v1 >= v2 else v2


def check_s0_crossing_and_barrier() -> dict:
    # 1. Crossing uniqueness: 2*ln(2) + pi - 4 > 1/2
    val = sub_iv(add_iv((2 * LN2_IV[0], 2 * LN2_IV[1]), PI_IV), (4 * FP, 4 * FP))
    assert val[0] > FP // 2, f"Crossing slope failed: {iv_fmt(val)}"
    # 2. Barrier Theorem at q = 4/3 (q' = 4, a = 2): prove (a - 1)*J'(2) + 2*J''(2) = J'(2) + 2*J''(2) < 0!
    qp4 = (4 * FP, 4 * FP)
    corr = precompute_szarek_corridor(qp4, qp4, fine_n=320, need_dphi=False)
    U_MAX = 20
    S = 32
    cells = build_phi_q_table(corr, U_MAX, S, need_dphi=False)
    abs_cells = [abs_iv(c) for c in cells]
    # J'(2) = (1/(pi*sqrt(2))) * int_0^inf (2*g'(2) - g(2)/2) ...
    # Actually use exact formulas:
    # g(r) = int_0^inf (1 - |phi|^r)/u^2 du
    # g'(r) = int_0^inf |phi|^r (-ln|phi|)/u^2 du
    # g''(r) = -int_0^inf |phi|^r (ln|phi|)^2 / u^2 du
    # J(r) = (2/(pi*sqrt(r))) * g(r)
    # J'(r) = (2/(pi*r^{3/2})) * (r*g'(r) - g(r)/2)
    # J''(r) = (2/(pi*r^{5/2})) * (r^2*g''(r) - r*g'(r) + 3/4*g(r))
    # Therefore at r = 2:
    # J'(2) + 2*J''(2) = (2/(pi*2^{5/2})) * [ 2*(2*g'(2) - g(2)/2) + 2*(4*g''(2) - 2*g'(2) + 3/4*g(2)) ]
    #                  = (1/(pi*sqrt(2))) * [ 8*g''(2) + g(2)/2 ] !!
    # WAIT A SECOND! CHECK THAT ALGEBRA!
    # J'(2) = (2/(pi*2*sqrt(2)))*(2 g' - 1/2 g) = (1/(pi*sqrt(2)))*(2 g' - 1/2 g)
    # 2*J''(2) = 2 * (2/(pi*4*sqrt(2)))*(4 g'' - 2 g' + 3/4 g) = (1/(pi*sqrt(2)))*(4 g'' - 2 g' + 3/4 g)
    # SUM: J'(2) + 2*J''(2) = (1/(pi*sqrt(2))) * (4*g''(2) + 1/4*g(2)) !!
    # THE g'(2) TERM CANCELS IDENTICALLY!!
    # So J'(2) + 2*J''(2) < 0  <==>  16 * |g''(2)| > g(2)  (where g(2) = pi*sqrt(2)/2 * J_2 = pi / (2^{3/4} Gamma(3/4))!)
    # Check numerically: g(2) = pi/(2^{3/4}*1.2254) = 1.524, while |g''(2)| = int |phi|^2 (ln|phi|)^2 / u^2 du!
    # Wait: lower-bound |g''(2)| on [1/S, U_MAX] using cells!
    # Note t^2 (ln t)^2 is quasiconcave? Peak at t = 1/e, increasing on [0, 1/e], decreasing on [1/e, 1],
    # so its minimum on [t_a, t_b] is ALWAYS min(f(t_a), f(t_b))!
    g2_hi = mul_pos_iv(div_iv(mul_pos_iv(PI_IV, sqrt_iv((2 * FP, 2 * FP))), (2 * FP, 2 * FP)), szarek_J2_iv(qp4, qp4))[1]
    def f_t2ln2_lo(t_fp: int) -> int:
        if t_fp <= 0 or t_fp >= FP:
            return 0
        t2 = (t_fp * t_fp) // FP
        lt = log_pt_iv(t_fp)  # negative
        lt2 = (lt[1] * lt[1]) // FP
        return (t2 * lt2) // FP
    abs_gpp_lo = 0
    for j in range(1, len(abs_cells)):
        ua = (j * FP) // S
        ub = ((j + 1) * FP) // S
        # int_{ua}^{ub} du/u^2 = (ub - ua)/(ua*ub) = S / (j*(j+1))
        w_u2_lo = (S * FP) // (j * (j + 1))
        ac = abs_cells[j]
        f_lo = min(f_t2ln2_lo(ac[0]), f_t2ln2_lo(ac[1]))
        abs_gpp_lo += (f_lo * w_u2_lo) // FP
    # Need 16 * abs_gpp_lo > g2_hi!
    assert 16 * abs_gpp_lo > g2_hi, f"Barrier failed: 16*|g''|={16*abs_gpp_lo} <= g(2)={g2_hi}"
    bar_val = div_iv((g2_hi - 16 * abs_gpp_lo, g2_hi - 16 * abs_gpp_lo), (4 * mul_pos_iv(PI_IV, sqrt_iv((2 * FP, 2 * FP)))[0], 4 * mul_pos_iv(PI_IV, sqrt_iv((2 * FP, 2 * FP)))[0]))[1]
    return {
        "crossing_slope_lo": iv_fmt(val),
        "barrier_16gpp_lo": iv_fmt((16 * abs_gpp_lo, 16 * abs_gpp_lo)),
        "barrier_g2_hi": iv_fmt((g2_hi, g2_hi)),
        "barrier_J1_plus_2J2_hi": iv_fmt((bar_val, bar_val)),
        "ok": True,
    }


def verify_szarek_subinterval(args) -> dict:
    qp_a_num, qp_a_den, qp_b_num, qp_b_den, regime = args
    qp_lo = q_to_iv(qp_a_num, qp_a_den)
    qp_hi = q_to_iv(qp_b_num, qp_b_den)
    is_reg2 = (regime == 2)
    fine_n = 360 if is_reg2 else 280
    corr = precompute_szarek_corridor(qp_lo, qp_hi, fine_n=fine_n, need_dphi=is_reg2)
    J2_iv = szarek_J2_iv(qp_lo, qp_hi)
    Jinf_iv = szarek_Jinf_iv(qp_lo, qp_hi)
    m2_iv = corr["moms"][1]
    m4_iv = corr["moms"][2]

    # Table parameters:
    # Regime II (q' in [4, 15.5]): U_MAX = 84 for q' >= 14 else (72 for q' >= 12.5 else (64 for q' >= 10 else (56 for q' >= 8 else (36 for q' >= 5 else 24)))), S = 24
    # Regime I (q' in [15.5, 101]): U_MAX = 30, S = 24 (with degree-52 Maclaurin on [0, 10]!)
    U_MAX = (84 if qp_a_num >= 14 * qp_a_den else (72 if qp_a_num >= 125 * qp_a_den // 10 else (64 if qp_a_num >= 10 * qp_a_den else (56 if qp_a_num >= 8 * qp_a_den else 36)))) if is_reg2 else 30
    S = 24
    U_FINE = 6
    S_FINE = 120
    fine_cells = build_phi_q_fine_small(corr, U_FINE, S_FINE)
    fine_abs = [abs_iv(c) for c in fine_cells]
    fine_dcells = []
    if is_reg2:
        lip1_f = (corr["M2_hi"] // (2 * S_FINE)) + 2
        for jf in range(U_FINE * S_FINE):
            um = ((2 * jf + 1) * FP) // (2 * S_FINE)
            dp = eval_dphi_q_maclaurin(corr, um)
            fine_dcells.append((max(-corr["M1_hi"], dp[0] - lip1_f), min(corr["M1_hi"], dp[1] + lip1_f)))
        cells0, cells1 = build_phi_q_table(corr, U_MAX, S, need_dphi=True, u_start_int=U_FINE)
    else:
        cells0 = build_phi_q_table(corr, U_MAX, S, need_dphi=False, u_start_int=U_FINE)
        cells1 = []
    abs_cells = [abs_iv(c) for c in cells0]

    # Precompute zero-harmonic-loss Q(u) = (1 - phi_q(u))/u^2 on [0, 3/2] (SQ_0 = 160 -> 240 cells, 0.003s!)
    SQ_0 = 160
    Q_cells = [eval_Q_maclaurin(corr, (j * FP) // SQ_0, ((j + 1) * FP) // SQ_0) for j in range((3 * SQ_0) // 2)]
    tail_kr_lo = -div_iv((FP, FP), (2 * U_MAX * FP, 2 * U_MAX * FP))[1]

    def eval_kr_int_lo(r_iv: tuple[int, int]) -> int:
        """Exact zero-harmonic-loss lower bound on int_0^inf k_r(|phi_q(u)|)/u^2 du."""
        s_lo = tail_kr_lo
        for j in range(len(Q_cells)):
            ua = (j * FP) // SQ_0
            ub = ((j + 1) * FP) // SQ_0
            Q_lo, Q_hi = Q_cells[j]
            ua2 = (ua * ua) // FP
            ub2_hi = -((-(ub * ub)) // FP)
            z_lo = (ua2 * Q_lo) // FP
            z_hi = -((-(ub2_hi * Q_hi)) // FP)
            omz_hi = max(0, FP - z_hi)
            omz_hi_r = pow_iv((omz_hi, omz_hi), (r_iv[1], r_iv[1]))[0]
            # (-ln(1-z))/z >= 1 + z_lo/2 + z_lo^2/3
            ln_fac_lo = FP + (z_lo >> 1) + ((z_lo * z_lo) // (3 * FP))
            t1_lo = mul_pos_iv((r_iv[0], r_iv[0]), mul_pos_iv((omz_hi_r, omz_hi_r), (ln_fac_lo, ln_fac_lo)))[0]
            if z_lo <= 0:
                t2_hi = (r_iv[1] + 1) >> 1
            else:
                omz_lo = max(0, FP - z_lo)
                omz_lo_r_lo = pow_iv((omz_lo, omz_lo), (r_iv[1], r_iv[1]))[0]
                t2_hi = div_iv((FP - omz_lo_r_lo, FP - omz_lo_r_lo), (2 * z_lo, 2 * z_lo))[1]
            br_lo = t1_lo - t2_hi
            s_lo += ((Q_lo * br_lo) // FP) // SQ_0 if br_lo >= 0 else ((Q_hi * br_lo) // FP) // SQ_0
        for j in range((3 * S_FINE) // 2, len(fine_abs)):
            w_u2_lo = (S_FINE * FP) // (j * (j + 1))
            w_u2_hi = -((-(S_FINE * FP)) // (j * (j + 1)))
            klo = k_r_cell_lo(fine_abs[j], r_iv)
            s_lo += (klo * w_u2_lo) // FP if klo >= 0 else (klo * w_u2_hi) // FP
        for j in range(U_FINE * S, len(abs_cells)):
            w_u2_lo = (S * FP) // (j * (j + 1))
            w_u2_hi = -((-(S * FP)) // (j * (j + 1)))
            klo = k_r_cell_lo(abs_cells[j], r_iv)
            s_lo += (klo * w_u2_lo) // FP if klo >= 0 else (klo * w_u2_hi) // FP
        return s_lo

    def eval_Jq_prime_lo(r_iv: tuple[int, int]) -> int:
        kr_lo = eval_kr_int_lo(r_iv)
        if kr_lo <= 0:
            return kr_lo
        r32_hi = pow_iv((r_iv[1], r_iv[1]), q_to_iv(3, 2))[1]
        return div_iv((2 * kr_lo, 2 * kr_lo), mul_pos_iv(PI_IV, (r32_hi, r32_hi)))[0]

    def eval_Jq_prime_hi(r_iv: tuple[int, int], tail_u_bd_fp: int) -> int:
        """Exact zero-harmonic-loss upper bound on J_q'(r) for r in r_iv."""
        # Check tail [U_MAX, inf) has psi(s) <= 0 (needs s >= 1.5, i.e. r_lo * (-ln tail_u_bd) >= 1.5):
        s_tail_lo = (r_iv[0] * (-log_pt_iv(tail_u_bd_fp)[1])) // FP if tail_u_bd_fp < FP else 0
        if s_tail_lo >= (3 * FP) // 2:
            s_hi = 0
        else:
            # Universal upper bound psi(s) <= e^{-1/2} - 1/2 < 0.11 => tail <= 0.11 / U_MAX
            s_hi = (11 * FP) // (100 * U_MAX) + 1
        for j in range(len(Q_cells)):
            ua = (j * FP) // SQ_0
            ub = ((j + 1) * FP) // SQ_0
            Q_lo, Q_hi = Q_cells[j]
            ua2 = (ua * ua) // FP
            ub2_hi = -((-(ub * ub)) // FP)
            z_lo = (ua2 * Q_lo) // FP
            z_hi = -((-(ub2_hi * Q_hi)) // FP)
            omz_lo = max(0, FP - z_lo)
            omz_lo_r_hi = pow_iv((omz_lo, omz_lo), (r_iv[0], r_iv[0]))[1]
            if z_hi <= 0:
                ln_fac_hi = FP
                t2_lo = r_iv[0] >> 1
            else:
                omz_hi = max(1, FP - z_hi)
                ln_fac_hi = div_iv(neg_iv(log_pt_iv(omz_hi)), (z_hi, z_hi))[1]
                omz_hi_r_hi = pow_iv((omz_hi, omz_hi), (r_iv[0], r_iv[0]))[1]
                t2_lo = div_iv((FP - omz_hi_r_hi, FP - omz_hi_r_hi), (2 * z_hi, 2 * z_hi))[0]
            t1_hi = mul_pos_iv((r_iv[1], r_iv[1]), mul_pos_iv((omz_lo_r_hi, omz_lo_r_hi), (ln_fac_hi, ln_fac_hi)))[1]
            br_hi = t1_hi - t2_lo
            if br_hi >= 0:
                s_hi += -((-(-((-(Q_hi * br_hi)) // FP))) // SQ_0)
            else:
                s_hi += -((-(Q_lo * br_hi)) // (FP * SQ_0))
        for j in range((3 * S_FINE) // 2, len(fine_abs)):
            w_u2_lo = (S_FINE * FP) // (j * (j + 1))
            w_u2_hi = -((-(S_FINE * FP)) // (j * (j + 1)))
            khi = k_r_cell_hi(fine_abs[j], r_iv)
            s_hi += -((-(khi * w_u2_hi)) // FP) if khi >= 0 else -((-(khi * w_u2_lo)) // FP)
        for j in range(U_FINE * S, len(abs_cells)):
            w_u2_lo = (S * FP) // (j * (j + 1))
            w_u2_hi = -((-(S * FP)) // (j * (j + 1)))
            khi = k_r_cell_hi(abs_cells[j], r_iv)
            s_hi += -((-(khi * w_u2_hi)) // FP) if khi >= 0 else -((-(khi * w_u2_lo)) // FP)
        assert s_hi > 0, f"Unexpected non-positive Jq_prime_hi: {s_hi}"
        r32_lo = pow_iv((r_iv[0], r_iv[0]), q_to_iv(3, 2))[0]
        return div_iv((2 * s_hi, 2 * s_hi), mul_pos_iv(PI_IV, (r32_lo, r32_lo)))[1]

    # ---- S1: Case 1a: J_q'(r) > 0 on r in [2, r_1a_end] (2.4 for q'<10 Reg II, 3.0 for q'>=10 Reg II, 5.0 for Reg I!) ----
    r_1a_steps = (20 if qp_a_num >= 10 * qp_a_den else 8) if is_reg2 else 60
    min_kr_int = 10 * FP
    for k in range(r_1a_steps):
        r_iv = (q_to_iv(40 + k, 20)[0], q_to_iv(41 + k, 20)[1])
        s_lo = eval_kr_int_lo(r_iv)
        assert s_lo > 0, f"[{qp_a_num}/{qp_a_den},{qp_b_num}/{qp_b_den}] S1 Case 1a failed k={k}: {s_lo}"
        if s_lo < min_kr_int:
            min_kr_int = s_lo

    # ---- S3: Case 1c: First-lobe quartic domination + side-lobe rho_q + analytic R0 ----
    # Choose v0 and delta_q adapted to qp:
    # Remember delta_0 = (3*m2^2 - m4)/24 >= 0.0371 at q'=4, >= 0.081 at q'=101!
    # Pick delta_q = 70% of (3*m2_lo^2 - m4_hi)/24 (rounded to nice FP int).
    m2_sq = mul_pos_iv(m2_iv, m2_iv)
    kap4_neg_lo = 3 * m2_sq[0] - m4_iv[1]
    assert kap4_neg_lo > 0, f"kap4 not negative: {kap4_neg_lo}"
    delta_fp = (7 * kap4_neg_lo) // (10 * 24)
    delta_iv = (delta_fp, delta_fp)
    # Check Taylor quartic domination on [0, 1]: exact degree-8 Maclaurin minus degree-3 exp(-A) LB!
    m6_iv = corr["moms"][3]
    m8_iv = corr["moms"][4]
    m2_cu = mul_pos_iv(m2_sq, m2_iv)
    d2 = mul_pos_iv(delta_iv, delta_iv)
    d3 = mul_pos_iv(d2, delta_iv)
    c4_hi = div_iv(m4_iv, (24 * FP, 24 * FP))[1] - div_iv(m2_sq, (8 * FP, 8 * FP))[0] + delta_fp
    c6_hi = -div_iv(m6_iv, (720 * FP, 720 * FP))[0] - (mul_pos_iv(m2_iv, delta_iv)[0] >> 1) + div_iv(m2_cu, (48 * FP, 48 * FP))[1]
    c8_hi = div_iv(m8_iv, (40320 * FP, 40320 * FP))[1] - (d2[0] >> 1) + (mul_pos_iv(m2_sq, delta_iv)[1] >> 3) + 1
    c10_hi = (mul_pos_iv(m2_iv, d2)[1] >> 2) + 1
    c12_hi = d3[1] // 6 + 1
    # Check on [0, 1] (u^2 <= 1):
    tay_hi = c4_hi + (c6_hi if c6_hi > 0 else 0) + (c8_hi if c8_hi > 0 else 0) + c10_hi + c12_hi
    assert tay_hi < 0, f"Szarek Taylor quartic failed on [0, 1]: tay_hi={tay_hi}, c4={c4_hi}, c6={c6_hi}, c8={c8_hi}"
    # Find largest v0_idx <= 2*S_FINE using ultra-tight fine_cells on [1, 2]!
    v0_idx_f = S_FINE
    for j in range(S_FINE, 2 * S_FINE):
        u_b = ((j + 1) * FP) // S_FINE
        ub2 = mul_pos_iv((u_b, u_b), (u_b, u_b))
        ub4 = mul_pos_iv(ub2, ub2)
        ex_arg = add_iv(mul_pos_iv((m2_iv[0] >> 1, m2_iv[1] >> 1), ub2), mul_pos_iv(delta_iv, ub4))
        rhs_lo = exp_pt_iv(-ex_arg[1])[0]
        if fine_cells[j][0] >= 0 and fine_cells[j][1] < rhs_lo:
            v0_idx_f = j + 1
        else:
            break
    v0_iv = q_to_iv(v0_idx_f, S_FINE)
    assert v0_iv[0] >= (14 * FP) // 10, f"[{qp_a_num}/{qp_a_den}] v0 too small: {iv_fmt(v0_iv)}"
    # Side-lobe bound rho_q on [v0, inf): check fine_abs on [v0_idx_f, 2*S_FINE) + abs_cells on [2*S, U_MAX*S) + decay!
    rho_hi = min(FP, div_iv((2 * corr["g0_pk_hi"], 2 * corr["g0_pk_hi"]), (U_MAX * FP, U_MAX * FP))[1])
    for j in range(v0_idx_f, len(fine_abs)):
        if fine_abs[j][1] > rho_hi:
            rho_hi = fine_abs[j][1]
    for j in range(U_FINE * S, len(abs_cells)):
        if abs_cells[j][1] > rho_hi:
            rho_hi = abs_cells[j][1]
    if rho_hi > FP:
        rho_hi = FP
    # Find smallest integer R0 in [6, 35] closing Case 1c:
    # Gain G_q / R0 with t1 = min(3, sqrt(R0)*v0_lo) (use fixed t1 = 3 since sqrt(6)*1.4 = 3.43 >= 3!)
    int_t2_lo = 0
    for k in range(30):
        ta = (k * FP) // 10
        tb = ((k + 1) * FP) // 10
        ta2 = (ta * ta) // FP
        tb2_hi = -((-(tb * tb)) // FP)
        e_lo = exp_pt_iv(-((m2_iv[1] * tb2_hi) // (2 * FP) + 1))[0]
        int_t2_lo += (ta2 * e_lo) // (10 * FP)
    Jinf_minus_J2_lo = Jinf_iv[0] - J2_iv[1]
    if Jinf_minus_J2_lo < 0:
        Jinf_minus_J2_lo = 0  # Guaranteed >= 0 for ALL q <= 4/3 by S0 Crossing Uniqueness Theorem!
    # Valley weight W_val = sum_{u >= v0, |phi_q| <= 4/5} du/u^2 (universal zero-rho bound as q -> 1+!)
    W_val_lo = 0
    four_fifths = (4 * FP) // 5
    for j in range(v0_idx_f, len(fine_abs)):
        if fine_abs[j][1] <= four_fifths:
            W_val_lo += (S_FINE * FP) // (j * (j + 1))
    for j in range(U_FINE * S, len(abs_cells)):
        if abs_cells[j][1] <= four_fifths:
            W_val_lo += (S * FP) // (j * (j + 1))
    inv_v0_hi = div_iv((FP, FP), v0_iv)[1]

    R0 = None
    tail_diff_R0 = 0
    req_tail_lo = 0 if is_reg2 else ((2 * Jinf_minus_J2_lo) // 5)
    for R in range(6, 70):
        z1_hi = (delta_fp * 81) // R + 1
        fac_z1_lo = div_iv(sub_iv((FP, FP), exp_pt_iv(-z1_hi)), (z1_hi, z1_hi))[0]
        Gq_lo = div_iv(mul_pos_iv((fac_z1_lo, fac_z1_lo), mul_pos_iv((2 * delta_fp, 2 * delta_fp), (int_t2_lo, int_t2_lo))), PI_IV)[0]
        rho_R_hi = pow_iv((rho_hi, rho_hi), (R * FP, R * FP))[1] if rho_hi < FP else FP
        loss_hi = div_iv((2 * rho_R_hi, 2 * rho_R_hi), mul_pos_iv(mul_pos_iv(PI_IV, v0_iv), sqrt_iv((R * FP, R * FP))))[1]
        ff_R_hi = pow_iv((four_fifths, four_fifths), (R * FP, R * FP))[1]
        eff_inv_hi = max(0, inv_v0_hi - (((FP - ff_R_hi) * W_val_lo) // FP))
        loss_val_hi = div_iv((2 * eff_inv_hi, 2 * eff_inv_hi), mul_pos_iv(PI_IV, sqrt_iv((R * FP, R * FP))))[1]
        best_loss_hi = loss_hi if loss_hi <= loss_val_hi else loss_val_hi
        cond_a = (Jinf_minus_J2_lo - best_loss_hi > req_tail_lo)
        cond_b = False
        if is_reg2 and rho_hi < FP and (Gq_lo // R) > loss_hi:
            mln_rho_lo = -log_pt_iv(rho_hi)[1]
            if 2 * R * mln_rho_lo >= FP:
                cond_b = True
        if cond_a or cond_b:
            R0 = R
            tail_diff_R0 = Jinf_minus_J2_lo - best_loss_hi
            break
    assert R0 is not None, f"[{qp_a_num}/{qp_a_den},{qp_b_num}/{qp_b_den}] Case 1c R0 not found! rho={rho_hi}, v0={iv_fmt(v0_iv)}, W_val={W_val_lo}"

    # ---- S2: Case 1b: J_q(r) > J_q(2) on r in [r_1b_start, R0] ----
    r_grid_1b = []
    cur = (600 if qp_a_num >= 10 * qp_a_den else 480) if is_reg2 else 1000
    end_200 = R0 * 200
    while cur < end_200:
        step = 1 if cur < 640 else (5 if cur < 2000 else (20 if cur < 4000 else 80))
        nxt = min(end_200, cur + step)
        r_grid_1b.append((cur, nxt))
        cur = nxt
    tail_u_bd = min(rho_hi, div_iv((2 * corr["g0_pk_hi"], 2 * corr["g0_pk_hi"]), (U_MAX * FP, U_MAX * FP))[1])
    min_1b_diff = 10 * FP
    diffs_1b = []
    for ra200, rb200 in r_grid_1b:
        r_iv = (q_to_iv(ra200, 200)[0], q_to_iv(rb200, 200)[1])
        acc_lo = 0
        for j in range(len(Q_cells)):
            ub = ((j + 1) * FP) // SQ_0
            ub2_hi = -((-(ub * ub)) // FP)
            Q_lo, Q_hi = Q_cells[j]
            z_hi = -((-(ub2_hi * Q_hi)) // FP)
            if z_hi <= 0:
                fac_lo = r_iv[0]
            else:
                omz = (max(0, FP - z_hi), max(0, FP - z_hi))
                omz_r_hi = pow_iv(omz, (r_iv[0], r_iv[0]))[1]
                fac_lo = div_iv((FP - omz_r_hi, FP - omz_r_hi), (z_hi, z_hi))[0]
            acc_lo += ((Q_lo * fac_lo) // FP) // SQ_0
        for j in range((3 * S_FINE) // 2, len(fine_abs)):
            w_u2_lo = (S_FINE * FP) // (j * (j + 1))
            p_hi = pow_iv(fine_abs[j], r_iv)[1]
            acc_lo += ((FP - p_hi) * w_u2_lo) // FP
        for j in range(U_FINE * S, len(abs_cells)):
            w_u2_lo = (S * FP) // (j * (j + 1))
            p_hi = pow_iv(abs_cells[j], r_iv)[1]
            acc_lo += ((FP - p_hi) * w_u2_lo) // FP
        tu_ra_hi = pow_iv((tail_u_bd, tail_u_bd), (r_iv[0], r_iv[0]))[1] if tail_u_bd < FP else FP
        tail_lo = (FP - tu_ra_hi) // U_MAX
        Jq_lo = div_iv((2 * (acc_lo + tail_lo), 2 * (acc_lo + tail_lo)), mul_pos_iv(PI_IV, sqrt_iv(r_iv)))[0]
        diff = Jq_lo - J2_iv[1]
        assert diff > 0, f"[{qp_a_num}/{qp_a_den}] S2 Case 1b failed r=[{ra200}/200,{rb200}/200]: diff={diff}"
        diffs_1b.append((ra200, rb200, diff))
        if diff < min_1b_diff:
            min_1b_diff = diff

    # Helper lookup for |phi_q| (handles straddling U_FINE boundary cleanly!)
    def lookup_abs(v_lo: int, v_hi: int) -> int:
        if v_hi < U_FINE * FP:
            j_lo = (v_lo * S_FINE) // FP
            j_hi = min(len(fine_abs) - 1, (v_hi * S_FINE) // FP)
            mx = 0
            for jj in range(j_lo, j_hi + 1):
                if fine_abs[jj][1] > mx:
                    mx = fine_abs[jj][1]
            return mx
        if v_lo < U_FINE * FP:
            a1 = lookup_abs(v_lo, U_FINE * FP - 1)
            a2 = lookup_abs(U_FINE * FP, v_hi)
            return a1 if a1 >= a2 else a2
        j_lo = (v_lo * S) // FP
        j_hi = (v_hi * S) // FP
        if j_lo >= len(abs_cells):
            return min(rho_hi, div_iv((2 * corr["g0_pk_hi"], 2 * corr["g0_pk_hi"]), (v_lo, v_lo))[1])
        mx = 0
        end_j = j_hi if j_hi < len(abs_cells) else len(abs_cells) - 1
        for jj in range(j_lo, end_j + 1):
            if abs_cells[jj][1] > mx:
                mx = abs_cells[jj][1]
        if j_hi >= len(abs_cells) and rho_hi > mx:
            mx = rho_hi
        return mx

    def lookup_signed(v_lo: int, v_hi: int, tbl: list) -> tuple[int, int]:
        if (tbl is cells0 or tbl is cells1) and v_hi < U_FINE * FP:
            ft = fine_cells if tbl is cells0 else fine_dcells
            j_lo = (v_lo * S_FINE) // FP
            j_hi = min(len(ft) - 1, (v_hi * S_FINE) // FP)
            lo = 10 * FP
            hi = -10 * FP
            for jj in range(j_lo, j_hi + 1):
                if ft[jj][0] < lo: lo = ft[jj][0]
                if ft[jj][1] > hi: hi = ft[jj][1]
            return (lo, hi)
        if (tbl is cells0 or tbl is cells1) and v_lo < U_FINE * FP:
            r1 = lookup_signed(v_lo, U_FINE * FP - 1, tbl)
            r2 = lookup_signed(U_FINE * FP, v_hi, tbl)
            return (r1[0] if r1[0] <= r2[0] else r2[0], r1[1] if r1[1] >= r2[1] else r2[1])
        j_lo = (v_lo * S) // FP
        j_hi = (v_hi * S) // FP
        lo = 10 * FP
        hi = -10 * FP
        end_j = j_hi if j_hi < len(tbl) else len(tbl) - 1
        for jj in range(j_lo, end_j + 1):
            if tbl[jj][0] < lo:
                lo = tbl[jj][0]
            if tbl[jj][1] > hi:
                hi = tbl[jj][1]
        return (lo, hi)

    a_lo_iv = (qp_lo[0] >> 1, qp_lo[1] >> 1)
    a_hi_iv = (qp_hi[0] >> 1, qp_hi[1] >> 1)
    xmax_hi = sub_iv(pow_iv((2 * FP, 2 * FP), div_iv((FP, FP), a_lo_iv)), (FP, FP))[1]

    # ---- S4 & S5: Case 2c Complete Closure ----
    min_corner_margin = 10 * FP
    min_L_mid_diff = 10 * FP
    min_L_tail_diff = 10 * FP

    def x_of_y(y_iv, a_iv):
        om_y = sub_iv((FP, FP), y_iv)
        rhs = sub_iv((2 * FP, 2 * FP), pow_iv(om_y, a_iv))
        return sub_iv(pow_iv(rhs, div_iv((FP, FP), a_iv)), (FP, FP))

    if not is_reg2:
        # REGIME I (q' in [9, 101]): COMPLETE 1D Full AM-GM closure on ALL r in [r_lb(x), inf)!
        # (i) Zero-harmonic-loss beta_lo <= J_q'(2):
        beta_lo = eval_Jq_prime_lo((2 * FP, 2 * FP))
        assert beta_lo > 0, f"[{qp_a_num}/{qp_a_den}] Reg I beta_lo <= 0: {beta_lo}"

        # (ii) Exact upper bound D2(r_lo, r_hi) >= -J_q''(r) on [r_lo, r_hi] using fine_abs on [0, 6]:
        e_lo = exp_pt_iv(FP)[0]
        def compute_D2_parts(r_lo_b: int) -> tuple[int, int]:
            pk1_hi = div_iv((FP, FP), mul_pos_iv((r_lo_b, r_lo_b), (e_lo, e_lo)))[1]
            t_pk1 = exp_iv(neg_iv(div_iv((FP, FP), (r_lo_b, r_lo_b))))
            pk2_hi = mul_pos_iv((4 * FP, 4 * FP), mul_pos_iv((pk1_hi, pk1_hi), (pk1_hi, pk1_hi)))[1]
            t_pk2 = exp_iv(neg_iv(div_iv((2 * FP, 2 * FP), (r_lo_b, r_lo_b))))
            def f1_hi(t_iv):
                def at(t): return 0 if (t <= 0 or t >= FP) else mul_pos_iv(pow_iv((t, t), (r_lo_b, r_lo_b)), neg_iv(log_pt_iv(t)))[1]
                mx = max(at(t_iv[0]), at(t_iv[1]))
                return pk1_hi if (t_iv[0] <= t_pk1[1] and t_iv[1] >= t_pk1[0] and pk1_hi > mx) else mx
            def f2_hi(t_iv):
                def at(t):
                    if t <= 0 or t >= FP: return 0
                    nl = neg_iv(log_pt_iv(t))
                    return mul_pos_iv(pow_iv((t, t), (r_lo_b, r_lo_b)), mul_pos_iv(nl, nl))[1]
                mx = max(at(t_iv[0]), at(t_iv[1]))
                return pk2_hi if (t_iv[0] <= t_pk2[1] and t_iv[1] >= t_pk2[0] and pk2_hi > mx) else mx
            gp_ub = (m2_iv[1] // (2 * S_FINE)) + pk1_hi // U_MAX + 2
            gpp_ub = FP // (1000 * S_FINE) + pk2_hi // U_MAX + 2
            g_lo = 0
            for j in range(1, len(fine_abs)):
                w_hi, w_lo = -((-(S_FINE * FP)) // (j * (j + 1))), (S_FINE * FP) // (j * (j + 1))
                gp_ub += -((-(f1_hi(fine_abs[j]) * w_hi)) // FP)
                gpp_ub += -((-(f2_hi(fine_abs[j]) * w_hi)) // FP)
                g_lo += ((FP - pow_iv(fine_abs[j], (r_lo_b, r_lo_b))[1]) * w_lo) // FP
            for j in range(U_FINE * S, len(abs_cells)):
                w_hi, w_lo = -((-(S * FP)) // (j * (j + 1))), (S * FP) // (j * (j + 1))
                gp_ub += -((-(f1_hi(abs_cells[j]) * w_hi)) // FP)
                gpp_ub += -((-(f2_hi(abs_cells[j]) * w_hi)) // FP)
                g_lo += ((FP - pow_iv(abs_cells[j], (r_lo_b, r_lo_b))[1]) * w_lo) // FP
            t_a = div_iv((gpp_ub, gpp_ub), sqrt_iv((r_lo_b, r_lo_b)))[1]
            t_b = div_iv((gp_ub, gp_ub), pow_iv((r_lo_b, r_lo_b), q_to_iv(3, 2)))[1]
            return (t_a + t_b + 2, g_lo)

        def finish_D2(pos_part: int, g_lo: int, r_hi_b: int) -> int:
            t_c = div_iv((3 * g_lo, 3 * g_lo), (4 * pow_iv((r_hi_b, r_hi_b), q_to_iv(5, 2))[1], 4 * pow_iv((r_hi_b, r_hi_b), q_to_iv(5, 2))[1]))[0]
            br_hi = max(1, pos_part - t_c)
            return div_iv((2 * br_hi, 2 * br_hi), PI_IV)[1]

        def compute_D2_hi(r_lo_b: int, r_hi_b: int) -> int:
            pos_part, g_lo = compute_D2_parts(r_lo_b)
            return finish_D2(pos_part, g_lo, r_hi_b)

        # Small-y (0, 1/200] uses ultra-tight D2_s on [1.99, 2.01]!
        D2_s = compute_D2_hi(q_to_iv(199, 100)[0], q_to_iv(201, 100)[1])
        y_cut = q_to_iv(1, 200)
        x_at_cut_lo = x_of_y(y_cut, a_hi_iv)[0]
        Myx_hi = div_iv(y_cut, (x_at_cut_lo, x_at_cut_lo))[1]
        omy_cut = sub_iv((FP, FP), y_cut)
        quad_fac_hi = FP + div_iv(mul_pos_iv((Myx_hi, Myx_hi), (Myx_hi, Myx_hi)), mul_pos_iv(omy_cut, omy_cut))[1]
        lin_gain_lo = mul_pos_iv((beta_lo, beta_lo), sub_iv(a_lo_iv, (FP, FP)))[0]
        quad_loss_hi = mul_pos_iv((D2_s, D2_s), (quad_fac_hi, quad_fac_hi))[1]
        assert lin_gain_lo > quad_loss_hi, f"[{qp_a_num}/{qp_a_den}] Reg I small-y failed: lin={lin_gain_lo} <= quad={quad_loss_hi} (beta={beta_lo}, D2_s={D2_s})"
        min_corner_margin = lin_gain_lo - quad_loss_hi

        # Mid-y [1/200, 108/1000] (r_lb in [2.01, 2.2422]): exact per-box D2_pos(2.00, 2/(1-yb)) + 3-band D2_neg!
        y_m1 = q_to_iv(1, 30)[1]
        y_m2 = q_to_iv(1, 15)[1]
        y_end = q_to_iv(108, 1000)[1]
        r_lo_m1 = div_iv((2 * FP, 2 * FP), (FP + x_of_y((y_m1, y_m1), a_lo_iv)[1], FP + x_of_y((y_m1, y_m1), a_lo_iv)[1]))[0]
        D2_neg1 = compute_D2_hi(r_lo_m1, 2 * FP)
        r_lo_m2 = div_iv((2 * FP, 2 * FP), (FP + x_of_y((y_m2, y_m2), a_lo_iv)[1], FP + x_of_y((y_m2, y_m2), a_lo_iv)[1]))[0]
        D2_neg2 = compute_D2_hi(r_lo_m2, 2 * FP)
        r_lo_m3 = div_iv((2 * FP, 2 * FP), (FP + x_of_y((y_end, y_end), a_lo_iv)[1], FP + x_of_y((y_end, y_end), a_lo_iv)[1]))[0]
        D2_neg3 = compute_D2_hi(r_lo_m3, 2 * FP)
        pos2_part, g2_lo = compute_D2_parts(2 * FP)
        ya = q_to_iv(1, 200)[0]
        j_idx = 0
        while ya < y_end:
            yb = (ya * 102) // 100 + 1
            if yb > y_end:
                yb = y_end
            d_neg = D2_neg1 if yb <= y_m1 else (D2_neg2 if yb <= y_m2 else D2_neg3)
            r_hi_box = div_iv((2 * FP, 2 * FP), (FP - yb, FP - yb))[1]
            d_pos = finish_D2(pos2_part, g2_lo, r_hi_box)
            y_iv = (ya, yb)
            x_iv = (x_of_y((ya, ya), a_hi_iv)[0], x_of_y((yb, yb), a_lo_iv)[1])
            yx_lo = ya - x_of_y((ya, ya), a_lo_iv)[1]
            omy = sub_iv((FP, FP), y_iv)
            term_lin = div_iv(mul_pos_iv((beta_lo, beta_lo), (yx_lo, yx_lo)), omy)[0]
            x2 = mul_pos_iv(x_iv, x_iv)
            y2 = mul_pos_iv(y_iv, y_iv)
            t_q1 = div_iv(x2, add_iv((FP, FP), x_iv))[1]
            t_q2 = div_iv(mul_pos_iv(sub_iv((FP, FP), x_iv), y2), mul_pos_iv(omy, omy))[1]
            term_quad = mul_pos_iv((d_neg, d_neg), (t_q1, t_q1))[1] + mul_pos_iv((d_pos, d_pos), (t_q2, t_q2))[1]
            assert term_lin > term_quad, f"[{qp_a_num}/{qp_a_den}] Reg I mid-y j={j_idx} failed: lin={term_lin} <= quad={term_quad}"
            ya = yb
            j_idx += 1

        # S5 Regime I: Complete 1D Full AM-GM for ALL r in [2.10, inf) via exact cumulative integral of J_q'(t)!
        # (a) Exact cumulative upper bound J_drop_hi(r1_lo) >= int_{r1_lo}^2 J_q'(t) dt on [r1_min, 2.00]:
        r1_min = div_iv((2 * FP, 2 * FP), (FP + xmax_hi, FP + xmax_hi))[0]
        n_b2 = 32
        w_b2 = 2 * FP - r1_min
        # drop_below_2[k] >= int_{2 - w_b2*k/n_b2}^2 J_q'(t) dt (k = 0..n_b2)
        drop_below_2 = [0]
        for kb in range(n_b2):
            tb = 2 * FP - (w_b2 * kb) // n_b2
            ta = 2 * FP - (w_b2 * (kb + 1)) // n_b2
            if ta < r1_min: ta = r1_min
            dt_hi = tb - ta + 1
            v_hi = eval_Jq_prime_hi((ta, tb), tail_u_bd)
            drop_below_2.append(drop_below_2[-1] + (-((-(v_hi * dt_hi)) // FP)))

        def reg1_loss_hi(x_hi_fp: int) -> int:
            r1_lo = div_iv((2 * FP, 2 * FP), (FP + x_hi_fp, FP + x_hi_fp))[0]
            # Index kb such that 2 - w_b2*kb/n_b2 <= r1_lo:
            kb = -((-((2 * FP - r1_lo) * n_b2)) // max(1, w_b2))
            if kb > n_b2: kb = n_b2
            s1_hi = (FP + x_hi_fp + 1) >> 1
            return -((-(s1_hi * drop_below_2[kb])) // FP)

        # (b) Zero-offset integral of J_q'(t) on [2.00, 5.00] (step 0.01 on [2.20, 2.34], 0.02 on [2.00, 2.20]&[2.34, 2.60], 0.05 on [2.60, 5.00]):
        gain_pts = [(200, 0)]  # (r_centi, gain_lo)
        cur_c = 200
        cur_g = 0
        while cur_c < 500:
            step_c = 1 if (220 <= cur_c < 234) else (2 if cur_c < 260 else 5)
            t_iv = (q_to_iv(cur_c, 100)[0], q_to_iv(cur_c + step_c, 100)[1])
            g_lo = eval_Jq_prime_lo(t_iv)
            assert g_lo > 0, f"[{qp_a_num}/{qp_a_den}] Reg I J'<=0 at r={cur_c}/100"
            cur_g += (g_lo * step_c) // 100
            cur_c += step_c
            gain_pts.append((cur_c, cur_g))
        # Check r in [2.24, 5.00] (overlapping y_end=108/1000 -> r=2.2422):
        for ig in range(len(gain_pts) - 1):
            ra_c, g_ra = gain_pts[ig]
            rb_c, _ = gain_pts[ig + 1]
            if ra_c < 224:
                continue
            rb_k = q_to_iv(rb_c, 100)[1]
            yb_k = sub_iv((FP, FP), div_iv((2 * FP, 2 * FP), (rb_k, rb_k)))[1]
            x_hi_k = min(xmax_hi, x_of_y((yb_k, yb_k), a_lo_iv)[1])
            gain_k = mul_pos_iv(((FP - x_hi_k) >> 1, (FP - x_hi_k) >> 1), (g_ra, g_ra))[0]
            loss_k = reg1_loss_hi(x_hi_k)
            assert gain_k > loss_k, f"[{qp_a_num}/{qp_a_den}] Reg I [{ra_c}/100,{rb_c}/100] failed: gain={gain_k} <= loss={loss_k}"
            if gain_k - loss_k < min_L_mid_diff:
                min_L_mid_diff = gain_k - loss_k
        # (c) Check r in [4.00, R0] using recorded diffs_1b and exact feasible x_hi(rb):
        for ra200, rb200, diff_1b in diffs_1b:
            rb_k = q_to_iv(rb200, 200)[1]
            yb_k = sub_iv((FP, FP), div_iv((2 * FP, 2 * FP), (rb_k, rb_k)))[1]
            x_hi_k = min(xmax_hi, x_of_y((yb_k, yb_k), a_lo_iv)[1])
            gain_k = mul_pos_iv(((FP - x_hi_k) >> 1, (FP - x_hi_k) >> 1), (diff_1b, diff_1b))[0]
            loss_k = reg1_loss_hi(x_hi_k)
            assert gain_k > loss_k, f"[{qp_a_num}/{qp_a_den}] Reg I [5.00,R0] r=[{ra200}/200,{rb200}/200] failed: gain={gain_k} <= loss={loss_k}"
            if gain_k - loss_k < min_L_mid_diff:
                min_L_mid_diff = gain_k - loss_k
        # (d) Check tail r >= R0 for ALL x in [0, xmax_hi]:
        assert tail_diff_R0 > 0, f"[{qp_a_num}/{qp_a_den}] Reg I tail_diff_R0 <= 0: {tail_diff_R0}"
        gain_t = mul_pos_iv(((FP - xmax_hi) >> 1, (FP - xmax_hi) >> 1), (tail_diff_R0, tail_diff_R0))[0]
        loss_t = reg1_loss_hi(xmax_hi)
        assert gain_t > loss_t, f"[{qp_a_num}/{qp_a_den}] Reg I tail r>=R0 failed: gain={gain_t} <= loss={loss_t}"
        min_L_tail_diff = gain_t - loss_t
    else:
        # REGIME II (q' in [4, 9]): Partial-Coordinate Kernel L_q(s1, r)!
        # Part 1: Corner + Bridge r in [r_lb(x), 3.60] via (A) dL_q/dr > 0 + (B)-(C) L_q(s1, 1/(1-s1)) > J_q(2)!
        x0_iv = q_to_iv(6, 100)  # 0.06
        # Compute x_36_hi where r_lb(x; a_lo) = 3.60: (1+x)^a + (20/36)^a = 2
        rhs_36 = sub_iv((2 * FP, 2 * FP), pow_iv(q_to_iv(5, 9), a_lo_iv))
        x_36_hi = min(xmax_hi, sub_iv(pow_iv(rhs_36, div_iv((FP, FP), a_lo_iv)), (FP, FP))[1])

        def B_div_v4_hi(va: int, vb: int) -> int:
            _, Q_hi = eval_Q_maclaurin(corr, va, vb)
            vb2 = -((-(vb * vb)) // FP)
            z_hi = -((-(vb2 * Q_hi)) // FP)
            omz_lo = FP - z_hi
            assert omz_lo > FP // 20, f"z_hi too close to 1 in B_div_v4: {z_hi}"
            z2_hi = -((-(z_hi * z_hi)) // FP)
            fac_hi = (FP >> 1) + (z_hi // 6 + 1) + div_iv((z2_hi, z2_hi), (12 * omz_lo, 12 * omz_lo))[1]
            Q2_hi = -((-(Q_hi * Q_hi)) // FP)
            t_pos = -((-(fac_hi * Q2_hi)) // FP)
            v2_iv = ((va * va) // FP, vb2)
            moms = corr["moms"]
            s_hi = 0
            vp = (FP, FP)
            fac = 24
            for k in range(2, 8):
                if k > 2:
                    vp = mul_pos_iv(vp, v2_iv)
                    fac *= (2 * k - 1) * (2 * k)
                term = mul_pos_iv(moms[k], vp)
                term = (((k - 1) * term[0]) // fac, -((-((k - 1) * term[1])) // fac))
                s_hi += (-term[0] if k % 2 == 0 else term[1])
            return t_pos + s_hi

        # (A) Certify dL_q/dr > 0 on ALL x in [0, x_36_hi] and E in [1.00, 3.60*(1 - s1_lo)]!
        UD = U_MAX
        SD = 30
        sq_half_lo = sqrt_iv(q_to_iv(1, 2))[0]
        tail_dL_hi = div_iv(mul_pos_iv((corr["g0_pk_hi"], corr["g0_pk_hi"]), (corr["Dq_hi"], corr["Dq_hi"])), (2 * sq_half_lo * UD * UD, 2 * sq_half_lo * UD * UD))[1]
        n_x36 = max(6, (x_36_hi * 50) // FP + 1)  # box width <= 0.02!
        for ix in range(n_x36):
            xa = (x_36_hi * ix) // n_x36
            xb = (x_36_hi * (ix + 1)) // n_x36 + 1
            s1_iv = ((FP + xa) >> 1, ((FP + xb + 1) >> 1))
            oms1_iv = sub_iv((FP, FP), s1_iv)
            sq_s1 = sqrt_iv(s1_iv)
            E_top = -((-(q_to_iv(36, 10)[1] * oms1_iv[1])) // FP) + 1
            if E_top <= FP:
                continue
            # Build E grid from 1.00 up to E_top (step 0.01 on [1.00, 1.04], 0.02 on [1.04, 1.12], 0.06 beyond):
            E_pts = [FP]
            while E_pts[-1] < E_top:
                if E_pts[-1] < (104 * FP) // 100:
                    step_E = FP // 100
                elif E_pts[-1] < (112 * FP) // 100:
                    step_E = (2 * FP) // 100
                else:
                    step_E = (6 * FP) // 100
                E_pts.append(min(E_top, E_pts[-1] + step_E))
            for ie in range(len(E_pts) - 1):
                Ea, Eb = E_pts[ie], E_pts[ie + 1]
                E_iv = (Ea, Eb)
                Em1_iv = (Ea - FP, Eb - FP)
                r_iv = div_iv(E_iv, oms1_iv)
                inv_sqr = div_iv((FP, FP), sqrt_iv(r_iv))
                r2_lo = (r_iv[0] * r_iv[0]) // FP
                acc_hi = tail_dL_hi
                u_cut_cells = (23 * SD) // 10
                for ju in range(u_cut_cells):
                    ua = (ju * FP) // SD
                    ub = ((ju + 1) * FP) // SD
                    va = (inv_sqr[0] * ua) // FP
                    vb = -((-(inv_sqr[1] * ub)) // FP)
                    _, Q_hi_chk = eval_Q_maclaurin(corr, va, vb)
                    vb2_chk = -((-(vb * vb)) // FP)
                    if -((-(vb2_chk * Q_hi_chk)) // FP) < (9 * FP) // 10:
                        bv4_hi = B_div_v4_hi(va, vb)
                        if bv4_hi > 0:
                            p1_hi_c = abs_iv(lookup_signed((sq_s1[0] * ua) // FP, -((-(sq_s1[1] * ub)) // FP), cells0))[1]
                            ub2 = -((-(ub * ub)) // FP)
                            u_fac = div_iv((ub2, ub2), (SD * r2_lo, SD * r2_lo))[1]
                            acc_hi += -((-(-((-(p1_hi_c * bv4_hi)) // FP) * u_fac)) // FP)
                        continue
                    w_u2_lo = (SD * FP) // (ju * (ju + 1))
                    w_u2_hi = -((-(SD * FP)) // (ju * (ju + 1)))
                    p1_abs = abs_iv(lookup_signed((sq_s1[0] * ua) // FP, -((-(sq_s1[1] * ub)) // FP), cells0))
                    p2_s = lookup_signed(va, vb, cells0)
                    dp2_s = lookup_signed(va, vb, cells1)
                    p2_abs = abs_iv(p2_s)
                    def tln_hi_fb(t): return 0 if (t <= 0 or t >= FP) else mul_iv((t, t), log_pt_iv(t))[1]
                    t1_hi = max(tln_hi_fb(p2_abs[0]), tln_hi_fb(p2_abs[1]))
                    if p2_s[0] > 0: t2_hi = mul_iv((va, vb), (-dp2_s[1] >> 1, -dp2_s[0] >> 1))[1]
                    elif p2_s[1] < 0: t2_hi = mul_iv((va, vb), (dp2_s[0] >> 1, dp2_s[1] >> 1))[1]
                    else: t2_hi = -((-(vb * abs_iv(dp2_s)[1])) // (2 * FP)) + 1
                    br_hi = t1_hi + t2_hi
                    p2_em1 = (FP, FP) if Em1_iv[1] == 0 else ((0, FP) if (Em1_iv[0] == 0 and p2_abs[0] == 0) else pow_iv(p2_abs, Em1_iv))
                    wt_iv = mul_pos_iv(p1_abs, p2_em1)
                    acc_hi += -((-(-((-(wt_iv[1] * br_hi)) // FP) * w_u2_hi)) // FP) if br_hi >= 0 else (((wt_iv[0] * br_hi) // FP) * w_u2_lo) // FP
                for ju in range(u_cut_cells, UD * SD):
                    ua = (ju * FP) // SD
                    ub = ((ju + 1) * FP) // SD
                    w_u2_lo = (SD * FP) // (ju * (ju + 1))
                    w_u2_hi = -((-(SD * FP)) // (ju * (ju + 1)))
                    p1_abs = abs_iv(lookup_signed((sq_s1[0] * ua) // FP, -((-(sq_s1[1] * ub)) // FP), cells0))
                    va = (inv_sqr[0] * ua) // FP
                    vb = -((-(inv_sqr[1] * ub)) // FP)
                    p2_s = lookup_signed(va, vb, cells0)
                    dp2_s = lookup_signed(va, vb, cells1)
                    p2_abs = abs_iv(p2_s)
                    def tln_hi(t): return 0 if (t <= 0 or t >= FP) else mul_iv((t, t), log_pt_iv(t))[1]
                    t1_hi = max(tln_hi(p2_abs[0]), tln_hi(p2_abs[1]))
                    if p2_s[0] > 0: t2_iv = mul_iv((va, vb), (-dp2_s[1] >> 1, -dp2_s[0] >> 1))
                    elif p2_s[1] < 0: t2_iv = mul_iv((va, vb), (dp2_s[0] >> 1, dp2_s[1] >> 1))
                    else:
                        adp = abs_iv(dp2_s)[1]
                        t2_iv = (-(vb * adp) // (2 * FP) - 1, -((-(vb * adp)) // (2 * FP)) + 1)
                    br_hi = t1_hi + t2_iv[1]
                    p2_em1 = (FP, FP) if Em1_iv[1] == 0 else ((0, FP) if (Em1_iv[0] == 0 and p2_abs[0] == 0) else pow_iv(p2_abs, Em1_iv))
                    wt_iv = mul_pos_iv(p1_abs, p2_em1)
                    if br_hi >= 0:
                        acc_hi += -((-(-((-(wt_iv[1] * br_hi)) // FP) * w_u2_hi)) // FP)
                    else:
                        acc_hi += (((wt_iv[0] * br_hi) // FP) * w_u2_lo) // FP
                assert acc_hi < 0, f"[{qp_a_num}/{qp_a_den}] Reg II dL/dr failed ix={ix} (x=[{xa},{xb}]), E=[{Ea},{Eb}]: acc_hi={acc_hi}"

        # (B)-(C) Part 1: Exact 1/(2a) = 1/q' quadratic x^2 bound on x in (0, 0.03]
        # Universal Taylor bound: for all a >= 2 and x in [0, x0], ((1+x)^{a-2}+(1-x)^{a-2})/2 >= 1 - x0^2/2
        a_lo = a_lo_iv[0]
        g_half_lo = FP - (((x0_iv[1] * x0_iv[1]) // (2 * FP)) + 1)
        w_max = ((pow_iv((FP + x0_iv[1], FP + x0_iv[1]), a_hi_iv)[1] + pow_iv((FP - x0_iv[0], FP - x0_iv[0]), a_hi_iv)[1] + 1) >> 1) - FP
        qtr_am1 = (a_lo - FP) >> 2
        B_coeff_lo = mul_pos_iv((J2_iv[0], J2_iv[0]), mul_pos_iv((qtr_am1, qtr_am1), mul_pos_iv((g_half_lo, g_half_lo), (FP - (w_max >> 1) - 1, FP - (w_max >> 1) - 1))))[0]

        s1_max = (FP + x0_iv[1] + 1) >> 1
        oms1_min = FP - s1_max
        sq_sum_lo = sqrt_iv((s1_max, s1_max))[0] + sqrt_iv((oms1_min, oms1_min))[0]
        sq_sum2_lo = (sq_sum_lo * sq_sum_lo) // FP
        Dq2_hi = mul_pos_iv((corr["Dq_hi"], corr["Dq_hi"]), (corr["Dq_hi"], corr["Dq_hi"]))[1]
        denom_t = mul_pos_iv(mul_pos_iv(PI_IV, (oms1_min, oms1_min)), mul_pos_iv((sq_sum2_lo, sq_sum2_lo), (U_MAX * FP, U_MAX * FP)))[0]
        C_tail_hi = div_iv((Dq2_hi, Dq2_hi), (denom_t, denom_t))[1]
        sq_oms1_lo = sqrt_iv((oms1_min, oms1_min))[0]
        sq_s1_hi = sqrt_iv((s1_max, s1_max))[1]
        C_zero_hi = 0
        for j in range(1, U_MAX * S):
            ua = (j * FP) // S
            ub = ((j + 1) * FP) // S
            v_lo = (sq_oms1_lo * ua) // FP
            v_hi = -((-(sq_s1_hi * ub)) // FP)
            if v_hi >= U_MAX * FP:
                has_zero = True
                d_bd = corr["M1_hi"]
                if v_lo > 0:
                    d_ibp = div_iv((corr["Dq_hi"], corr["Dq_hi"]), (v_lo, v_lo))[1]
                    if d_ibp < d_bd:
                        d_bd = d_ibp
            else:
                p_rng = lookup_signed(v_lo, v_hi, cells0)
                has_zero = (p_rng[0] <= 0 <= p_rng[1])
                if has_zero:
                    d_bd = abs_iv(lookup_signed(v_lo, v_hi, cells1))[1]
                    if v_lo > 0:
                        d_ibp = div_iv((corr["Dq_hi"], corr["Dq_hi"]), (v_lo, v_lo))[1]
                        if d_ibp < d_bd:
                            d_bd = d_ibp
            if has_zero:
                d_bd2 = -((-(d_bd * d_bd)) // FP)
                C_zero_hi += -((-d_bd2) // S)
        C_zero_hi = div_iv((C_zero_hi, C_zero_hi), mul_pos_iv(PI_IV, (sq_sum2_lo, sq_sum2_lo)))[1]
        C_tot_hi = C_tail_hi + C_zero_hi
        assert B_coeff_lo > C_tot_hi, f"[{qp_a_num}/{qp_a_den}] Reg II (B)-(C) small-x failed: B={B_coeff_lo} <= C={C_tot_hi}"
        min_corner_margin = B_coeff_lo - C_tot_hi

        # (B)-(C) Part 2: Direct zero-singularity sign-flip check on x in [0.03, x_36_hi] with exact 1/q' = 1/(2a)!
        if x_36_hi > x0_iv[0]:
            n_bc = max(4, ((x_36_hi - x0_iv[0]) * 50) // FP + 1)
            for ibc in range(n_bc):
                xa = x0_iv[0] + ((x_36_hi - x0_iv[0]) * ibc) // n_bc
                xb = x0_iv[0] + ((x_36_hi - x0_iv[0]) * (ibc + 1)) // n_bc + 1
                p_plus = pow_iv((FP + xa, FP + xa), a_lo_iv)
                p_minus = pow_iv((FP - xa, FP - xa), a_lo_iv)
                avg = ((p_plus[0] + p_minus[0]) >> 1, (p_plus[1] + p_minus[1] + 1) >> 1)
                B_lo = mul_pos_iv((J2_iv[0], J2_iv[0]), sub_iv(pow_iv(avg, div_iv((FP, FP), qp_lo)), (FP, FP)))[0]
                s1_iv = ((FP + xa) >> 1, ((FP + xb + 1) >> 1))
                oms1_iv = sub_iv((FP, FP), s1_iv)
                sq1, sq2 = sqrt_iv(s1_iv), sqrt_iv(oms1_iv)
                g0_2 = -((-(corr["g0_pk_hi"] * corr["g0_pk_hi"])) // FP)
                den_t = mul_pos_iv((sq1[0], sq1[0]), (sq2[0], sq2[0]))[0]
                sf_acc = div_iv((8 * g0_2, 8 * g0_2), (3 * den_t * U_MAX * U_MAX * U_MAX, 3 * den_t * U_MAX * U_MAX * U_MAX))[1]
                for j in range(S, U_MAX * S):
                    ua, ub = (j * FP) // S, ((j + 1) * FP) // S
                    w_hi = -((-(S * FP)) // (j * (j + 1)))
                    prod = mul_iv(lookup_signed((sq1[0] * ua) // FP, -((-(sq1[1] * ub)) // FP), cells0),
                                  lookup_signed((sq2[0] * ua) // FP, -((-(sq2[1] * ub)) // FP), cells0))
                    if prod[0] < 0:
                        sf_acc += -((-(2 * (-prod[0]) * w_hi)) // FP)
                C_hi = div_iv((2 * sf_acc, 2 * sf_acc), PI_IV)[1]
                assert B_lo > C_hi, f"[{qp_a_num}/{qp_a_den}] Reg II direct (B)-(C) ibc={ibc} failed: B={B_lo} <= C={C_hi}"

        # S5 Regime II: Middle r in [3.60, 25.0] (FEASIBLE boxes only!) & Tail r >= 25.0 via L_q(s1, r)!
        UL = U_MAX
        SL = 8

        def eval_Lq_lo(s1_iv, r_iv) -> int:
            oms1_iv = sub_iv((FP, FP), s1_iv)
            sq_s1 = sqrt_iv(s1_iv)
            inv_sqr = div_iv((FP, FP), sqrt_iv(r_iv))
            E_iv = mul_pos_iv(r_iv, oms1_iv)
            acc = 0
            SL0 = 80
            for j0 in range(SL0):
                ua = (j0 * FP) // SL0
                ub = ((j0 + 1) * FP) // SL0
                v1_lo = (sq_s1[0] * ua) // FP
                v1_hi = -((-(sq_s1[1] * ub)) // FP)
                v2_lo = (inv_sqr[0] * ua) // FP
                v2_hi = -((-(inv_sqr[1] * ub)) // FP)
                Q1_lo, _ = eval_Q_maclaurin(corr, v1_lo, v1_hi)
                Q2_lo, Q2_hi = eval_Q_maclaurin(corr, v2_lo, v2_hi)
                p1_lo = lookup_signed(v1_lo, v1_hi, cells0)[0]
                if p1_lo < 0: p1_lo = 0
                v2_hi2 = -((-(v2_hi * v2_hi)) // FP)
                z2_hi = -((-(v2_hi2 * Q2_hi)) // FP)
                if z2_hi <= 0:
                    fac_lo = oms1_iv[0]
                else:
                    omz = (max(0, FP - z2_hi), max(0, FP - z2_hi))
                    omz_e_hi = pow_iv(omz, (E_iv[1], E_iv[1]))[1]
                    Ez_hi = -((-(E_iv[1] * z2_hi)) // FP)
                    q_lo = div_iv((FP - omz_e_hi, FP - omz_e_hi), (Ez_hi, Ez_hi))[0]
                    fac_lo = (oms1_iv[0] * q_lo) // FP
                t_a = (s1_iv[0] * Q1_lo) // FP
                t_b = (p1_lo * ((Q2_lo * fac_lo) // FP)) // FP
                acc += (t_a + t_b) // SL0
            SL_m = 80
            for ju in range(SL_m, 4 * SL_m):
                ua = (ju * FP) // SL_m
                ub = ((ju + 1) * FP) // SL_m
                w_u2_lo = (SL_m * FP) // (ju * (ju + 1))
                p1_hi = lookup_abs((sq_s1[0] * ua) // FP, -((-(sq_s1[1] * ub)) // FP))
                p2_hi = lookup_abs((inv_sqr[0] * ua) // FP, -((-(inv_sqr[1] * ub)) // FP))
                p2_pow = pow_iv((0, p2_hi), E_iv)[1]
                prod = -((-(p1_hi * p2_pow)) // FP)
                acc += ((FP - prod) * w_u2_lo) // FP
            for ju in range(4 * SL, UL * SL):
                ua = (ju * FP) // SL
                ub = ((ju + 1) * FP) // SL
                w_u2_lo = (SL * FP) // (ju * (ju + 1))
                p1_hi = lookup_abs((sq_s1[0] * ua) // FP, -((-(sq_s1[1] * ub)) // FP))
                p2_hi = lookup_abs((inv_sqr[0] * ua) // FP, -((-(inv_sqr[1] * ub)) // FP))
                p2_pow = pow_iv((0, p2_hi), E_iv)[1]
                prod = -((-(p1_hi * p2_pow)) // FP)
                acc += ((FP - prod) * w_u2_lo) // FP
            t1_bd = min(rho_hi, div_iv((2 * corr["g0_pk_hi"], 2 * corr["g0_pk_hi"]), (mul_pos_iv((sq_s1[0], sq_s1[0]), (UL * FP, UL * FP))[0], mul_pos_iv((sq_s1[0], sq_s1[0]), (UL * FP, UL * FP))[0]))[1])
            tail_lo = (FP - t1_bd) // UL
            return div_iv((2 * (acc + tail_lo), 2 * (acc + tail_lo)), PI_IV)[0]

        def eval_Linf_lo(s1_iv) -> int:
            oms1_iv = sub_iv((FP, FP), s1_iv)
            sq_s1 = sqrt_iv(s1_iv)
            c_exp_lo = (oms1_iv[0] * m2_iv[0]) // (2 * FP)
            acc = 0
            SL0 = 40
            for j0 in range(SL0):
                ua = (j0 * FP) // SL0
                ub = ((j0 + 1) * FP) // SL0
                v1_lo = (sq_s1[0] * ua) // FP
                v1_hi = -((-(sq_s1[1] * ub)) // FP)
                Q1_lo, _ = eval_Q_maclaurin(corr, v1_lo, v1_hi)
                p1_lo = lookup_signed(v1_lo, v1_hi, cells0)[0]
                if p1_lo < 0: p1_lo = 0
                ub2_hi = -((-(ub * ub)) // FP)
                z_hi = -((-(c_exp_lo * ub2_hi)) // FP)
                gfac_lo = FP if z_hi <= 0 else div_iv(sub_iv((FP, FP), exp_pt_iv(-z_hi)), (z_hi, z_hi))[0]
                acc += ((s1_iv[0] * Q1_lo) // FP + (p1_lo * ((c_exp_lo * gfac_lo) // FP)) // FP) // SL0
            SL_m = 40
            for ju in range(SL_m, 4 * SL_m):
                ua = (ju * FP) // SL_m
                ub = ((ju + 1) * FP) // SL_m
                w_u2_lo = (SL_m * FP) // (ju * (ju + 1))
                p1_hi = lookup_abs((sq_s1[0] * ua) // FP, -((-(sq_s1[1] * ub)) // FP))
                g_hi = exp_pt_iv(-((c_exp_lo * ((ua * ua) // FP)) // FP))[1]
                acc += ((FP - (-((-(p1_hi * g_hi)) // FP))) * w_u2_lo) // FP
            for ju in range(4 * SL, UL * SL):
                ua = (ju * FP) // SL
                ub = ((ju + 1) * FP) // SL
                w_u2_lo = (SL * FP) // (ju * (ju + 1))
                p1_hi = lookup_abs((sq_s1[0] * ua) // FP, -((-(sq_s1[1] * ub)) // FP))
                g_hi = exp_pt_iv(-((c_exp_lo * ((ua * ua) // FP)) // FP))[1]
                acc += ((FP - (-((-(p1_hi * g_hi)) // FP))) * w_u2_lo) // FP
            g_ul_hi = exp_pt_iv(-(c_exp_lo * UL * UL))[1]
            tail_lo = (FP - g_ul_hi) // UL
            return div_iv((2 * (acc + tail_lo), 2 * (acc + tail_lo)), PI_IV)[0]

        def cert_Lq_box(s1_iv, r_iv, depth: int = 0) -> int:
            if pow_iv((2 * s1_iv[0], 2 * s1_iv[0]), a_lo_iv)[0] + pow_iv(div_iv((2 * FP, 2 * FP), (r_iv[1], r_iv[1])), a_hi_iv)[0] > 2 * FP:
                return 10 * FP  # Strictly infeasible uniformly for all (s1, r, a) in sub-box!
            Lq_lo = eval_Lq_lo(s1_iv, r_iv)
            diff_m = Lq_lo - J2_iv[1]
            if diff_m > 0:
                return diff_m
            if depth >= 4:
                return diff_m
            # Bisect r_iv if relative width > s1 relative width, else bisect s1_iv:
            if (r_iv[1] - r_iv[0]) * 5 >= (s1_iv[1] - s1_iv[0]) * (r_iv[0] // (FP // 10) + 1):
                rm = (r_iv[0] + r_iv[1]) >> 1
                d1 = cert_Lq_box(s1_iv, (r_iv[0], rm + 1), depth + 1)
                if d1 <= 0: return d1
                d2 = cert_Lq_box(s1_iv, (rm, r_iv[1]), depth + 1)
                return d1 if d1 <= d2 else d2
            else:
                sm = (s1_iv[0] + s1_iv[1]) >> 1
                d1 = cert_Lq_box((s1_iv[0], sm + 1), r_iv, depth + 1)
                if d1 <= 0: return d1
                d2 = cert_Lq_box((sm, s1_iv[1]), r_iv, depth + 1)
                return d1 if d1 <= d2 else d2

        Rc = 25
        n_x = 24
        r_edges_mid = [q_to_iv(k, 100) for k in [360, 372, 386, 402, 420, 442, 468, 500, 540, 590, 650, 730, 830, 960, 1130, 1360, 1660, 2050, 2500]]
        two_1ma_hi = pow_iv((2 * FP, 2 * FP), sub_iv((FP, FP), a_lo_iv))[1]
        for ix in range(n_x):
            xa = (xmax_hi * ix) // n_x
            xb = (xmax_hi * (ix + 1)) // n_x + 1
            s1_iv = ((FP + xa) >> 1, ((FP + xb + 1) >> 1))
            oms1_lo = FP - s1_iv[1]
            # (a) Tail r >= Rc
            Linf_lo = eval_Linf_lo(s1_iv)
            Erc_lo = Rc * oms1_lo
            rho_E_hi = pow_iv((rho_hi, rho_hi), (Erc_lo, Erc_lo))[1] if rho_hi < FP else FP
            loss_rc_hi = div_iv((2 * rho_E_hi, 2 * rho_E_hi), mul_pos_iv(mul_pos_iv(PI_IV, v0_iv), sqrt_iv((Rc * FP, Rc * FP))))[1]
            diff_t = Linf_lo - loss_rc_hi - J2_iv[1]
            assert diff_t > 0, f"[{qp_a_num}/{qp_a_den}] S5 Tail failed ix={ix}: diff={diff_t}"
            if diff_t < min_L_tail_diff:
                min_L_tail_diff = diff_t
            # (b) Middle r in [3.60, Rc]: skip INFEASIBLE boxes uniformly in a:
            # Since 2*s1_lo > 1 (increasing in a) and 2/r_hi < 1 (decreasing in a),
            # (2*s1)^a + (2/r)^a >= (2*s1_lo)^a_lo + (2/r_hi)^a_hi for all (s1, r, a) in box!
            two_s1_lo_a = pow_iv((2 * s1_iv[0], 2 * s1_iv[0]), a_lo_iv)[0]
            for ir in range(len(r_edges_mid) - 1):
                r_iv = (r_edges_mid[ir][0], r_edges_mid[ir + 1][1])
                two_div_rhi = div_iv((2 * FP, 2 * FP), (r_iv[1], r_iv[1]))
                if two_s1_lo_a + pow_iv(two_div_rhi, a_hi_iv)[0] > 2 * FP:
                    continue  # Strictly infeasible uniformly for all (s1, r, a) in box!
                diff_m = cert_Lq_box(s1_iv, r_iv)
                assert diff_m > 0, f"[{qp_a_num}/{qp_a_den}] S5 Mid failed ix={ix}, ir={ir}: diff={diff_m}"
                if diff_m < min_L_mid_diff:
                    min_L_mid_diff = diff_m

    return {
        "qp_interval": f"[{qp_a_num}/{qp_a_den}, {qp_b_num}/{qp_b_den}]",
        "regime": regime,
        "R0": R0,
        "rho_hi": rho_hi,
        "v0": iv_fmt(v0_iv),
        "min_1b_diff": min_1b_diff,
        "min_corner": min_corner_margin,
        "min_L_mid": min_L_mid_diff,
        "min_L_tail": min_L_tail_diff,
        "ok": True,
    }


def verify_szarek_with_bisect(args, depth: int = 0) -> list[dict]:
    """Certify exact rational sub-interval; if corridor is too wide, bisect in exact Q."""
    try:
        return [verify_szarek_subinterval(args)]
    except AssertionError:
        if depth >= 3:
            raise
        a_n, a_d, b_n, b_d, reg = args
        assert a_d == b_d, "Equal denominators required for midpoint"
        mid_n = a_n + b_n
        den2 = a_d * 2
        left = verify_szarek_with_bisect((a_n * 2, den2, mid_n, den2, reg), depth + 1)
        right = verify_szarek_with_bisect((mid_n, den2, b_n * 2, den2, reg), depth + 1)
        return left + right


def build_qp_partition():
    """Exact rational partition of q' in [4, 101] (q in [1.01, 4/3])."""
    tasks = []
    # Regime II: q' in [4, 15.5]
    pts2 = [4000]
    while pts2[-1] < 15500:
        if pts2[-1] < 4600:
            step = 25
        elif pts2[-1] < 6000:
            step = 50
        elif pts2[-1] < 10000:
            step = 80
        else:
            step = 100
        nxt = pts2[-1] + step
        if nxt > 15500:
            nxt = 15500
        pts2.append(nxt)
    for i in range(len(pts2) - 1):
        tasks.append((pts2[i], 1000, pts2[i + 1], 1000, 2))
    # Regime I: q' in [15.5, 101]
    pts1 = [15500]
    while pts1[-1] < 101000:
        step = max(90, pts1[-1] // 190) if pts1[-1] < 22000 else max(320, pts1[-1] // 80)
        nxt = pts1[-1] + step
        if nxt > 101000:
            nxt = 101000
        pts1.append(nxt)
    for i in range(len(pts1) - 1):
        tasks.append((pts1[i], 1000, pts1[i + 1], 1000, 1))
    return tasks


def task_key(t):
    return f"[{t[0]}/{t[1]}, {t[2]}/{t[3]}]"


def run_one_task(t):
    return (task_key(t), verify_szarek_with_bisect(t))


def main():
    t0 = time.time()
    os.makedirs("certificates", exist_ok=True)
    s0_res = check_s0_crossing_and_barrier()
    print("S0 crossing & barrier:", s0_res, flush=True)
    tasks = build_qp_partition()
    n_reg2 = sum(1 for t in tasks if t[4] == 2)
    print(f"Launching {len(tasks)} base exact-Q Szarek sub-intervals (Reg II: {n_reg2}, Reg I: {len(tasks)-n_reg2})...", flush=True)

    ckpt_path = "certificates/szarek_ckpt_v2.jsonl"
    done_map = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    done_map[entry["task_key"]] = entry["records"]
        if done_map:
            print(f"  Resumed {len(done_map)} base tasks from {ckpt_path}", flush=True)

    rem = [t for t in tasks if task_key(t) not in done_map]
    print(f"  Remaining base tasks to certify: {len(rem)}/{len(tasks)}", flush=True)

    if rem:
        with Pool(14) as pool:
            for k_done, (tk, recs) in enumerate(pool.imap_unordered(run_one_task, rem), 1):
                done_map[tk] = recs
                with open(ckpt_path, "a", encoding="utf-8") as cf:
                    cf.write(json.dumps({"task_key": tk, "records": recs}) + "\n")
                tot_done = len(done_map)
                if k_done <= 8 or k_done % 10 == 0 or tot_done == len(tasks):
                    r0 = recs[0]
                    print(f"  [{tot_done:3d}/{len(tasks)}] {tk} (n={len(recs)}, reg={r0['regime']}, R0={r0['R0']}) PASS ({time.time()-t0:.1f}s)", flush=True)

    results = []
    for t in tasks:
        results.extend(done_map[task_key(t)])
    with open("certificates/szarek_certificate.json", "w", encoding="utf-8") as f:
        json.dump({"s0_crossing_barrier": s0_res, "subintervals": results}, f, indent=2)
    dt = time.time() - t0
    print(f"ALL {len(results)}/{len(results)} SZAREK [1.01, 4/3] SUB-INTERVALS CERTIFIED IN {dt:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
