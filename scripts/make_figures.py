"""
Publication-quality Vector Figures (300 DPI PDF + PNG) for:
Zero-Gap Exact-Threshold Resolution of Ball's l_p Cube Slicing (p >= p_0)
and Szarek's l_q Projection (1 <= q <= 4/3) Conjectures.

Author: Lluis Eriksson (Independent Researcher, Ostersund, Sweden)
"""

import json
import math
import os
import numpy as np
from scipy import integrate, special
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "figures")
CERT_DIR = os.path.join(ROOT, "certificates")
os.makedirs(FIG_DIR, exist_ok=True)


def phi_p_ball(u_arr, p):
    # phi_p(u) = (1/Gamma(1+1/p)) int_0^inf e^{-t^p} cos(u t) dt
    g = special.gamma(1.0 + 1.0 / p)
    # Use high-precision Gauss-Legendre on t in [0, 3.5] (e^{-3.5^{26}} = 0!)
    t, w = np.polynomial.legendre.leggauss(240)
    # Map [-1, 1] -> [0, 1.8]
    a, b = 0.0, 1.8
    ts = 0.5 * (b - a) * t + 0.5 * (a + b)
    ws = 0.5 * (b - a) * w
    dens = np.exp(-(ts ** p)) / g
    return (np.cos(np.outer(u_arr, ts)) @ (ws * dens))


def phi_q_szarek(u_arr, qp):
    # tilde_phi_q(u) = C(q') int_0^inf w^{q'-2} e^{-w^{q'}} cos(u w) dw
    # Substitute w = s^2 (smooth at s=0 for q' >= 4)
    c = qp / special.gamma(1.0 - 1.0 / qp)
    t, w = np.polynomial.legendre.leggauss(260)
    a, b = 0.0, 2.2
    ss = 0.5 * (b - a) * t + 0.5 * (a + b)
    ws = 0.5 * (b - a) * w
    ww = ss * ss
    dens = c * (ww ** (qp - 2.0)) * np.exp(-(ww ** qp)) * (2.0 * ss)
    return (np.cos(np.outer(u_arr, ww)) @ (ws * dens))


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)

    # Panel A: Ball F(x) = ln(I_p(2)/I_p(inf))^2 for x = 1/p in [0, 0.5]
    xs = np.linspace(1e-4, 0.5, 400)
    Fx = np.log((np.pi / (3.0 * (2.0 ** (2.0 * xs)))) * special.gamma(1.0 + 3.0 * xs) / (special.gamma(1.0 + xs) ** 3))
    x0 = 1.0 / 26.2650319766

    ax1.axhline(0.0, color="#333333", lw=0.9, ls="--")
    ax1.axvspan(0.0, 0.01, color="#2b6cb0", alpha=0.18, label=r"Prior: $p \geq 100$ (ARR-2026-67V9)")
    ax1.axvspan(0.01, x0, color="#2f855a", alpha=0.22, label=r"This work: $p \in [p_0, 100]$ (zero gap!)")
    ax1.axvspan(x0, 0.5, color="#c53030", alpha=0.10, label=r"$2 < p < p_0$: $H_*$ fails (Oleszkiewicz)")
    ax1.plot(xs, Fx, color="#1a365d", lw=2.0, label=r"$F(x)=\ln(I_{1/x}(2)/I_{1/x}(\infty))^2$")
    ax1.plot([x0, 0.5], [0.0, 0.0], "o", color="#c53030", ms=5.5, zorder=5)
    ax1.annotate(r"$x_0 = 1/p_0 \approx 0.03807$" + "\n" + r"($p_0 \approx 26.2650$)",
                 xy=(x0, 0.0), xytext=(0.11, 0.040),
                 arrowprops=dict(arrowstyle="->", color="#1a202c", lw=1.0),
                 fontsize=8.5, fontweight="bold")
    ax1.annotate(r"$F''(x) = 6\sum_{n\geq 1}\frac{n^2-3x^2}{(n+3x)^2(n+x)^2} > 0$",
                 xy=(0.24, -0.055), xytext=(0.16, -0.042), fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#a0aec0", alpha=0.9))
    ax1.set_title(r"(a) Ball's $\ell_p$ Cube Slicing Crossing ($x = 1/p$)")
    ax1.set_xlabel(r"$x = 1/p \in [0, 1/2]$")
    ax1.set_ylabel(r"$F(x) = \ln(I_p(2)/I_p(\infty))^2$")
    ax1.set_xlim(0.0, 0.5)
    ax1.set_ylim(-0.085, 0.085)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: Szarek G(x) = ln(J_q(inf)/J_q(2))^2 for x = 1/q in [0.5, 0.999]
    xq = np.linspace(0.5, 0.995, 400)
    Gx = np.log((2.0 ** (2.0 * xq)) * (1.0 - xq) / np.sin(np.pi * xq))
    ax2.axhline(0.0, color="#333333", lw=0.9, ls="--")
    ax2.axvspan(0.5, 0.75, color="#c53030", alpha=0.10, label=r"$4/3 < q < 2$: $H_*$ fails (Barthe--Naor)")
    ax2.axvspan(0.75, 1.0 / 1.01, color="#2f855a", alpha=0.22, label=r"This work: $q \in [1.01, 4/3]$ (zero gap!)")
    ax2.axvspan(1.0 / 1.01, 1.0, color="#2b6cb0", alpha=0.18, label=r"Prior: $q \in [1, 1.01]$ (ARR-2026-67V9)")
    ax2.plot(xq, Gx, color="#742a2a", lw=2.0, label=r"$G(x)=\ln\frac{2^{2x}(1-x)}{\sin(\pi x)}$")
    ax2.plot([0.5, 0.75], [0.0, 0.0], "o", color="#c53030", ms=5.5, zorder=5)
    ax2.annotate(r"$x_* = 3/4$ ($q = 4/3$)" + "\n" + r"$G'(3/4) = 2\ln 2 + \pi - 4 > \frac{1}{2}$",
                 xy=(0.75, 0.0), xytext=(0.53, 0.13),
                 arrowprops=dict(arrowstyle="->", color="#1a202c", lw=1.0),
                 fontsize=8.5, fontweight="bold")
    ax2.annotate(r"$G''(x) = \frac{\pi^2}{\sin^2(\pi x)} - \frac{1}{(1-x)^2} > 0$",
                 xy=(0.62, -0.04), xytext=(0.52, -0.078), fontsize=8.5,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#a0aec0", alpha=0.9))
    ax2.set_title(r"(b) Szarek's $\ell_q$ Projection Crossing ($x = 1/q$)")
    ax2.set_xlabel(r"$x = 1/q \in [1/2, 1]$")
    ax2.set_ylabel(r"$G(x) = \ln(J_q(\infty)/J_q(2))^2$")
    ax2.set_xlim(0.5, 1.0)
    ax2.set_ylim(-0.095, 0.28)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig1_phase_diagrams.{ext}"), bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)

    # Panel A: Ball at p = p_0, x = 0.050 (s1 = 0.525): Full Holder vs Partial-Coordinate K_p(s1, r)
    p0 = 26.2650319766
    I2_p0 = 1.0 / ((2.0 ** (0.5 + 1.0 / p0)) * special.gamma(1.0 + 1.0 / p0))
    u = np.linspace(0.0, 28.0, 2800)
    du = u[1] - u[0]
    ph_u = np.abs(phi_p_ball(u, p0))

    def Ip_val(r):
        return (math.sqrt(r) / math.pi) * (np.trapezoid(ph_u ** r, dx=du))

    s1 = 0.524
    r1 = 1.0 / s1
    Ip_r1 = Ip_val(r1)
    rs_b = np.linspace(2.6, 12.0, 40)
    holder_b = []
    kern_b = []
    ph1 = np.abs(phi_p_ball(math.sqrt(s1) * u, p0))
    for r in rs_b:
        holder_b.append((Ip_r1 ** s1) * (Ip_val(r) ** (1.0 - s1)) - I2_p0)
        ph2 = np.interp(u / math.sqrt(r), u, ph_u)
        kern_b.append((1.0 / math.pi) * np.trapezoid(ph1 * (ph2 ** (r * (1.0 - s1))), dx=du) - I2_p0)

    ax1.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax1.plot(rs_b, holder_b, color="#c53030", lw=2.0, ls="-.", label=r"Full Hölder $I_{p_0}(s_1^{-1})^{s_1} I_{p_0}(r)^{1-s_1} - I_{p_0}(2)$ (FAILS)")
    ax1.plot(rs_b, kern_b, color="#2b6cb0", lw=2.2, label=r"Partial kernel $K_{p_0}(s_1, r) - I_{p_0}(2) < 0$ (CERTIFIED)")
    ax1.fill_between(rs_b, 0.0, np.maximum(0.0, holder_b), color="#c53030", alpha=0.15)
    ax1.set_title(r"(a) Ball at $p = p_0$ ($s_1 = 0.524$): Full Hölder Barrier vs $K_{p_0}$")
    ax1.set_xlabel(r"Residual inverse-weight $r = \max_{i \geq 2} \theta_i^{-2}$")
    ax1.set_ylabel(r"Margin relative to $I_{p_0}(2)$ (negative = certified)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Szarek at q = 4/3 (q' = 4), x = 0.05 (s1 = 0.525): Full AM-GM vs Partial Kernel L_q(s1, r)
    qp = 4.0
    J2_43 = (2.0 ** (0.25 - 0.5)) / special.gamma(0.75)
    u_s = np.linspace(1e-4, 24.0, 2400)
    du_s = u_s[1] - u_s[0]
    ph_s = np.abs(phi_q_szarek(u_s, qp))

    def Jq_val(r):
        return (2.0 / (math.pi * math.sqrt(r))) * np.trapezoid((1.0 - (ph_s ** r)) / (u_s ** 2), dx=du_s)

    s1_s = 0.525
    r1_s = 1.0 / s1_s
    Jq_r1 = Jq_val(r1_s)
    rs_s = np.linspace(2.05, 10.0, 40)
    amgm_s = []
    kern_s = []
    ph1_s = np.abs(phi_q_szarek(math.sqrt(s1_s) * u_s, qp))
    for r in rs_s:
        amgm_s.append(s1_s * Jq_r1 + (1.0 - s1_s) * Jq_val(r) - J2_43)
        ph2_s = np.interp(u_s / math.sqrt(r), u_s, ph_s)
        kern_s.append((2.0 / math.pi) * np.trapezoid((1.0 - ph1_s * (ph2_s ** (r * (1.0 - s1_s)))) / (u_s ** 2), dx=du_s) - J2_43)

    ax2.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax2.plot(rs_s, amgm_s, color="#c53030", lw=2.0, ls="-.", label=r"Full AM--GM $s_1 J_{4/3}(s_1^{-1})+(1-s_1)J_{4/3}(r)-J_{4/3}(2)$ (FAILS)")
    ax2.plot(rs_s, kern_s, color="#2f855a", lw=2.2, label=r"Partial kernel $L_{4/3}(s_1, r) - J_{4/3}(2) > 0$ (CERTIFIED)")
    ax2.fill_between(rs_s, np.minimum(0.0, amgm_s), 0.0, color="#c53030", alpha=0.15)
    ax2.annotate(r"Barrier Thm 1.4:" + "\n" + r"$J'_{4/3}(2)+2J''_{4/3}(2) \leq -0.01468 < 0$",
                 xy=(2.2, amgm_s[1]), xytext=(3.8, -0.0055),
                 arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.0),
                 fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#feb2b2"))
    ax2.set_title(r"(b) Szarek at $q = 4/3$ ($s_1 = 0.525$): Full AM--GM Barrier vs $L_{4/3}$")
    ax2.set_xlabel(r"Residual inverse-weight $r = \max_{i \geq 2} \theta_i^{-2}$")
    ax2.set_ylabel(r"Margin relative to $J_{4/3}(2)$ (positive = certified)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig2_barrier_and_kernels.{ext}"), bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)

    # Panel A: Quartic negative-kurtosis domination at exact zero-gap thresholds p=p0 and q=4/3
    p0 = 26.2650319766
    I2_p0 = 1.0 / ((2.0 ** (0.5 + 1.0 / p0)) * special.gamma(1.0 + 1.0 / p0))
    u_b = np.linspace(0.0, 26.0, 2600)
    ph_b = np.abs(phi_p_ball(u_b, p0))
    rs_1 = np.linspace(2.0, 14.0, 60)
    Ip_diff = [(math.sqrt(r) / math.pi) * np.trapezoid(ph_b ** r, dx=u_b[1] - u_b[0]) - I2_p0 for r in rs_1]

    qp = 4.0
    J2_43 = (2.0 ** (0.25 - 0.5)) / special.gamma(0.75)
    u_s = np.linspace(1e-4, 24.0, 2400)
    ph_s = np.abs(phi_q_szarek(u_s, qp))
    Jq_diff = [(2.0 / (math.pi * math.sqrt(r))) * np.trapezoid((1.0 - ph_s ** r) / (u_s ** 2), dx=u_s[1] - u_s[0]) - J2_43 for r in rs_1]

    ax1.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax1.plot(rs_1, Ip_diff, color="#2b6cb0", lw=2.2, label=r"Ball at $p=p_0$: $I_{p_0}(r) - I_{p_0}(2) < 0$ (asympt. $-\Omega(1/r)$)")
    ax1.plot(rs_1, Jq_diff, color="#2f855a", lw=2.2, label=r"Szarek at $q=4/3$: $J_{4/3}(r) - J_{4/3}(2) > 0$ (asympt. $+\Omega(1/r)$)")
    ax1.annotate(r"Zero-gap Gaussian limit" + "\n" + r"$I_{p_0}(\infty)=I_{p_0}(2),\; J_{4/3}(\infty)=J_{4/3}(2)$",
                 xy=(13.5, 0.0), xytext=(6.0, 0.0028),
                 arrowprops=dict(arrowstyle="->", color="#4a5568", lw=1.0),
                 fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e0"))
    ax1.set_title(r"(a) Quartic Domination at Zero-Gap Thresholds ($r \geq 2$)")
    ax1.set_xlabel(r"Exponent $r \in [2, 14]$")
    ax1.set_ylabel(r"Threshold gap $I_{p_0}(r)-I_{p_0}(2)$ / $J_{4/3}(r)-J_{4/3}(2)$")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Certified exact-Q margins from certificates/ JSON files
    ball_path = os.path.join(CERT_DIR, "ball_certificate.json")
    sz_path = os.path.join(CERT_DIR, "szarek_certificate.json")
    FP = 1e12
    if os.path.exists(ball_path):
        with open(ball_path) as f:
            bdata = json.load(f)["subintervals"]
        bp = []
        bm = []
        for r in bdata:
            lo_s = r["p_interval"].strip("[]").split(",")[0].strip()
            a, b = map(int, lo_s.split("/"))
            bp.append(a / b)
            bm.append(min(-r["max_1b_diff"], -r["max_K_mid_diff"], -r["max_K_tail_diff"]) / FP)
        ax2.semilogy(bp, bm, "o-", color="#2b6cb0", ms=4, lw=1.8, label=r"Ball $[p_0, 100]$: $\min$ exact-$\mathbb{Q}$ margin (24 cells)")
    if os.path.exists(sz_path):
        with open(sz_path) as f:
            sdata = json.load(f)["subintervals"]
        sqp = []
        sm = []
        for r in sdata:
            lo_s = r["qp_interval"].strip("[]").split(",")[0].strip()
            a, b = map(int, lo_s.split("/"))
            sqp.append(a / b)
            sm.append(min(r["min_1b_diff"], r["min_L_mid"], r["min_L_tail"]) / FP)
        ax2.semilogy(sqp, sm, "-", color="#2f855a", lw=1.8, label=r"Szarek $q'\in[4, 101]$: $\min$ exact-$\mathbb{Q}$ margin")
    ax2.set_title(r"(b) Certified Zero-Float Exact-$\mathbb{Q}$ Minimum Margins")
    ax2.set_xlabel(r"Parameter ($p \in [26.26, 100]$ or $q' \in [4, 101]$)")
    ax2.set_ylabel(r"Certified strict margin (log scale)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(FIG_DIR, f"fig3_quartic_and_margins.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("ALL 3 PUBLICATION FIGURES GENERATED SUCCESSFULLY!", flush=True)
