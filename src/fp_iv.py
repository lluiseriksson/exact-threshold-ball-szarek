#!/usr/bin/env python3
"""
AST-Pure Exact Fixed-Point Integer Interval Arithmetic Engine (Zero Floats, Zero Div, Zero Pow).
Every interval is a pair (lo, hi) of Python ints representing [lo / FP, hi / FP], FP = 10^12.
Every operation is strictly outward-rounded using exact integer floor/ceil division (//).
"""

FP = 1000000000000  # 10^12


def q_to_iv(num: int, den: int = 1) -> tuple[int, int]:
    if den < 0:
        num, den = -num, -den
    lo = (num * FP) // den
    hi = -(((-num) * FP) // den)
    return (lo, hi)


def iv_fmt(iv: tuple[int, int]) -> str:
    def f1(v: int) -> str:
        s = "-" if v < 0 else ""
        av = -v if v < 0 else v
        return f"{s}{av // FP}.{av % FP:012d}"
    return f"[{f1(iv[0])}, {f1(iv[1])}]"


def add_iv(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] + b[0], a[1] + b[1])


def sub_iv(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] - b[1], a[1] - b[0])


def neg_iv(a: tuple[int, int]) -> tuple[int, int]:
    return (-a[1], -a[0])


def abs_iv(a: tuple[int, int]) -> tuple[int, int]:
    if a[0] >= 0:
        return a
    if a[1] <= 0:
        return (-a[1], -a[0])
    return (0, a[1] if a[1] >= -a[0] else -a[0])


def hull_iv(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return (a[0] if a[0] <= b[0] else b[0], a[1] if a[1] >= b[1] else b[1])


def mul_iv(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    p1 = a[0] * b[0]
    p2 = a[0] * b[1]
    p3 = a[1] * b[0]
    p4 = a[1] * b[1]
    mn = p1
    if p2 < mn: mn = p2
    if p3 < mn: mn = p3
    if p4 < mn: mn = p4
    mx = p1
    if p2 > mx: mx = p2
    if p3 > mx: mx = p3
    if p4 > mx: mx = p4
    return (mn // FP, -((-mx) // FP))


def mul_pos_iv(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    """Fast multiply when a[0] >= 0 and b[0] >= 0."""
    return ((a[0] * b[0]) // FP, -((-(a[1] * b[1])) // FP))


def div_iv(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    if b[0] <= 0 <= b[1]:
        raise ZeroDivisionError("interval division across zero")
    if b[0] > 0:
        if a[0] >= 0:
            return ((a[0] * FP) // b[1], -(((-a[1]) * FP) // b[0]))
        if a[1] <= 0:
            return ((a[0] * FP) // b[0], -(((-a[1]) * FP) // b[1]))
        return ((a[0] * FP) // b[0], -(((-a[1]) * FP) // b[0]))
    return div_iv((-a[1], -a[0]), (-b[1], -b[0]))


def isqrt_floor(n: int) -> int:
    if n < 0:
        raise ValueError("negative sqrt")
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def sqrt_iv(a: tuple[int, int]) -> tuple[int, int]:
    if a[1] < 0:
        raise ValueError("sqrt negative")
    lo_in = a[0] if a[0] > 0 else 0
    lo = isqrt_floor(lo_in * FP)
    r_hi = isqrt_floor(a[1] * FP)
    hi = r_hi if r_hi * r_hi == a[1] * FP else r_hi + 1
    return (lo, hi)


def _atanh_pos_fp(z_num: int, z_den: int, terms: int) -> tuple[int, int]:
    if z_num == 0:
        return (0, 0)
    p_lo = (z_num * FP) // z_den
    p_hi = -(((-z_num) * FP) // z_den)
    z2_num = z_num * z_num
    z2_den = z_den * z_den
    s_lo = 0
    s_hi = 0
    for j in range(terms):
        d = 2 * j + 1
        s_lo += p_lo // d
        s_hi += -((-p_hi) // d)
        p_lo = (p_lo * z2_num) // z2_den
        p_hi = -(((-p_hi) * z2_num) // z2_den)
    rem_den = (2 * terms + 1) * (z2_den - z2_num)
    tail_hi = -(((-p_hi) * z2_den) // rem_den)
    return (s_lo, s_hi + tail_hi)


_LN2_LO, _LN2_HI = _atanh_pos_fp(1, 3, 14)
LN2_IV = (2 * _LN2_LO, 2 * _LN2_HI)


def _compute_pi_iv() -> tuple[int, int]:
    S = FP * 1000
    def atan_inv(m: int, terms: int) -> tuple[int, int]:
        p = S // m
        p_hi = -((-S) // m)
        m2 = m * m
        s_lo = 0
        s_hi = 0
        for k in range(terms):
            d = 2 * k + 1
            if k % 2 == 0:
                s_lo += p // d
                s_hi += -((-p_hi) // d)
            else:
                s_lo -= -((-p_hi) // d)
                s_hi -= p // d
            p = p // m2
            p_hi = -((-p_hi) // m2)
        rem = -((-p_hi) // (2 * terms + 1))
        if terms % 2 == 0:
            s_hi += rem
        else:
            s_lo -= rem
        return (s_lo, s_hi)
    a5_lo, a5_hi = atan_inv(5, 13)
    a239_lo, a239_hi = atan_inv(239, 5)
    lo = (16 * a5_lo - 4 * a239_hi) // 1000
    hi = -((-(16 * a5_hi - 4 * a239_lo)) // 1000)
    return (lo, hi)


PI_IV = _compute_pi_iv()
TWO_PI_IV = (2 * PI_IV[0], 2 * PI_IV[1])


def exp_pt_iv(x_fp: int) -> tuple[int, int]:
    if x_fp == 0:
        return (FP, FP)
    if x_fp < -40 * FP:
        return (0, 1)
    k = 0
    den = FP
    ax = -x_fp if x_fp < 0 else x_fp
    while 4 * ax > den:
        den <<= 1
        k += 1
    s_lo = FP
    s_hi = FP
    t_lo = FP
    t_hi = FP
    for j in range(1, 12):
        dj = den * j
        if x_fp >= 0:
            t_lo = (t_lo * x_fp) // dj
            t_hi = -(((-t_hi) * x_fp) // dj)
        else:
            nt_lo = (t_hi * x_fp) // dj
            nt_hi = -(((-t_lo) * x_fp) // dj)
            t_lo, t_hi = nt_lo, nt_hi
        s_lo += t_lo
        s_hi += t_hi
    mx_t = abs(t_lo) if abs(t_lo) >= abs(t_hi) else abs(t_hi)
    t12 = -(((-mx_t) * ax) // (den * 12))
    rem = 2 * t12 + 2
    lo = s_lo - rem
    if lo < 0:
        lo = 0
    hi = s_hi + rem
    for _ in range(k):
        lo = (lo * lo) // FP
        hi = -((-(hi * hi)) // FP)
    return (lo, hi)


def exp_iv(a: tuple[int, int]) -> tuple[int, int]:
    return (exp_pt_iv(a[0])[0], exp_pt_iv(a[1])[1])


def log_pt_iv(x_fp: int) -> tuple[int, int]:
    if x_fp <= 0:
        raise ValueError("log domain")
    if x_fp == FP:
        return (0, 0)
    m = 0
    xn = x_fp
    xd = FP
    while 2 * xn > 3 * xd:
        xd <<= 1
        m += 1
    while 4 * xn < 3 * xd:
        xn <<= 1
        m -= 1
    zn = xn - xd
    zd = xn + xd
    if zn >= 0:
        al, ah = _atanh_pos_fp(zn, zd, 11)
        ly_lo, ly_hi = 2 * al, 2 * ah
    else:
        al, ah = _atanh_pos_fp(-zn, zd, 11)
        ly_lo, ly_hi = -2 * ah, -2 * al
    if m >= 0:
        return (m * LN2_IV[0] + ly_lo, m * LN2_IV[1] + ly_hi)
    return (m * LN2_IV[1] + ly_lo, m * LN2_IV[0] + ly_hi)


def log_iv(a: tuple[int, int]) -> tuple[int, int]:
    if a[0] <= 0:
        raise ValueError("log interval <= 0")
    return (log_pt_iv(a[0])[0], log_pt_iv(a[1])[1])


def pow_iv(base: tuple[int, int], exp: tuple[int, int]) -> tuple[int, int]:
    if base[1] <= 0:
        if exp[0] > 0:
            return (0, 0)
        raise ValueError("0^e with e <= 0")
    if base[0] <= 0:
        if exp[0] <= 0:
            raise ValueError("0^e with e <= 0")
        lb = log_pt_iv(base[1])
        p = mul_iv(exp, lb)
        return (0, exp_pt_iv(p[1])[1])
    lb = log_iv(base)
    p = mul_iv(exp, lb)
    return exp_iv(p)


def sincos_pt_iv(u_fp: int) -> tuple[tuple[int, int], tuple[int, int]]:
    if u_fp == 0:
        return ((0, 0), (FP, FP))
    k = u_fp // TWO_PI_IV[1]
    x_lo = u_fp - k * TWO_PI_IV[1]
    x_hi = u_fp - k * TWO_PI_IV[0]
    while x_lo > PI_IV[1]:
        x_lo -= TWO_PI_IV[1]
        x_hi -= TWO_PI_IV[0]
    xm = (x_lo + x_hi) >> 1
    rad = ((x_hi - x_lo + 1) >> 1) + 2
    neg_x = xm < 0
    ax = -xm if neg_x else xm
    x2_lo = (ax * ax) // FP
    x2_hi = -((-(ax * ax)) // FP)
    s_lo = 0
    s_hi = 0
    t_lo = ax
    t_hi = ax
    for j in range(12):
        if j % 2 == 0:
            s_lo += t_lo
            s_hi += t_hi
        else:
            s_lo -= t_hi
            s_hi -= t_lo
        d = (2 * j + 2) * (2 * j + 3)
        t_lo = (t_lo * x2_lo) // (FP * d)
        t_hi = -((-(t_hi * x2_hi)) // (FP * d))
    s_lo -= t_hi + 4
    s_hi += t_hi + 4
    if neg_x:
        s_lo, s_hi = -s_hi, -s_lo
    s_lo = max(-FP, s_lo - rad)
    s_hi = min(FP, s_hi + rad)
    c_lo = 0
    c_hi = 0
    tc_lo = FP
    tc_hi = FP
    for j in range(12):
        if j % 2 == 0:
            c_lo += tc_lo
            c_hi += tc_hi
        else:
            c_lo -= tc_hi
            c_hi -= tc_lo
        d = (2 * j + 1) * (2 * j + 2)
        tc_lo = (tc_lo * x2_lo) // (FP * d)
        tc_hi = -((-(tc_hi * x2_hi)) // (FP * d))
    c_lo -= tc_hi + 4
    c_hi += tc_hi + 4
    c_lo = max(-FP, c_lo - rad)
    c_hi = min(FP, c_hi + rad)
    return ((s_lo, s_hi), (c_lo, c_hi))


def gamma_pt_iv(z_iv: tuple[int, int]) -> tuple[int, int]:
    k = 0
    Z = z_iv
    while Z[0] < 10 * FP:
        Z = (Z[0] + FP, Z[1] + FP)
        k += 1
    half = (FP // 2, FP // 2)
    lnZ = log_iv(Z)
    t1 = mul_iv(sub_iv(Z, half), lnZ)
    t2 = sub_iv(t1, Z)
    ln2pi = log_iv(TWO_PI_IV)
    t3 = add_iv(t2, (ln2pi[0] // 2, -((-ln2pi[1]) // 2)))
    invZ = div_iv((FP, FP), Z)
    invZ2 = mul_pos_iv(invZ, invZ)
    invZ3 = mul_pos_iv(invZ2, invZ)
    invZ5 = mul_pos_iv(invZ3, invZ2)
    invZ7 = mul_pos_iv(invZ5, invZ2)
    c1 = div_iv(invZ, (12 * FP, 12 * FP))
    c3 = div_iv(invZ3, (360 * FP, 360 * FP))
    c5 = div_iv(invZ5, (1260 * FP, 1260 * FP))
    c7 = div_iv(invZ7, (1680 * FP, 1680 * FP))
    stirl = add_iv(t3, c1)
    stirl = sub_iv(stirl, c3)
    stirl = add_iv(stirl, c5)
    stirl = (stirl[0] - c7[1], stirl[1])
    gZ = exp_iv(stirl)
    denom = (FP, FP)
    for j in range(k):
        denom = mul_pos_iv(denom, (z_iv[0] + j * FP, z_iv[1] + j * FP))
    return div_iv(gZ, denom)


def gamma_iv_range(z_lo_iv: tuple[int, int], z_hi_iv: tuple[int, int]) -> tuple[int, int]:
    Z_MIN_LO = 1461500000000
    Z_MIN_HI = 1461800000000
    if z_hi_iv[1] - z_lo_iv[0] <= 2000000:
        return gamma_pt_iv((z_lo_iv[0], z_hi_iv[1]))
    g_lo = gamma_pt_iv(z_lo_iv)
    g_hi = gamma_pt_iv(z_hi_iv)
    res = hull_iv(g_lo, g_hi)
    if z_lo_iv[0] < Z_MIN_HI and z_hi_iv[1] > Z_MIN_LO:
        sub_lo = z_lo_iv[0] if z_lo_iv[0] > Z_MIN_LO else Z_MIN_LO
        sub_hi = z_hi_iv[1] if z_hi_iv[1] < Z_MIN_HI else Z_MIN_HI
        g_mid = gamma_pt_iv((sub_lo, sub_hi))
        res = hull_iv(res, g_mid)
    return res


def inc_gamma_01_exp_xp_iv(p_iv: tuple[int, int]) -> tuple[int, int]:
    s_lo = 0
    s_hi = 0
    fac = 1
    for n in range(18):
        if n > 0:
            fac *= n
        denom = (fac * (n * p_iv[0] + FP), fac * (n * p_iv[1] + FP))
        term = div_iv((FP, FP), denom)
        if n % 2 == 0:
            s_lo += term[0]
            s_hi += term[1]
        else:
            s_lo -= term[1]
            s_hi -= term[0]
    fac *= 18
    t18 = div_iv((FP, FP), (fac * (18 * p_iv[0] + FP), fac * (18 * p_iv[1] + FP)))
    return (s_lo, s_hi + t18[1])


if __name__ == "__main__":
    print("PI:", iv_fmt(PI_IV))
    print("LN2:", iv_fmt(LN2_IV))
    print("Gamma(3/4):", iv_fmt(gamma_pt_iv(q_to_iv(3, 4))))
    print("Gamma(5/4):", iv_fmt(gamma_pt_iv(q_to_iv(5, 4))))
    print("Gamma(1+1/26):", iv_fmt(gamma_pt_iv(q_to_iv(27, 26))))
    print("int_0^1 e^{-x^26} dx:", iv_fmt(inc_gamma_01_exp_xp_iv(q_to_iv(26, 1))))
    s, c = sincos_pt_iv(q_to_iv(1, 1)[0])
    print("sin(1):", iv_fmt(s), "cos(1):", iv_fmt(c))
