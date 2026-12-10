#!/usr/bin/env python3
"""Populate paper/paper.tex with exact verbatim summary rows from szarek_certificate.json and zero_float_manifest.json."""
import json
import pathlib
from fractions import Fraction

FP = 10**12


def parse_qp_interval(s: str) -> tuple[Fraction, Fraction]:
    s = s.strip().strip("[]")
    a, b = [x.strip() for x in s.split(",")]
    return Fraction(a), Fraction(b)


def fmt_fp(val: int) -> str:
    sign = "-" if val < 0 else ""
    av = abs(val)
    # Show 6 decimals (or scientific if < 1e-4)
    if 0 < av < 10**8:
        # exact integer scaled
        # e.g., 2745919 / 1e12 = 2.75e-6
        sci = f"{av / FP:.2e}"
        mant, exp = sci.split("e")
        return f"${sign}{mant}\\times 10^{{{int(exp)}}}$"
    # round down for positive min margins (conservative!)
    scaled = av // 10**6
    whole = scaled // 10**6
    frac = scaled % 10**6
    return f"${sign}{whole}.{frac:06d}$"


def main():
    sz = json.loads(pathlib.Path("certificates/szarek_certificate.json").read_text(encoding="utf-8"))
    man = json.loads(pathlib.Path("certificates/zero_float_manifest.json").read_text(encoding="utf-8"))
    subs = sz["subintervals"]
    n_tot = len(subs)
    n_reg2 = sum(1 for r in subs if r["regime"] == 2)
    n_reg1 = sum(1 for r in subs if r["regime"] == 1)

    bands = [
        (Fraction(4), Fraction(46, 10), 2, r"$[4.0,\; 4.6]$"),
        (Fraction(46, 10), Fraction(6), 2, r"$[4.6,\; 6.0]$"),
        (Fraction(6), Fraction(10), 2, r"$[6.0,\; 10.0]$"),
        (Fraction(10), Fraction(155, 10), 2, r"$[10.0,\; 15.5]$"),
        (Fraction(155, 10), Fraction(22), 1, r"$[15.5,\; 22.0]$"),
        (Fraction(22), Fraction(40), 1, r"$[22.0,\; 40.0]$"),
        (Fraction(40), Fraction(70), 1, r"$[40.0,\; 70.0]$"),
        (Fraction(70), Fraction(101), 1, r"$[70.0,\; 101.0]$"),
    ]
    rows = []
    covered = 0
    for lo, hi, reg, label in bands:
        grp = [r for r in subs if r["regime"] == reg and lo <= parse_qp_interval(r["qp_interval"])[0] < hi]
        covered += len(grp)
        assert grp, f"Empty band {label}"
        max_r0 = max(r["R0"] for r in grp)
        min_1b = min(r["min_1b_diff"] for r in grp)
        min_corner = min(r["min_corner"] for r in grp)
        min_lmid = min(r["min_L_mid"] for r in grp)
        min_ltail = min(r["min_L_tail"] for r in grp)
        reg_str = "II" if reg == 2 else "I"
        rows.append(
            f"{label} & {reg_str} & ${len(grp)}$ & ${max_r0}$ & "
            f"{fmt_fp(min_1b)} & {fmt_fp(min_corner)} & {fmt_fp(min_lmid)} & {fmt_fp(min_ltail)} \\\\"
        )
    assert covered == n_tot, f"Band sum {covered} != {n_tot}"

    man_sha = man.get("manifest_sha256", "")[:16] + "..."
    tex_path = pathlib.Path("paper/paper.tex")
    tex = tex_path.read_text(encoding="utf-8")
    tex = tex.replace("%%SZAREK_COUNT%%", str(n_tot))
    tex = tex.replace("%%SZAREK_REG2_COUNT%%", str(n_reg2))
    tex = tex.replace("%%SZAREK_REG1_COUNT%%", str(n_reg1))
    tex = tex.replace("%%SZAREK_TABLE_ROWS%%", "\n".join(rows))
    tex = tex.replace("%%MANIFEST_SHA%%", man_sha)
    assert "%%" not in tex, "Unreplaced placeholder in paper/paper.tex!"
    tex_path.write_text(tex, encoding="utf-8")
    print(f"Populated paper/paper.tex: {n_tot} Szarek intervals (Reg II: {n_reg2}, Reg I: {n_reg1}), manifest={man_sha}")


if __name__ == "__main__":
    main()
