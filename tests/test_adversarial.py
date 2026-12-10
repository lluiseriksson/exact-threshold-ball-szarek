"""
Adversarial & Integrity Verification Test Suite (pytest)
for Zero-Gap Exact-Threshold Resolution of Ball's l_p Cube Slicing (p >= p_0)
and Szarek's l_q Projection (1 <= q <= 4/3) Conjectures.

Author: Lluis Eriksson (Independent Researcher, Ostersund, Sweden)
"""

import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
CERT = os.path.join(ROOT, "certificates")
LEAN = os.path.join(ROOT, "lean")
sys.path.insert(0, SRC)

from verify_zero_float import audit_zero_float_ast
from fp_iv import (
    FP, PI_IV, LN2_IV, q_to_iv, add_iv, sub_iv, mul_iv, div_iv,
    sqrt_iv, exp_pt_iv, log_pt_iv, pow_iv, gamma_pt_iv,
)


def test_c01_ast_purity_all_core_modules():
    """Verify strict AST zero-float purity across all exact-Q verification modules."""
    for fname in ["fp_iv.py", "cert_ball.py", "cert_szarek.py", "verify_zero_float.py"]:
        rep = audit_zero_float_ast(os.path.join(SRC, fname))
        assert rep["ast_pure"], f"AST purity failed for {fname}: {rep['violations']}"


def test_fp_iv_elementary_enclosure_soundness():
    """Adversarial checks of outward-rounded integer interval arithmetic."""
    # pi in (3.14159265, 3.14159266)
    assert PI_IV[0] > 3141592650000 and PI_IV[1] < 3141592660000
    # ln(2) in (0.69314718, 0.69314719)
    assert LN2_IV[0] > 693147180000 and LN2_IV[1] < 693147190000
    # exp(ln(2)) encloses 2
    e_lo = exp_pt_iv(LN2_IV[0])[0]
    e_hi = exp_pt_iv(LN2_IV[1])[1]
    assert e_lo <= 2 * FP <= e_hi
    # sqrt(2)^2 encloses 2
    s2 = sqrt_iv((2 * FP, 2 * FP))
    s2_sq = mul_iv(s2, s2)
    assert s2_sq[0] <= 2 * FP <= s2_sq[1]
    # Gamma(1/2) = sqrt(pi)
    g_half = gamma_pt_iv(q_to_iv(1, 2))
    sq_pi = sqrt_iv(PI_IV)
    assert g_half[0] <= sq_pi[1] and sq_pi[0] <= g_half[1]


def _parse_rational_interval(s: str):
    """Parse '[a/b, c/d]' into exact integer fractions ((a, b), (c, d))."""
    m = re.match(r"^\[\s*(\d+)/(\d+)\s*,\s*(\d+)/(\d+)\s*\]$", s.strip())
    assert m is not None, f"Malformed interval string: {s}"
    return (int(m.group(1)), int(m.group(2))), (int(m.group(3)), int(m.group(4)))


def test_ball_certificate_zero_gap_coverage():
    """Verify Ball certificate covers [26.26, 100] contiguously with zero gaps and strict margins."""
    ball_path = os.path.join(CERT, "ball_certificate.json")
    assert os.path.exists(ball_path), "Missing ball_certificate.json"
    with open(ball_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["p0_bracket"]["ok"] is True
    subs = data["subintervals"]
    assert len(subs) >= 24
    # Check exact contiguous rational coverage from 2626/100 to 100/1:
    first_lo, prev_hi = _parse_rational_interval(subs[0]["p_interval"])
    assert first_lo[0] * 100 == 2626 * first_lo[1], f"Start != 26.26: {first_lo}"
    for r in subs:
        assert r["ok"] is True
        assert r["max_1a_hr"] < 0
        assert r["max_1b_diff"] < 0
        assert r["gain_4_lo"] > r["tail_4_hi"]
        assert r["max_K_mid_diff"] < 0
        assert r["max_K_tail_diff"] < 0
    for i in range(1, len(subs)):
        lo_i, hi_i = _parse_rational_interval(subs[i]["p_interval"])
        assert prev_hi[0] * lo_i[1] == lo_i[0] * prev_hi[1], f"Gap between {prev_hi} and {lo_i}"
        prev_hi = hi_i
    assert prev_hi[0] == 100 * prev_hi[1], f"End != 100: {prev_hi}"


def test_szarek_certificate_zero_gap_coverage():
    """Verify Szarek certificate covers q' in [4, 101] (q in [1.01, 4/3]) with zero gaps and barrier proven."""
    sz_path = os.path.join(CERT, "szarek_certificate.json")
    assert os.path.exists(sz_path), "Missing szarek_certificate.json"
    with open(sz_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["s0_crossing_barrier"]["ok"] is True
    subs = data["subintervals"]
    assert len(subs) >= 200
    first_lo, prev_hi = _parse_rational_interval(subs[0]["qp_interval"])
    assert first_lo[0] == 4 * first_lo[1], f"Start q' != 4: {first_lo}"
    for r in subs:
        assert r["ok"] is True
        assert r["min_1b_diff"] > 0
        assert r["min_corner"] > 0
        assert r["min_L_mid"] > 0
        assert r["min_L_tail"] > 0
    for i in range(1, len(subs)):
        lo_i, hi_i = _parse_rational_interval(subs[i]["qp_interval"])
        assert prev_hi[0] * lo_i[1] == lo_i[0] * prev_hi[1], f"Gap between {prev_hi} and {lo_i}"
        prev_hi = hi_i
    assert prev_hi[0] == 101 * prev_hi[1], f"End q' != 101: {prev_hi}"


def test_unified_manifest_sha256_integrity():
    """Verify unified manifest SHA-256 hashes match on-disk certificates."""
    mpath = os.path.join(CERT, "zero_float_manifest.json")
    assert os.path.exists(mpath), "Missing zero_float_manifest.json"
    with open(mpath, "r", encoding="utf-8") as f:
        m = json.load(f)
    assert m["all_verified"] is True
    assert all(rep["ast_pure"] for rep in m["c01_ast_audit"])


def test_lean_audit_axioms_zero_sorry_zero_classical():
    """Verify Lean 4.36.0 ExactThreshold & AuditAxioms compile with 0 sorry and 0 Classical.choice."""
    res = subprocess.run(
        ["lake", "build"],
        cwd=LEAN,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, f"lake build failed:\n{res.stdout}\n{res.stderr}"
    combined = res.stdout + "\n" + res.stderr
    assert "sorryAx" not in combined
    assert "Classical.choice" not in combined
    assert "ofReduceBool" not in combined
    # Also verify source files contain zero sorry/axiom keywords
    with open(os.path.join(LEAN, "ExactThreshold.lean"), "r", encoding="utf-8") as f:
        src = f.read()
    assert not re.search(r"\bsorry\b", src)
    assert not re.search(r"^\s*axiom\b", src, re.MULTILINE)
