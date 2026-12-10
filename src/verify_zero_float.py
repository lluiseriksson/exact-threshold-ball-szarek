"""
Unified AST-pure Zero-Float Exact-Q Verification Harness & Manifest Generator
for Zero-Gap Exact-Threshold Resolution of Ball's l_p Cube Slicing (p >= p_0)
and Szarek's l_q Projection (1 <= q <= 4/3) Conjectures.

Author: Lluis Eriksson (Independent Researcher, Ostersund, Sweden)
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys

FORBIDDEN_IMPORTS = {"math", "numpy", "scipy", "mpmath", "decimal", "fractions", "cmath", "statistics"}
FORBIDDEN_CALLS = {"float", "complex", "round"}


def audit_zero_float_ast(filepath: str) -> dict:
    """C01: Strict AST purity audit guaranteeing zero floats, zero binary /, zero **, zero float imports."""
    with open(filepath, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=filepath)
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            violations.append(f"line {node.lineno}: float/complex literal {node.value!r}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Pow)):
            # Allow division ONLY inside debug f-string formatting? NO -- ZERO binary / or ** anywhere in code!
            violations.append(f"line {node.lineno}: forbidden binary operator {type(node.op).__name__}")
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Div, ast.Pow)):
            violations.append(f"line {node.lineno}: forbidden augassign {type(node.op).__name__}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    violations.append(f"line {node.lineno}: forbidden import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                violations.append(f"line {node.lineno}: forbidden from-import {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                violations.append(f"line {node.lineno}: forbidden call {node.func.id}()")
    sha256 = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return {
        "file": os.path.basename(filepath),
        "sha256": sha256,
        "lines": len(src.splitlines()),
        "violations": violations,
        "ast_pure": len(violations) == 0,
    }


def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    root_dir = os.path.dirname(src_dir)
    cert_dir = os.path.join(root_dir, "certificates")
    os.makedirs(cert_dir, exist_ok=True)

    # 1. C01 Strict AST audit of all core exact-Q verification modules
    core_files = [
        os.path.join(src_dir, "fp_iv.py"),
        os.path.join(src_dir, "cert_ball.py"),
        os.path.join(src_dir, "cert_szarek.py"),
        os.path.join(src_dir, "verify_zero_float.py"),
    ]
    ast_reports = [audit_zero_float_ast(p) for p in core_files]
    for rep in ast_reports:
        if not rep["ast_pure"]:
            print(f"AST AUDIT FAILED for {rep['file']}:", rep["violations"][:10], flush=True)
            sys.exit(1)
        print(f"C01 AST PURE: {rep['file']} ({rep['lines']} lines, sha256={rep['sha256'][:16]}...)", flush=True)

    # 2. Verify Ball & Szarek JSON certificates exist and are 100% ok
    ball_path = os.path.join(cert_dir, "ball_certificate.json")
    szarek_path = os.path.join(cert_dir, "szarek_certificate.json")
    if not os.path.exists(ball_path) or not os.path.exists(szarek_path):
        print("Certificates missing; run src/cert_ball.py and src/cert_szarek.py first.", flush=True)
        sys.exit(1)

    with open(ball_path, "r", encoding="utf-8") as f:
        ball_cert = json.load(f)
    with open(szarek_path, "r", encoding="utf-8") as f:
        szarek_cert = json.load(f)

    assert ball_cert["p0_bracket"]["ok"] is True
    assert all(r["ok"] is True for r in ball_cert["subintervals"])
    assert szarek_cert["s0_crossing_barrier"]["ok"] is True
    assert all(r["ok"] is True for r in szarek_cert["subintervals"])

    manifest = {
        "schema": "airr-exact-q-certificate-manifest-v1",
        "c01_ast_audit": ast_reports,
        "ball_summary": {
            "p0_bracket": ball_cert["p0_bracket"],
            "n_subintervals": len(ball_cert["subintervals"]),
            "range": "[2626/100, 100]",
            "certificate_sha256": sha256_file(ball_path),
        },
        "szarek_summary": {
            "s0_crossing_barrier": szarek_cert["s0_crossing_barrier"],
            "n_subintervals": len(szarek_cert["subintervals"]),
            "n_regime2": sum(1 for r in szarek_cert["subintervals"] if r["regime"] == 2),
            "n_regime1": sum(1 for r in szarek_cert["subintervals"] if r["regime"] == 1),
            "range_qp": "[4, 101]",
            "range_q": "[101/100, 4/3]",
            "certificate_sha256": sha256_file(szarek_path),
        },
        "all_verified": True,
    }
    manifest_path = os.path.join(cert_dir, "zero_float_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"UNIFIED MANIFEST WRITTEN: {manifest_path}", flush=True)
    print(f"  Ball   [26.26, 100]:   {manifest['ball_summary']['n_subintervals']} sub-intervals ALL PASS", flush=True)
    print(f"  Szarek [1.01, 4/3]:    {manifest['szarek_summary']['n_subintervals']} sub-intervals ALL PASS", flush=True)


if __name__ == "__main__":
    main()
