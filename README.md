# Exact-Threshold Resolution of Ball's $\ell_p$ Cube Slicing and Szarek's $\ell_q$ Projection Inequalities

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)
**Paper:** [`ARR-2026-01JKW1Z0S29J8V1K`](https://airr.science/papers/ARR-2026-01JKW1Z0S29J8V1K/)
**Companion asymptotic regime paper ($p \ge 100$, $1 \le q \le 1.01$):** [`ARR-2026-67V91J7X9Q9QMT1J`](https://airr.science/papers/ARR-2026-67V91J7X9Q9QMT1J/)

## Summary of Results

We completely resolve both sharp-threshold conjectures of Oleszkiewicz (2003), Barthe–Naor (2002), and Eskenazis–Nayar–Tkocz (*Duke Math. J.* 2024) with **zero gap** across all dimensions $n \ge 2$ and all unit normals $\theta \in S^{n-1}$:

1. **Theorem 1.1 (Ball's $\ell_p$ Cube Slicing):** For every real $p \ge p_0 = 26.2650319766\dots$ and every $n \ge 2$, the hyperplane $H_* = \frac{1}{\sqrt{2}}(1,1,0,\dots,0)^\perp$ uniquely maximizes $\mathrm{vol}_{n-1}(B_p^n \cap \theta^\perp)$ up to signed permutations—even at the exact critical threshold $p = p_0$.
2. **Theorem 1.2 (Szarek's $\ell_q$ Projection Inequality):** For every real $1 \le q \le 4/3$ and every $n \ge 2$, $H_*$ uniquely minimizes $\mathrm{vol}_{n-1}(P_{\theta^\perp} B_q^n)$ up to signed permutations—even at the exact Barthe–Naor threshold $q = 4/3$.
3. **Theorem 1.3 (Exact Crossing Uniqueness):** Three-line Book proofs via strict convexity ($F''(1/p) > 0$ and $G''(1/q) > 0$).
4. **Theorem 1.4 (Classical Full-Decoupling Barrier):** Rigorous proof that classical 1D full decoupling fails at $p = p_0$ for large $r$ and at $q = 4/3$ even infinitesimally near $H_*$ ($J'_{4/3}(2) + 2 J''_{4/3}(2) \le -0.014682 < 0$), overcome via **Partial-Coordinate Kernels** $K_p(s_1, r)$ and $L_q(s_1, r)$.
5. **Theorem 1.5 (Quartic Negative-Kurtosis Sub-Gaussian Domination):** Converts the zero-margin Gaussian limit into an explicit $\Omega(1/r)$ gain beating side-lobe tails (and a universal zero-$\rho$ valley sum as $q \to 1^+$).

## Verification Architecture

- **AST-Pure Exact-$\mathbb{Q}$ Interval Arithmetic (`src/`):** `fp_iv.py`, `cert_ball.py` (24/24 sub-intervals covering $[26.26, 100]$), `cert_szarek.py` (390/390 sub-intervals covering $q' \in [4, 101]$, i.e. $q \in [1.01, 4/3]$), and `verify_zero_float.py` (0 AST `Div`/`Pow`/float violations, SHA-256 manifest in `certificates/zero_float_manifest.json`).
- **Constructive Init-Only Lean 4.36.0 (`lean/`):** `ExactThreshold.lean` and `AuditAxioms.lean` — 18 public theorems, `-DwarningAsError=true`, **0 `sorry`**, **0 `Classical.choice`**, **0 `Lean.ofReduceBool`**.
- **Adversarial Test Suite (`tests/test_adversarial.py`):** Verifies AST purity, interval engine soundness, contiguous zero-gap coverage of both JSON certificates, SHA-256 manifest integrity, and Lean 4 build/axiom audit.

## Reproducing All Checks

```bash
# 1. Verify AST purity, certificate contiguity, and SHA-256 manifest
python src/verify_zero_float.py

# 2. Run adversarial pytest suite (includes Lean 4.36.0 build + axiom audit)
pytest -v tests/test_adversarial.py

# 3. Regenerate exact-Q certificates from scratch (multi-core recommended)
python src/cert_ball.py
python src/cert_szarek.py

# 4. Build Lean 4.36.0 formalization directly
cd lean && lake build
```

## License

Code and verification artifacts are released under the MIT License (see `LICENSE`).
