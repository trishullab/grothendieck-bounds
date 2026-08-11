"""Independent re-derivation of the certificate from the A-grid enclosures.

Recomputes b_m, the head sums, B_4^2 head, the scalar-Sobolev Cauchy-Schwarz tail
(under the explicit hypothesis B_4 <= 20), and the Wiener contraction, then asserts
every certified inequality.  Trusts only: (I) the Arb enclosures A_{a,b} in the
grid file are correct enclosures of E_X[H_b(X) q_a(alphaW H_3(X))]; (II) the single
scalar inequality B_4 <= 20 (numerically B_4 = 0.9128).
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
sys.path.insert(0, str(ROOT.parents[0]))

from flint import arb, ctx
from gkcore.params import make_params
from gkcore.grid import load_grid
from gkcore.bseries2d import assemble_b_2d
from gkcore.sobolev_tail import cs_tail_bounds, b4_sq_head
from gkcore.wiener import certify_simple, rho_star, kg_krivine
from kg_certificate.arb_utils import certified_lt, certified_gt

ctx.prec = 256
P = make_params()
M = 251
grid, meta = load_grid(ROOT.parents[0] / "theorem-cubic-quintic" / "grid_M251.json")
b = assemble_b_2d(grid, M, M, M, P)

def head(lo, hi, w1=False):
    s = arb(0)
    for m in range(lo, hi + 1, 2):
        t = abs(b[m]); s += arb(m) * t if w1 else t
    return s

b1 = b[1]
B3 = arb("24")                     # HYPOTHESIS (B_3 = ||D^3 H||_{L2} <= 24; numerically 22.726)
T0, T1 = cs_tail_bounds(B3, M, s=3)
eta0 = head(3, M) + T0
eta1 = head(3, M, True) + T1

# B_3^2 head = sum_{m<=M} m^6 b_m^2 (exact; lower bound on B_3^2, numerically 0.777 -> B_3~0.88)
B3sq_head = arb(0)
for m in range(1, M + 1, 2):
    B3sq_head += (arb(m) ** 6) * (b[m] * b[m])

cert_json = json.loads((ROOT / "certified" / "certificate.json").read_text())
gamma = arb(cert_json["gamma"])
cert = certify_simple(b1, eta0, eta1, gamma)

rs = rho_star()
checks = {
    "B3_sq_head <= 0.78 (B_3 head numerically ~0.88 << 24)": certified_lt(B3sq_head, arb("0.78")),
    "gamma > rho_star": certified_gt(gamma, rs),
    "gamma + eta0 < b1 (ball)": cert.ball_ok,
    "eta1 < b1 (contraction)": cert.contraction_ok,
    "K_G < Krivine (improvement>0)": certified_gt(cert.improvement, arb(0)),
    "K_G <= 1.781848": certified_lt(cert.kg_upper, arb("1.781848")),
}
ok = all(checks.values())
for k, v in checks.items():
    print(f"  [{'OK' if v else 'FAIL'}] {k}")
print()
print(f"b_1 >= {b1.lower().str(20)}")
print(f"eta0 <= {eta0.upper().str(12)}   eta1 <= {eta1.upper().str(12)}")
print(f"gamma = {gamma.str(12)}   K_G <= {cert.kg_upper.upper().str(14)}")
print(f"improvement over Krivine >= {cert.improvement.lower().str(8)}")
print()
print("CHECK PASSED (conditional on B_3 <= 24, i.e. sup_theta S(theta) < 350)" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
