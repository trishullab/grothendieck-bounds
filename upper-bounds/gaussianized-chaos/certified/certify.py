"""Full certified chain (Stage A): head + scalar-Sobolev tail + Wiener contraction.

K_G <= pi/(2 gamma), rigorous GIVEN the single scalar inequality B_4 <= (bound),
where B_4^2 = sum_{m odd} m^8 b_m^2 = ||D^4 H||^2_{L2(circle)}.  The exact head of
B_4^2 (computed here) shows B_4 ~ 0.913, so any of the loose bounds below is sound;
Stage B (Price/Sobolev) certifies B_4 <= 20 from first principles.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
sys.path.insert(0, str(ROOT.parents[0]))

from flint import arb, ctx
from gkcore.params import make_params
from gkcore.grid import load_grid
from gkcore.bseries2d import assemble_b_2d
from gkcore.sobolev_tail import cs_tail_bounds, b4_sq_head, odd_power_sum_tail
from gkcore.wiener import certify_simple, max_gamma_simple, rho_star, kg_krivine

ctx.prec = 256
P = make_params()
M = 251
grid, meta = load_grid(ROOT.parents[0] / "theorem-cubic-quintic" / "grid_M251.json")
b = assemble_b_2d(grid, M, M, M, P)

b1 = b[1]

def head(lo, hi, w1=False):
    s = arb(0)
    for m in range(lo, hi + 1, 2):
        t = abs(b[m]); s += arb(m) * t if w1 else t
    return s

# exact B_4 head (evidence)
B4sq = b4_sq_head(b, M)
print(f"b_1                        = {b1.str(18)}")
print(f"B_4^2 head (m<=201)        = {B4sq.str(12)}   ->  B_4 ~ {B4sq.sqrt().str(8)}")
print(f"CS factor (m>81)^-8 ^1/2   = {odd_power_sum_tail(81,8).sqrt().str(12)}  [user 5.3491693e-8]")
print(f"CS factor (m>81)^-6 ^1/2   = {odd_power_sum_tail(81,6).sqrt().str(12)}  [user 5.1916331e-6]")
print()

rs = rho_star(); kriv = kg_krivine()
print(f"rho_*   = {rs.str(14)}   Krivine K_G = {kriv.str(14)}\n")

for (Ncut, B4bound, label) in [(81, "20", "head<=81, B_4<=20 (user loose)"),
                               (81, "8", "head<=81, B_4<=8"),
                               (201, "20", "head<=201, B_4<=20"),
                               (201, "1", "head<=201, B_4<=1 (near exact ~0.913)")]:
    Bs = arb(B4bound)
    T0, T1 = cs_tail_bounds(Bs, Ncut, s=4)
    eta0 = head(3, Ncut) + T0
    eta1 = head(3, Ncut, True) + T1
    g = max_gamma_simple(b1, eta0, eta1, ndigits=9)
    if g is None:
        print(f"[{label}] FAIL (contraction)"); continue
    cert = certify_simple(b1, eta0, eta1, g)
    print(f"[{label}]")
    print(f"    T0(tail eta0) <= {T0.upper().str(6)}   T1(tail eta1) <= {T1.upper().str(6)}")
    print(f"    eta0 <= {eta0.upper().str(10)}   eta1 <= {eta1.upper().str(10)}")
    print(f"    gamma = {g.str(12)}   passes={cert.passes}")
    print(f"    K_G <= {cert.kg_upper.upper().str(14)}   improvement >= {cert.improvement.lower().str(6)}\n")

# ---- headline certificate: B_3 route (cleaner to prove; sup_theta S < 350) ----
import json
from gkcore.sobolev_tail import b4_sq_head  # generic m^8; B_3 uses m^6 below
Ncut, B3bound = M, "24"
# B_3^2 head = sum m^6 b_m^2
B3sq = arb(0)
for m in range(1, M + 1, 2):
    B3sq += (arb(m) ** 6) * (b[m] * b[m])
Bs = arb(B3bound)
T0, T1 = cs_tail_bounds(Bs, Ncut, s=3)
eta0 = head(3, Ncut) + T0
eta1 = head(3, Ncut, True) + T1
g = max_gamma_simple(b1, eta0, eta1, ndigits=9)
cert = certify_simple(b1, eta0, eta1, g)
out = {
    "scheme": "gaussianized_3_5_reservoir",
    "method": "2D reduction + Wiener contraction (Thm 6.2) + scalar-Sobolev tail (B_3)",
    "prec_bits": 256, "M_head": Ncut,
    "b1_lower": b1.lower().str(30),
    f"head_eta0_3_to_{Ncut}": head(3, Ncut).upper().str(30),
    f"head_eta1_3_to_{Ncut}": head(3, Ncut, True).upper().str(30),
    "B3_sq_head": B3sq.upper().str(30), "B3_numeric": B3sq.sqrt().upper().str(20),
    "B3_hypothesis": B3bound,
    "B3_reduction": "B_3 = ||D^3 H||_{L2(circle)} <= (pi/sqrt6) sqrt(sup_theta S(theta)); proved by sup_theta S < 350 (numerically 314), S = ||Phi_3||^2 + 4||dxdy Phi_3||^2, combined-kernel Phi_3.",
    "tail_T0_upper": T0.upper().str(30), "tail_T1_upper": T1.upper().str(30),
    "eta0_upper": eta0.upper().str(30), "eta1_upper": eta1.upper().str(30),
    "gamma": g.str(20), "rho_star": rs.str(30),
    "gamma_gt_rho_star": bool(cert.gamma_gt_rho_star),
    "ball_ok_gamma_plus_eta0_lt_b1": bool(cert.ball_ok),
    "contraction_ok_eta1_lt_b1": bool(cert.contraction_ok),
    "KG_upper": cert.kg_upper.upper().str(30),
    "KG_krivine": kriv.str(30),
    "improvement_lower": cert.improvement.lower().str(30),
    "passes_conditional_on_B3_le_24": bool(cert.passes),
}
(ROOT / "certified" / "certificate.json").write_text(json.dumps(out, indent=2))
print(f"\nwrote certificate.json:  K_G <= {cert.kg_upper.upper().str(14)} "
      f"(conditional on B_3 <= 24; B_3 ~ {B3sq.sqrt().str(6)})")
