"""Empirical study of the b_m tail decay + unsigned baseline (from cached M=201 grid)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[0]))

from flint import arb, ctx
from gkcore.params import make_params
from gkcore.grid import load_grid
from gkcore.bseries2d import assemble_b_2d, rho_powers

ctx.prec = 256
P = make_params()
M = 201
grid, meta = load_grid(ROOT / "results" / "grid_M201.json")
b = assemble_b_2d(grid, M, M, M, P)

def fl(x):  # for display only
    return x.str(8, radius=False)

print("=== |b_m| envelope (high m) ===")
for m in range(121, 202, 10):
    print(f"  b_{m:3d} = {b[m].str(10, radius=False):>16}   m|b_m|={ (arb(m)*abs(b[m])).str(6, radius=False)}")

print("\n=== tail partial sums (signed-correct, from data) ===")
print(f"{'M0':>5} {'sum_{m in [M0,201]}|b_m|':>26} {'sum m|b_m|':>16}")
for M0 in (43, 81, 121, 161, 181, 191):
    s0 = arb(0); s1 = arb(0)
    for m in range(M0, M + 1, 2):
        t = abs(b[m]); s0 += t; s1 += arb(m) * t
    print(f"{M0:>5} {s0.str(6, radius=False):>26} {s1.str(6, radius=False):>16}")

# decay ratio of the partial-sum increments (how fast does the tail shrink?)
print("\n=== |b_m| at top, ratio b_{m}/b_{m-20} ===")
for m in range(161, 202, 10):
    r = abs(b[m]) / abs(b[m-20])
    print(f"  |b_{m}|/|b_{m-20}| = {r.str(4, radius=False)}   (=> per-step ~ {(r ** (arb(1)/arb(20))).str(4, radius=False)})")

# === unsigned baseline U(M0): (pi/2) sum_{a,b} A^2 * sum_{j>M0-b}|[t^j]rho^a| ===
print("\n=== unsigned tail baseline U(M0) (NO cancellation) ===")
powers = rho_powers(P, M, M)
abs_rho_tailmass = {}  # (a) -> list over cut of sum_{j>cut}|coeff|
# precompute |coeff| prefix-from-top for each rho^a
for M0 in (121, 161, 201):
    U = arb(0)
    for (a, bb), A in grid.items():
        rp = powers[a]
        # sum_{j > M0 - bb} |rp[j]|
        lo = M0 - bb + 1
        s = arb(0)
        for j in range(max(lo, 0), M + 1):
            s += abs(rp[j])
        U += (A * A) * s
    U *= arb.pi() / arb(2)
    print(f"  U({M0}) = {U.str(6, radius=False)}   (unsigned; cf actual tail ~ tiny)")
