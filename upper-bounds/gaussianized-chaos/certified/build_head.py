"""Compute + cache the certified A-grid and head b-series; report head sums.

Usage:  python build_head.py [M] [prec] [workers]
Writes results/grid_M{M}.json and prints certified head diagnostics.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
sys.path.insert(0, str(ROOT.parents[0]))

from flint import arb, ctx
from gkcore.params import make_params, ETA, S3, S5
from gkcore.grid import compute_grid, save_grid, load_grid
from gkcore.bseries2d import assemble_b_2d
from gkcore.wiener import certify_simple, max_gamma_simple, rho_star, kg_krivine

M = int(sys.argv[1]) if len(sys.argv) > 1 else 201
prec = int(sys.argv[2]) if len(sys.argv) > 2 else 256
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 96
ctx.prec = prec
P = make_params()

cache = ROOT / "results" / f"grid_M{M}.json"
if cache.exists():
    grid, meta = load_grid(cache)
    print(f"loaded {len(grid)} A-entries from {cache.name}")
else:
    t0 = time.time()
    grid = compute_grid(M, M, L=18, prec=prec, workers=workers)
    print(f"computed A-grid {len(grid)} in {time.time()-t0:.1f}s")
    save_grid(grid, cache, meta={"M": M, "prec": prec, "L": 18,
                                 "eta": ETA, "s3": S3, "s5": S5})
    print(f"saved {cache.name}")

t0 = time.time()
b = assemble_b_2d(grid, M, M, M, P)
print(f"assembled b_m (m<=M) in {time.time()-t0:.1f}s\n")

def s_abs(lo, hi, weight1=False):
    s = arb(0)
    for m in range(lo, hi + 1, 2):
        t = abs(b[m])
        s += (arb(m) * t) if weight1 else t
    return s

b1 = b[1]
eta0_341 = s_abs(3, 41)
eta1_341 = s_abs(3, 41, True)
eta0_43M = s_abs(43, M)
eta1_43M = s_abs(43, M, True)
eta0_head = eta0_341 + eta0_43M
eta1_head = eta1_341 + eta1_43M

print(f"b_1                      = {b1.str(18)}")
print(f"  lower > 0.88157380 ?   {b1.lower() > arb('0.88157380')}")
print(f"eta0(3..41)              = {eta0_341.str(14)}   [paper 1.1327912165e-5]")
print(f"eta1(3..41)              = {eta1_341.str(14)}   [paper 1.5733308370e-4]")
print(f"eta0(43..{M})            = {eta0_43M.upper().str(8)}   [paper 43..201 9.93e-10]")
print(f"eta1(43..{M})            = {eta1_43M.upper().str(8)}   [paper 43..201 5.22e-8]")
print(f"eta0_head(3..{M})        = {eta0_head.str(14)}")
print(f"eta1_head(3..{M})        = {eta1_head.str(14)}\n")

# --- simple contraction with PLACEHOLDER tail bounds (to be proven separately) ---
for (tl, td, label) in [("0", "0", "tail=0 (head-only, NOT yet rigorous)"),
                        ("2e-6", "2e-4", "user strong target"),
                        ("1e-8", "1.5e-6", "tight target")]:
    eta0 = eta0_head + arb(tl)
    eta1 = eta1_head + arb(td)
    g = max_gamma_simple(b1, eta0, eta1, ndigits=9)
    if g is None:
        print(f"[{label}] contraction fails"); continue
    cert = certify_simple(b1, eta0, eta1, g)
    print(f"[{label}]  tail_l1={tl}, tail_d1={td}")
    print(f"    gamma          = {g.str(12)}   (rho_*={rho_star().str(12)})")
    print(f"    passes={cert.passes}  K_G <= {cert.kg_upper.upper().str(14)}"
          f"   improvement >= {cert.improvement.lower().str(6)}")
