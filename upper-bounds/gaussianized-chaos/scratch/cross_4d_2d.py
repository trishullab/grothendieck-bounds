"""Decisive cross-check: b_m via the 2D reduction vs the independent 4D C_{a,b,k} formula."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flint import arb, ctx
from gkcore.params import make_params
from gkcore.ab import A_ab
from gkcore.bseries2d import assemble_b_2d
from gkcore.cabk import C_abk_rot
from gkcore.bseries import needed_triples, assemble_b as assemble_b_4d

ctx.prec = 220
P = make_params()
M = 5

# --- 2D reduction ---
t0 = time.time()
A = {(a, b): A_ab(a, b, P, L=16, prec=220) for a in range(M+1) for b in range(M+1) if (a+b) % 2}
b2d = assemble_b_2d(A, M, M, M, P)
print(f"2D: {len(A)} A_ab in {time.time()-t0:.1f}s")

# --- 4D formula (independent) ---
t0 = time.time()
C = {t: C_abk_rot(*t, P, L=16, prec=220) for t in needed_triples(M)}
b4d = assemble_b_4d(C, M, P)
print(f"4D: {len(C)} C_abk in {time.time()-t0:.1f}s\n")

for m in (1, 3, 5):
    ok = b2d[m].overlaps(b4d[m])
    print(f"b_{m}:  2D={b2d[m].str(18):>26}   4D={b4d[m].str(18):>26}   overlap={ok}")
