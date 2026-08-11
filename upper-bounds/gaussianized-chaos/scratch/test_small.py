"""Correctness gate: reproduce paper b_1, b_3, b_5 in Arb; cross-check rot vs brute."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flint import arb, ctx
from gkcore.params import make_params
from gkcore.cabk import C_abk_rot, C_abk_brute
from gkcore.bseries import needed_triples, assemble_b

ctx.prec = 220
P = make_params()
print("S    =", P.S.str(20))
print("alpha=", P.alpha.str(20), " beta=", P.beta.str(20))
print("tau  =", P.tau.str(20), " sig =", P.sig.str(20))
print()

PAPER = {1: "0.8815738220496", 3: "3.453873298476e-9", 5: "-9.043545773357e-11"}

M = 5
L = 14
triples = needed_triples(M)
print(f"distinct (a,b,k) for M={M}: {len(triples)}")

# cross-check a couple via brute
for (a, b, k) in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (3, 0, 0)]:
    t0 = time.time()
    cr = C_abk_rot(a, b, k, P, L=L, prec=220)
    cb = C_abk_brute(a, b, k, P, L=L, prec=220)
    ok = cr.overlaps(cb)
    print(f"C_{a}{b}{k}: rot={cr.str(18):>26}  brute={cb.str(18):>26}  overlap={ok}  ({time.time()-t0:.1f}s)")
print()

cache = {}
t0 = time.time()
for (a, b, k) in triples:
    cache[(a, b, k)] = C_abk_rot(a, b, k, P, L=L, prec=220)
print(f"computed {len(cache)} C values in {time.time()-t0:.1f}s\n")

b = assemble_b(cache, M, P)
for m in (1, 3, 5):
    bm = b[m]
    paper = arb(PAPER[m])
    print(f"b_{m}: arb = {bm.str(16)}")
    print(f"      paper~ {PAPER[m]}   contains_paper={bm.contains(paper)}")
