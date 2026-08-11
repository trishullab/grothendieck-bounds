"""Correctness gate for the 2D reduction in Arb."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flint import arb, ctx
from gkcore.params import make_params
from gkcore.hermite import q_arb
from gkcore.ab import A_ab, q_check_real
from gkcore.bseries2d import assemble_b_2d

ctx.prec = 200
P = make_params()
print("V =", P.V.str(20), " alphaW =", P.alphaW.str(20))
print("rho1,3,5 =", P.rho1.str(16), P.rho3.str(16), P.rho5.str(16))
print()

# (1) q_a closed-form vs direct split integral
print("q_a check (closed form vs direct):")
for a in (0, 1, 2, 3, 5):
    u = arb("0.37")
    qf = q_arb(a, u)
    qd = q_check_real(a, u, L=18, prec=200)
    print(f"  q_{a}(0.37): closed={qf.str(16):>22}  direct={qd.str(16):>22}  ok={qf.overlaps(qd)}")
print()

# (2) A_{a,b} small + (3) assemble b_m vs paper
PAPER = {1: "0.8815738220496", 3: "3.453873181e-9", 5: "-9.043553079e-11",
         7: "1.171432344e-7"}
M = 7
t0 = time.time()
A = {}
for a in range(M + 1):
    for b in range(M + 1):
        if (a + b) % 2 == 1:
            A[(a, b)] = A_ab(a, b, P, L=16, prec=200)
print(f"computed {len(A)} A_ab in {time.time()-t0:.1f}s")
print("  A_1,0 =", A[(1,0)].str(16), " A_0,1 =", A[(0,1)].str(16))

b = assemble_b_2d(A, M, M, M, P)
print("\nb_m vs paper:")
for m in (1, 3, 5, 7):
    paper = arb(PAPER[m])
    print(f"  b_{m} = {b[m].str(14):>24}   paper~{PAPER[m]:>16}  contains={b[m].contains(paper)}")
