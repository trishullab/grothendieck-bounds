"""Measure the ACTUAL g^{(8)}(theta) = 8! * g_jet[8] (cancellation-preserving),
vs the loose Cauchy-Schwarz bound sqrt(V_0 V_8), and estimate the Lipschitz rate
g^{(9)}/g^{(8)}.  Prints every evaluation immediately (progress visibility)."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from flint import arb, acb, ctx as fctx
from math import factorial, pi
fctx.prec = 140
print("building B3Moment...", flush=True)
from gkcore.b3moment import B3Moment
from gkcore.gderiv import GDeriv
M = B3Moment(L=6, n_gl=18, n_pan=8, prec=140)
GD = GDeriv(M)
N = 10
thetas = ["0.0001", "0.3", "0.7", "1.1", "1.5708", "2.0", "2.5", "3.0", "3.1415"]

for (pa, ex) in [((1, 0), 0), ((2, 1), 1), ((0, 3), 1)]:
    print(f"\n==== pa={pa} ex={ex} ====", flush=True)
    print(f"  {'theta':>8} {'g(=g0)':>11} {'|g^(8)|':>11} {'|g^(9)|':>11} "
          f"{'|g^(10)|':>11} {'rate9/8':>8} {'CSbound8':>11}", flush=True)
    for th in thetas:
        t0 = time.time()
        theta = arb(th)
        jet = GD.g_jet(pa, ex, theta, N, Kbase=40)
        V = GD.vnorms(pa, ex, theta, 8, Kbase=40)
        g0 = abs(jet[0].mid())
        g8 = factorial(8) * abs(jet[8].mid())
        g9 = factorial(9) * abs(jet[9].mid())
        g10 = factorial(10) * abs(jet[10].mid())
        cs8 = float((V[0] * V[8]).sqrt().mid()) if V[8].mid() > 0 else 0.0
        rate = g9 / g8 if g8 > 0 else 0
        print(f"  {th:>8} {float(g0):>11.3e} {float(g8):>11.3e} {float(g9):>11.3e} "
              f"{float(g10):>11.3e} {float(rate):>8.1f} {cs8:>11.3e}  [{time.time()-t0:.1f}s]",
              flush=True)
