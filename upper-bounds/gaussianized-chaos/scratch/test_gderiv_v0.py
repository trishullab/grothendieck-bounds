"""Validate V_0 == |c_pa|^2 * point_N  (the anchor for the theta-jet engine)."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from flint import arb, acb, ctx as fctx
fctx.prec = 120
from gkcore.b3moment import B3Moment
from gkcore.gderiv import GDeriv

M = B3Moment(L=6, n_gl=18, n_pan=8, prec=120)
GD = GDeriv(M)

for (pa, ex) in [((0, 1), 0), ((1, 0), 0), ((2, 1), 1), ((3, 0), 0), ((0, 3), 1)]:
    for theta in ("0.7", "1.9", "2.6"):
        th = arb(theta)
        tc = acb(th.cos(), th.sin())
        csq = M.F.c_of(pa, tc); csq = (csq * csq.conjugate()).real
        N = M.point_N(pa, ex, th, K=160)
        target = (csq * N).real
        t0 = time.time()
        V = GD.vnorms(pa, ex, th, 0, Kbase=160)
        v0 = V[0]
        rel = abs((v0 - target).mid()) / abs(target.mid()) if target.mid() != 0 else abs(v0.mid())
        print(f"pa={pa} ex={ex} th={theta}: V0={v0.str(12)}  target={target.str(12)}  "
              f"rel={float(rel):.2e}  [{time.time()-t0:.1f}s]")
