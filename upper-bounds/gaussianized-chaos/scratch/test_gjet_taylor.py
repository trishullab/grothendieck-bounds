"""Validate the theta-jet to high order: Taylor residual of g(theta0+eps) must
scale as eps^{N+1}.  g_actual via the trusted |c|^2 * point_N primitive."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from flint import arb, acb, ctx as fctx
fctx.prec = 200
from gkcore.b3moment import B3Moment
from gkcore.gderiv import GDeriv

M = B3Moment(L=6, n_gl=18, n_pan=8, prec=200)
GD = GDeriv(M)
N = 8

def g_actual(pa, ex, theta):
    th = arb(theta); tc = acb(th.cos(), th.sin())
    csq = M.F.c_of(pa, tc); csq = (csq * csq.conjugate()).real
    return (csq * M.point_N(pa, ex, th, K=200)).real

for (pa, ex) in [((1, 0), 0), ((3, 0), 0), ((2, 1), 1), ((0, 3), 1)]:
    th0 = arb("1.3")
    jet = GD.g_jet(pa, ex, th0, N, Kbase=200)   # [g^{(n)}/n!]
    print(f"\n=== pa={pa} ex={ex}  theta0=1.3 ===")
    print("  jet coeffs |g^(n)/n!|:", " ".join(f"{float(abs(jet[n].mid())):.2e}" for n in range(N + 1)))
    prev = None
    for eps in ("0.04", "0.02", "0.01"):
        e = arb(eps)
        pred = arb(0)
        ep = arb(1)
        for n in range(N + 1):
            pred = pred + jet[n] * ep
            ep = ep * e
        act = g_actual(pa, ex, th0 + e)
        resid = abs((act - pred).mid())
        ratio = (prev / resid) if prev is not None and resid != 0 else None
        rs = f"  ratio={float(ratio):.1f} (expect ~512)" if ratio is not None else ""
        print(f"  eps={eps}: resid={float(resid):.3e}{rs}")
        prev = resid
