"""Lean validation: V_0 anchor (all term sizes) + order-8 Taylor scaling (cheap terms)."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from flint import arb, acb, ctx as fctx
fctx.prec = 120
from gkcore.b3moment import B3Moment
from gkcore.gderiv import GDeriv

print("building B3Moment...", flush=True)
M = B3Moment(L=6, n_gl=18, n_pan=8, prec=120)
GD = GDeriv(M)
N = 8

def g_actual(pa, ex, theta):
    th = arb(theta); tc = acb(th.cos(), th.sin())
    csq = M.F.c_of(pa, tc); csq = (csq * csq.conjugate()).real
    return (csq * M.point_N(pa, ex, th, K=40)).real

print("\n--- V_0 anchor (all term sizes, must be ~1e-28 rel) ---", flush=True)
for (pa, ex) in [((1, 0), 0), ((2, 1), 1), ((0, 3), 1)]:
    th = arb("1.3"); tc = acb(th.cos(), th.sin())
    csq = M.F.c_of(pa, tc); csq = (csq * csq.conjugate()).real
    tgt = (csq * M.point_N(pa, ex, th, K=40)).real
    t0 = time.time()
    v0 = GD.vnorms(pa, ex, th, N, Kbase=40)[0]
    rel = abs((v0 - tgt).mid()) / abs(tgt.mid())
    print(f"  pa={pa} ex={ex}: rel={float(rel):.2e}  (vnorms N=8 {time.time()-t0:.1f}s)", flush=True)

print("\n--- order-8 Taylor residual scaling (ratio -> 2^9=512) ---", flush=True)
for (pa, ex) in [((1, 0), 0), ((3, 0), 0), ((2, 1), 1)]:
    th0 = arb("1.3")
    t0 = time.time()
    jet = GD.g_jet(pa, ex, th0, N, Kbase=40)
    print(f"\n  pa={pa} ex={ex}  (g_jet {time.time()-t0:.1f}s)", flush=True)
    prev = None
    for eps in ("0.04", "0.02", "0.01"):
        e = arb(eps); pred = arb(0); ep = arb(1)
        for n in range(N + 1):
            pred = pred + jet[n] * ep; ep = ep * e
        resid = abs((g_actual(pa, ex, th0 + e) - pred).mid())
        ratio = (prev / resid) if prev is not None and resid != 0 else None
        rs = f"  ratio={float(ratio):.0f}" if ratio is not None else ""
        print(f"    eps={eps}: resid={float(resid):.3e}{rs}", flush=True)
        prev = resid
print("\nDONE", flush=True)
