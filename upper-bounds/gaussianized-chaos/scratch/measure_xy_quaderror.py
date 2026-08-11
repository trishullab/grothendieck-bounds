"""Measure the ACTUAL (x,y) GL quadrature error in N(theta):
 (1) node-doubling: point_N at (n_gl,n_pan) vs finer rules -> empirical GL error.
 (2) does acb.integral converge on a 1D moment of the super-Gaussian integrand?
Informs whether certifying the (x,y) quadrature needs heavy machinery or acb.integral works.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from flint import arb, acb, ctx
ctx.prec = 200
from gkcore.b3moment import B3Moment

print("=== (1) node-doubling: point_N at increasing (L, n_gl, n_pan) ===", flush=True)
configs = [(6,18,8),(6,24,8),(7,24,12),(7,30,16),(8,36,20)]
for (pa,ex) in [((1,0),0),((0,3),1)]:
    th = arb("0.7")
    vals = []
    for (L,ng,npn) in configs:
        M = B3Moment(L=L, n_gl=ng, n_pan=npn, prec=200)
        t=time.time(); v = M.point_N(pa, ex, th, K=200); dt=time.time()-t
        vals.append(v)
        print(f"  pa={pa} ex={ex}  L={L} n_gl={ng} n_pan={npn} ({L and ng*npn} nodes): "
              f"N={v.mid().str(22)}  ({dt:.1f}s)", flush=True)
    base = vals[-1]
    print(f"  -> differences from finest ({configs[-1]}):")
    for cfg,v in zip(configs, vals):
        d = abs((v-base).mid())
        print(f"       {cfg}: |dN| = {float(d):.3e}", flush=True)
    print(flush=True)

print("=== (2) acb.integral on a 1D super-Gaussian moment: int_-L^L e^{-A a2 h^2} dgamma ===", flush=True)
from gkcore.params import make_params
P = make_params()
alpha = arb(P.alphaW); a2 = alpha*alpha; sqrt6 = arb(6).sqrt()
isp = arb(1)/(arb(2)*arb.pi()).sqrt()
A = arb("2.68")   # typical Re(1/d)
def integrand(x, _):
    h = (x**3 - acb(3)*x)/acb(sqrt6)
    return (-(acb(A)*acb(a2))*h*h - x*x/acb(2)).exp() * acb(isp)
for L in (6, 8, 10):
    try:
        t=time.time()
        val = acb.integral(integrand, acb(-L), acb(L))
        print(f"  L={L}: acb.integral = {val.real.mid().str(20)}  rad~{float(val.real.rad()):.2e}  ({time.time()-t:.1f}s)", flush=True)
    except Exception as e:
        print(f"  L={L}: acb.integral FAILED: {type(e).__name__}: {e}", flush=True)
