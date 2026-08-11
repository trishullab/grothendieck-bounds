import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from flint import arb, acb, ctx
ctx.prec = 200
from gkcore.b3moment import B3Moment
from gkcore.rig_moment import RigMoments, _reduce_xpow, normal_form

# (1) normal-form reconstruction: sum R_{eps,s} x^eps h^s  ==  x^n  at test points
print("=== normal-form reconstruction ===", flush=True)
s6 = arb(6).sqrt()
ok = True
for n in range(0, 18):
    nf = _reduce_xpow(n)
    for xv in ("0.7", "-1.3", "2.1"):
        x = arb(xv); h = (x**3 - 3*x)/s6
        val = arb(0)
        for (eps, s), (a, b) in nf.items():
            val = val + (arb(a) + arb(b)*s6) * x**eps * h**s
        err = abs((val - x**n).mid())
        if err > 1e-40: ok = False; print(f"  n={n} x={xv}: ERR {float(err):.1e}")
print("  normal form OK" if ok else "  NORMAL FORM BROKEN", flush=True)

# (2) rig_point_N vs point_N
print("\n=== rig_point_N (acb.integral) vs point_N (trusted GL) ===", flush=True)
M = B3Moment(L=6, n_gl=18, n_pan=8, prec=200)
RM = RigMoments(M, L="10", prec=200)
for (pa, ex) in [((1,0),0), ((0,1),1), ((2,1),1), ((0,3),1)]:
    for th in ("0.7", "1.9"):
        theta = arb(th)
        t=time.time(); rig = RM.rig_point_N(pa, ex, theta, K=80); dt=time.time()-t
        gl = M.point_N(pa, ex, theta, K=160)
        rel = abs((rig - gl).mid())/abs(gl.mid()) if gl.mid()!=0 else abs(rig.mid())
        print(f"  pa={pa} ex={ex} th={th}: rig={rig.mid().str(16)} (rad {float(rig.rad()):.1e})  "
              f"gl={gl.mid().str(16)}  rel={float(rel):.2e}  [{dt:.1f}s]", flush=True)
