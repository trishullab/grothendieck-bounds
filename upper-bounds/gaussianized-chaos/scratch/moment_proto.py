"""Numerical prototype: validate the 1D-moment factorization of N(r) vs direct GH.

G = 2pi phi_r W,  W = sum_{i,j} B_{aa,i}(x) B_{aa,j}(y) P_{(ell,i',j')}(r,u,v,d).
Write W = sum over (xmode=(i,up))(ymode=(j,vp)) of coeff(r,d) X_{xmode}(x) Y_{ymode}(y),
X_{(i,s)}(x)=B_{aa,i}(x)(alpha h(x))^s.  Then |W|^2 = sum c cbar XX(x) YY(y), and
exp(-Re Q/d)=exp(-A(u^2+v^2)+2Buv), A=Re(1/d), B=Re(r/d), uv=alpha^2 h(x)h(y), so
N=(1/|d|) sum_{xm,ym,xm',ym'} c_{xm,ym} cbar_{xm',ym'} sum_k (2B alpha^2)^k/k! Mx(xm,xm',k) My(ym,ym',k),
Mx(p,p',k)=int X_p(x) X_p'(x) h(x)^k exp(-A alpha^2 h(x)^2) dgamma(x).
"""
import sys, math, cmath
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parents[0]))
from gkcore.phi3 import Phi3
from flint import arb, acb, ctx
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
ctx.prec = 120
F = Phi3()
af = float(F.alpha); sqrt6 = math.sqrt(6.0)
def hf(x): return (x**3 - 3*x)/sqrt6
# choose term + point r
pa = (0, 3); extra = 1; p, a = pa; aa = a + extra
th = 0.489; t = cmath.exp(1j*th)
def rho_f(t):
    P = F.P; V = float(P.V.str(30,radius=False)); s3 = float(P.s3.str(30,radius=False)); s5 = float(P.s5.str(30,radius=False))
    return (t - s3*s3*t**3 + s5*s5*t**5)/V
r = rho_f(t); d = 1 - r*r
A = (1/d).real; B = (r/d).real
print(f"r={r:.6f} d={d:.6f} A={A:.6f} B={B:.6f}")

# Bell poly evaluated: use F._bell_eval at float by acb (slow) -> instead reimplement float Bell
def bell_float():
    co = af*3.0/sqrt6
    up = {2: co, 0: -co}
    Bp = {(0,0): {0:1.0}}
    def der(poly): return {k-1: k*v for k,v in poly.items() if k>0}
    def mul(p,q):
        r={};
        for a,ca in p.items():
            for b,cb in q.items(): r[a+b]=r.get(a+b,0)+ca*cb
        return r
    def add(p,q):
        r=dict(p)
        for k,v in q.items(): r[k]=r.get(k,0)+v
        return r
    for ai in range(4):
        for i in range(ai+2):
            e = add(der(Bp.get((ai,i),{})), mul(up, Bp.get((ai,i-1),{})))
            if e: Bp[(ai+1,i)] = e
    return Bp
Bp = bell_float()
def Beval(aai, i, x):
    poly = Bp.get((aai,i))
    if poly is None: return None
    return sum(c*x**k for k,c in poly.items())

# enumerate W terms -> group by (xmode=(i,up), ymode=(j,vp)) with coeff(r,d)
from collections import defaultdict
cmap = defaultdict(complex)  # (xmode, ymode) -> coeff
ij_list = [(i,j) for i in range(1,aa+1) for j in range(1,aa+1)] if p==0 else [(i,j) for i in range(aa+1) for j in range(aa+1)]
for (i,j) in ij_list:
    if p>=1:
        ell=p-1; pref_idx=(ell,i,j)
    else:
        ell=0; pref_idx=(0,i-1,j-1)
    bx_ok = Bp.get((aa,i)) is not None; by_ok = Bp.get((aa,j)) is not None
    if not (bx_ok and by_ok): continue
    pref = F.pref[pref_idx]   # {(rp,up,vp,dp): int coeff}
    for (rp,up,vp,dp), co in pref.items():
        coeff = co * (r**rp) * (d**dp)
        xmode = (i, up); ymode = (j, vp)
        cmap[(xmode,ymode)] += coeff
print(f"#W-modes (xmode,ymode) = {len(cmap)}")

# 1D nodes for moments (float GH)
GH=80; nd,wt = hermegauss(GH); wt = wt/math.sqrt(2*math.pi)
xs = nd; ws = wt
ex = np.exp(-A*af*af*np.array([hf(x)**2 for x in xs]))   # exp(-A alpha^2 h^2)
hx = np.array([hf(x) for x in xs])
# X_{(i,s)}(x_node) = B_{aa,i}(x)(alpha h(x))^s
def Xeval(i,s):
    return np.array([Beval(aa,i,x)*(af*hf(x))**s for x in xs])
xmodes = sorted({xm for (xm,ym) in cmap})
ymodes = sorted({ym for (xm,ym) in cmap})
Xv = {xm: Xeval(*xm) for xm in xmodes}
def Mx(p,pp,k):  # int X_p X_p' h^k e_x dgamma
    return float(np.sum(ws * Xv[p]*Xv[pp]*(hx**k)*ex))

# k-series + double sum
KMAX=30
N = 0.0
# precompute Mx for needed (p,p',k)
pairs = set()
for (xm,ym) in cmap:
    for (xm2,ym2) in cmap:
        pairs.add((xm,xm2)); pairs.add((ym,ym2))
Mxcache = {}
for (pp,qq) in pairs:
    for k in range(KMAX+1):
        Mxcache[(pp,qq,k)] = Mx(pp,qq,k)
for (xm,ym),c1 in cmap.items():
    for (xm2,ym2),c2 in cmap.items():
        cc = c1*np.conjugate(c2)
        s=0.0
        for k in range(KMAX+1):
            s += (2*B*af*af)**k/math.factorial(k) * Mxcache[(xm,xm2,k)]*Mxcache[(ym,ym2,k)]
        N += (cc*s).real
N = N/abs(d)
print(f"N (1D-moment factorization, KMAX={KMAX}) = {N:.6f}")
print(f"N (direct GH reference)               = 140.96")
PY = None
