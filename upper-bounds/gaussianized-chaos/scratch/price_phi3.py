"""Stage B (corrected, user's combined-kernel route): bound B_3 = ||D^3 H||_{L2} <= 24.

D^3 H(t) = T_{-t}[Phi_3(t)],  Phi_{k+1} = D_t Phi_k + lambda(t) d_x d_y Phi_k,
Phi_0 = Psi_{rho(t)}(x,y) = K_{rho(t)}(alpha h(x), alpha h(y)).  KEY: form the COMBINED
kernel Phi_3 (one sum) before taking norms -- termwise bounds lose the cancellation.

Trace inequality (|lambda|=1):  |T_lambda[Psi]| <= (pi/sqrt6) (||Psi||^2 + 4||d_x d_y Psi||^2)^{1/2}.
=> B_3 <= sup_{|t|=1} (pi/sqrt6) ( ||Phi_3||^2 + 4||d_x d_y Phi_3||^2 )^{1/2}.
Target:  sup_t ( ||Phi_3||^2 + 4||d_x d_y Phi_3||^2 ) < 350   ( (pi/sqrt6) sqrt(350) = 23.99 ).
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parents[0]))
import sympy as sp
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

t = sp.symbols('t')
x, y, r = sp.symbols('x y r')
S3 = sp.Rational(34101124, 100000000); S5 = sp.Rational(5276111, 100000000)
Vp = 1 + S3**2 + S5**2
ETA = sp.Rational(136419125, 1000000000)
alpha = ETA / sp.sqrt(Vp)
rho = (t - S3**2*t**3 + S5**2*t**5)/Vp
Drho = sp.expand(t*sp.diff(rho, t))
lam = -t

# ---- coefficient recursion c^{(3)}_{p,a}(t) ----
c = {(0, 0): sp.Integer(1)}
for _ in range(3):
    cn = {}
    def add(key, val):
        cn[key] = sp.expand(cn.get(key, 0) + val)
    for (p, a), cc in c.items():
        add((p, a), t*sp.diff(cc, t))     # D coeff
        add((p+1, a), Drho*cc)            # Drho * d_r
        add((p, a+1), lam*cc)             # lambda * d_x d_y
    c = cn
c = {pa: sp.simplify(v) for pa, v in c.items() if sp.simplify(v) != 0}
print("c^{(3)} nonzero (p,a):", sorted(c.keys()))

# ---- building blocks G_{p,a}(x,y;r) ----
h = (x**3 - 3*x)/sp.sqrt(6); hxp = sp.diff(h, x)
hy = (y**3 - 3*y)/sp.sqrt(6); hyp = sp.diff(hy, y)
u, vv = sp.symbols('u v')
phir = 1/(2*sp.pi*sp.sqrt(1-r**2)) * sp.exp(-(u**2 - 2*r*u*vv + vv**2)/(2*(1-r**2)))

def dphir(pr):  # d_r^pr phi_r, then substitute thresholds u=alpha h(x), v=alpha h(y)
    e = sp.diff(phir, r, pr) if pr > 0 else phir
    return e.subs({u: alpha*h, vv: alpha*hy})

def G(p, a):
    if a == 0:        # p>=1
        return 2*sp.pi * dphir(p-1)
    base = 2*sp.pi*alpha**2 * hxp * hyp * dphir(p)
    return sp.diff(base, x, a-1, y, a-1)

print("building G_{p,a} and d_x d_y G ...", flush=True)
t0 = time.time()
Glam, dGlam = {}, {}
for (p, a) in c:
    g = G(p, a)
    Glam[(p, a)] = sp.lambdify((x, y, r), g, 'numpy')
    dGlam[(p, a)] = sp.lambdify((x, y, r), sp.diff(g, x, 1, y, 1), 'numpy')
    print(f"  ({p},{a}) built  [{time.time()-t0:.1f}s]", flush=True)

clam = {pa: sp.lambdify(t, c[pa], 'numpy') for pa in c}
rholam = sp.lambdify(t, rho, 'numpy')

# ---- L2(gamma2) via Gauss-Hermite, sup over the circle ----
GH = 56
nodes, wts = hermegauss(GH); wts = wts/np.sqrt(2*np.pi)
Xg, Yg = np.meshgrid(nodes, nodes, indexing='ij'); Wg = np.outer(wts, wts)

# precompute G and dG on the grid is impossible (r varies); evaluate per t
import math
NTH = 180
worst = 0.0; worst_th = 0.0
for it in range(NTH):
    th = 2*math.pi*it/NTH
    tc = complex(math.cos(th), math.sin(th))
    rc = complex(rholam(tc))
    Phi = np.zeros_like(Xg, dtype=complex)
    dPhi = np.zeros_like(Xg, dtype=complex)
    for pa in c:
        cv = complex(clam[pa](tc))
        Phi += cv * np.asarray(Glam[pa](Xg, Yg, rc), dtype=complex)
        dPhi += cv * np.asarray(dGlam[pa](Xg, Yg, rc), dtype=complex)
    n1 = np.sum(Wg * (Phi*np.conjugate(Phi)).real)
    n2 = np.sum(Wg * (dPhi*np.conjugate(dPhi)).real)
    S = n1 + 4*n2
    if S > worst:
        worst, worst_th = S, th
print(f"\nsup_t (||Phi_3||^2 + 4||dxdy Phi_3||^2) = {worst:.3f}  at theta={worst_th:.3f}")
print(f"  => B_3 <= (pi/sqrt6) sqrt(sup) = {math.pi/math.sqrt(6)*math.sqrt(worst):.4f}   (target <= 24; user numeric ~22.7)")
print(f"  target sup < 350 ? {worst < 350}")
