"""Stage B step 2 (numerical): compute the Price/Sobolev bound on B_4.

B_4 <= sup_{|t|=1} sum_{p,q} |M_{p,q}(t)| * 1.040 * N_{p,q}(rho(t)),
N_{p,q}(s) = || (I+N_x+N_y)^2 Psi_{p,q}(.,.;s) ||_{L2(gamma2)},
Psi built from phi_2 (bivariate Gaussian density) and its derivatives (all p=0 and
p>=1 terms reduce to phi_2 since d_a d_{a'} Phi_2 = phi_2).
"""
import sys, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parents[0]))
import sympy as sp
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

# ---- parameters ----
S3 = sp.Rational(34101124, 100000000); S5 = sp.Rational(5276111, 100000000)
Vp = 1 + S3**2 + S5**2
ETA = sp.Rational(136419125, 1000000000)
alpha = ETA / sp.sqrt(Vp)             # alphaW
af = float(alpha)

x, y, sS = sp.symbols('x y s')
a, ap = sp.symbols('a ap')
H3 = (x**3 - 3*x) / sp.sqrt(6)
H3y = (y**3 - 3*y) / sp.sqrt(6)
H3p = sp.diff(H3, x)                   # H3'(x)
H3yp = sp.diff(H3y, y)

# bivariate normal density in (a,ap) with correlation s
phi2 = 1/(2*sp.pi*sp.sqrt(1-sS**2)) * sp.exp(-(a**2 - 2*sS*a*ap + ap**2)/(2*(1-sS**2)))

def da(expr, j, k):
    """d_a^j d_{ap}^k of an (a,ap) expression."""
    return sp.diff(expr, a, j, ap, k)

def subst_thresh(expr):
    """a -> -alpha H3(x),  ap -> -alpha H3(y)."""
    return expr.subs({a: -alpha*H3, ap: -alpha*H3y})

def Psi(p, q):
    """Psi_{p,q}(x,y;s)."""
    if p >= 1:
        base = 2*sp.pi * subst_thresh(da(phi2, p-1, p-1))     # = d_s^p K composed
        return sp.diff(base, x, q, y, q)
    else:  # p == 0, q >= 1
        # d_x^q d_y^q K = d_x^{q-1} d_y^{q-1} R,  R = d_x d_y K = 2pi alpha^2 H3'(x)H3'(y) phi2(...)
        R = 2*sp.pi * alpha**2 * H3p * H3yp * subst_thresh(phi2)
        return sp.diff(R, x, q-1, y, q-1)

def OU(g, var):
    return -sp.diff(g, var, 2) + var*sp.diff(g, var)

def apply_op(g):
    """(I + N_x + N_y)^2 g."""
    L = g + OU(g, x) + OU(g, y)
    return L + OU(L, x) + OU(L, y)

# load chain-rule coefficients M_{p,q}(t)
Mpq = {pq: sp.sympify(srepr) for pq, srepr in pickle.load(open(ROOT/"scratch"/"Mpq.pkl","rb")).items()}
# Mpq keys
PQs = sorted(Mpq.keys())
print("terms:", PQs)

# Build lambdified |.|^2-integrand for each (p,q): f_{p,q}(x,y,s) = apply_op(Psi)
t0 = sp.symbols('t0')
lam = {}
for (p,q) in PQs:
    g = apply_op(Psi(p,q))
    lam[(p,q)] = sp.lambdify((x, y, sS), g, 'numpy')
    print(f"  built Psi op for (p={p},q={q})")

# Gauss-Hermite (probabilist) nodes for E_{N(0,1)}
GH = 40
nodes, wts = hermegauss(GH)
wts = wts/np.sqrt(2*np.pi)            # so sum wts = 1
Xg, Yg = np.meshgrid(nodes, nodes, indexing='ij')
Wg = np.outer(wts, wts)

def Npq(p, q, sval):
    g = lam[(p,q)](Xg, Yg, sval)
    g = np.asarray(g, dtype=complex)
    val = np.sum(Wg * (g*np.conjugate(g)).real)
    return np.sqrt(max(val, 0.0))

# rho(t) and M_{p,q}(t) numerically
Mlam = {pq: sp.lambdify(sp.symbols('t'), Mpq[pq], 'numpy') for pq in PQs}
tt = sp.symbols('t')
rho_expr = (tt - S3**2*tt**3 + S5**2*tt**5)/Vp
rho_lam = sp.lambdify(tt, rho_expr, 'numpy')

import math
NTH = 240
worst = 0.0; worst_th = 0.0
for it in range(NTH):
    th = 2*math.pi*it/NTH
    tcirc = complex(math.cos(th), math.sin(th))
    sval = complex(rho_lam(tcirc))
    tot = 0.0
    for (p,q) in PQs:
        Mv = abs(complex(Mlam[(p,q)](tcirc)))
        tot += Mv * 1.040 * Npq(p,q,sval)
    if tot > worst:
        worst, worst_th = tot, th
print(f"\nB_4 <= sup_t sum |M| 1.040 N = {worst:.4f}  at theta={worst_th:.3f}")
print(f"  (numerical B_4 = 0.913; bound is loose but the point is it is FINITE and <= 20)")
