"""Stage B step 1: D^4 H = sum_{p,q} M_{p,q}(t) C_{p,q}(rho(t),-t) via jet propagation,
validated against direct b_m.  D=t d/dt, s=rho(t), v=-t, Dv=v, Ds=t rho'(t),
D(C_{p,q}) = (Ds) C_{p+1,q} + v C_{p,q+1}.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parents[0]))
import sympy as sp

t = sp.symbols('t')
S3 = sp.Rational(34101124, 100000000); S5 = sp.Rational(5276111, 100000000)
V = 1 + S3**2 + S5**2
rho = (t - S3**2 * t**3 + S5**2 * t**5) / V
s1 = sp.expand(t * sp.diff(rho, t))      # Ds
v = -t                                    # Dv = v

# jet propagation: state {(p,q): coeff(t)} meaning sum coeff * C_{p,q}
state = {(0, 0): sp.Integer(1)}
for _ in range(4):
    new = {}
    for (p, q), c in state.items():
        def add(key, val):
            new[key] = sp.expand(new.get(key, 0) + val)
        add((p, q), t * sp.diff(c, t))     # D hits the coefficient
        add((p + 1, q), c * s1)            # D hits C in s
        add((p, q + 1), c * v)             # D hits C in v
    state = new

Mpq = {pq: sp.simplify(c) for pq, c in state.items() if sp.simplify(c) != 0}
print(f"D^4 H has {len(Mpq)} chain-rule terms (p,q), p+q in [1,4]:")
for pq in sorted(Mpq):
    print(f"  (p={pq[0]},q={pq[1]})  deg_t M = {sp.degree(sp.Poly(Mpq[pq], t)) if Mpq[pq].free_symbols else 0}")

# --- numerical validation at t0 inside disk ---
from flint import arb, ctx
from gkcore.params import make_params
from gkcore.grid import load_grid
from gkcore.bseries2d import assemble_b_2d
ctx.prec = 200
P = make_params(); M = 201
grid, _ = load_grid(ROOT / "results" / "grid_M201.json")
b = assemble_b_2d(grid, M, M, M, P)

def f(x):  # arb -> python float
    return float(x.str(18, radius=False))

import cmath, math
t0 = 0.9 * cmath.exp(1j * 0.7)
bf = {m: f(b[m]) for m in range(1, M + 1, 2)}
D4_direct = sum((m**4) * bf[m] * (t0**m) for m in range(1, M + 1, 2))

Af = {k: f(val) for k, val in grid.items()}
Vf = f(P.V)
def rho_c(z): return (z - float(S3)**2 * z**3 + float(S5)**2 * z**5) / Vf
sv, vv = rho_c(t0), -t0
def falling(n, p):
    r = 1
    for i in range(p): r *= (n - i)
    return r
def Cpq(p, q):
    tot = 0j
    for (a, bb), A in Af.items():
        if a < p or bb < q: continue
        tot += A * A * falling(a, p) * falling(bb, q) * (sv**(a - p)) * (vv**(bb - q))
    return (math.pi / 2) * tot

D4_chain = 0j
for (p, q), Mc in Mpq.items():
    Mval = complex(Mc.subs(t, t0))
    D4_chain += Mval * Cpq(p, q)

print(f"\nD^4 H(t0) direct  = {D4_direct:.10g}")
print(f"D^4 H(t0) chain   = {D4_chain:.10g}")
print(f"abs diff = {abs(D4_direct - D4_chain):.3e}")

# save Mpq for the rigorous step
import pickle
sp.srepr  # ensure import
with open(ROOT / "scratch" / "Mpq.pkl", "wb") as fh:
    pickle.dump({pq: sp.srepr(Mc) for pq, Mc in Mpq.items()}, fh)
print("saved Mpq.pkl")
