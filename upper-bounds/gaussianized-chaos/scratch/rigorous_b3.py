"""Stage B rigorous: evaluate S(theta) = ||Phi_3||^2 + 4||dxdy Phi_3||^2 in Arb at a
point theta, via acb-lambdified Phi_3 (exact constants) + nested certified integration.
Validates that the numerical sup ~314 is reproduced rigorously, en route to sup<350.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parents[0]))
import sympy as sp
from flint import arb, acb, ctx

# symbolic build with s3,s5,eta as SYMBOLS (kept exact -> passed as exact acb)
x, y, r, S3, S5, ETA = sp.symbols('x y r S3 S5 ETA')
V = 1 + S3**2 + S5**2
alpha = ETA/sp.sqrt(V)
t = sp.symbols('t')
rho = (t - S3**2*t**3 + S5**2*t**5)/V
Drho = sp.expand(t*sp.diff(rho, t)); lam = -t

# coefficient recursion c^{(3)}
c = {(0,0): sp.Integer(1)}
for _ in range(3):
    cn = {}
    def add(k,v):
        cn[k] = cn.get(k,0)+v
    for (p,a),cc in c.items():
        add((p,a), t*sp.diff(cc,t)); add((p+1,a), Drho*cc); add((p,a+1), lam*cc)
    c = {k: sp.expand(v) for k,v in cn.items()}
c = {k:v for k,v in c.items() if v != 0}

h = (x**3-3*x)/sp.sqrt(6); hxp = sp.diff(h,x)
hy = (y**3-3*y)/sp.sqrt(6); hyp = sp.diff(hy,y)
u, vv = sp.symbols('u v')
phir = 1/(2*sp.pi*sp.sqrt(1-r**2))*sp.exp(-(u**2-2*r*u*vv+vv**2)/(2*(1-r**2)))
def dphir(pr):
    e = sp.diff(phir,r,pr) if pr>0 else phir
    return e.subs({u:alpha*h, vv:alpha*hy})
def G(p,a):
    if a==0: return 2*sp.pi*dphir(p-1)
    return sp.diff(2*sp.pi*alpha**2*hxp*hyp*dphir(p), x,a-1,y,a-1)

# lambdify to acb
def _sqrt(z): return (z if isinstance(z,acb) else acb(z)).sqrt()
def _exp(z): return (z if isinstance(z,acb) else acb(z)).exp()
mod = [{'sqrt':_sqrt,'exp':_exp,'pi':acb.pi()}]
print("lambdifying G_{p,a}, dxy G_{p,a} to acb ...", flush=True)
t0=time.time()
Gf, dGf = {}, {}
for (p,a) in c:
    g = G(p,a)
    Gf[(p,a)] = sp.lambdify((x,y,r,S3,S5,ETA), g, modules=mod)
    dGf[(p,a)] = sp.lambdify((x,y,r,S3,S5,ETA), sp.diff(g,x,1,y,1), modules=mod)
cf = {pa: sp.lambdify((t,S3,S5,ETA), c[pa], modules=mod) for pa in c}
rhof = sp.lambdify((t,S3,S5,ETA), rho, modules=mod)
print(f"  done [{time.time()-t0:.1f}s]", flush=True)

# exact acb constants
cS3, cS5, cETA = acb("0.34101124"), acb("0.05276111"), acb("0.136419125")
ctx.prec = 160

def Phi_and_dPhi(xx, yy, rval, rc_coeffs):
    """return (Phi_3, dxy Phi_3) at acb (xx,yy) with r=rval, coeffs precomputed."""
    P = acb(0); dP = acb(0)
    for pa in c:
        cv = rc_coeffs[pa]
        P += cv*Gf[pa](xx,yy,rval,cS3,cS5,cETA)
        dP += cv*dGf[pa](xx,yy,rval,cS3,cS5,cETA)
    return P, dP

def S_at_theta(theta_str, L=7, prec=160):
    ctx.prec = prec
    th = arb(theta_str)
    tcirc = acb(th.cos(), th.sin())   # e^{i theta}
    rval = rhof(tcirc, cS3,cS5,cETA)
    rbar = rval.conjugate()
    coef = {pa: cf[pa](tcirc,cS3,cS5,cETA) for pa in c}
    coef_bar = {pa: coef[pa].conjugate() for pa in c}
    La = acb(arb(L))
    invsqrt2pi = acb(1)/acb((arb(2)*arb.pi()).sqrt())
    def phi(z): return (-z*z/acb(2)).exp()*invsqrt2pi
    # ||Phi_3||^2 = int Phi(r) Phi(rbar) dgamma2 ; ||dPhi||^2 = int dPhi(r) dPhi(rbar) dgamma2
    def integrand_norm(which):
        def outer(xx,_):
            def inner(yy,__):
                Pr, dPr = Phi_and_dPhi(xx,yy,rval,coef)
                Pb, dPb = Phi_and_dPhi(xx,yy,rbar,coef_bar)
                g = (Pr*Pb) if which=='P' else (dPr*dPb)
                return g*phi(yy)
            return acb.integral(inner,-La,La)*phi(xx)
        return acb.integral(outer,-La,La)
    n1 = integrand_norm('P').real
    n2 = integrand_norm('d').real
    return n1 + arb(4)*n2

if __name__ == '__main__':
    for th in ("0.489",):
        t0=time.time()
        S = S_at_theta(th, L=7, prec=160)
        print(f"theta={th}: S = {S.str(8)}   [{time.time()-t0:.1f}s]   (numeric ~314)")
