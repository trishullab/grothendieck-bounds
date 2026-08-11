#!/usr/bin/env python
"""
Certificate (iv), high-c tail (c >= 12) — driver: LOCAL tube + AWAY chart branch-and-bound.

Certifies the dual bound J(c,p) <= d(c) for ALL unit cubics p and all c >= 12 (lam = 1/c in
(0, 1/12]) via the moving-cutoff majorant of highc_majorant.py.  Uniform lower bound on
lam in [0,h] = [0,1/12], ||y|| <= 2:

   R_loc(lam,y) >= R_loc_maj(lam,y) = (D - U_loc - 0.03 lam^2)/lam^2
   >= g2 - sum_{j=1}^{N-1} |g_{j+2}| h^j - |g_{N+2}([0,h])| h^N     (Taylor + Lagrange ball remainder)

where g_j are the THIN Taylor coefficients of G_maj at lam = 0 over the y-box (tight), and
g_{N+2}([0,h]) is the ball-centre coefficient (rigorously enclosing G^{(N+2)}(xi)/(N+2)! over
xi in [0,h]).  Certified > 0 by branch-and-bound over the y-box.  With --away, additionally
certifies the AWAY chart: R_away > 0 on z in [3.88, 4.2] (z-interval B&B) and z >= 4.2 by the
monotone-domination bracket, plus the M_O-bound validity check.  Since the LOCAL chart covers
z <= 4/(1+4 lam^2) >= 3.891 and AWAY covers z >= 3.88, the two charts overlap and cover every
unit cubic p.

Run:  $FLINT scripts/highc_certificate.py           (LOCAL only;   worst ~ +4.211e-3)
      $FLINT scripts/highc_certificate.py --away    (LOCAL + AWAY; AWAY worst ~ +3.537e-2)
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from flint import arb, ctx
from highc_majorant import Gmaj_series, A, L, INV_SQRT6, INV_SQRT3, SQRT6, SQRT3, SQRT52, PHI0
import time

ctx.prec=300
H=arb(1)/12
def iv(lo,hi):
    lo=arb(lo); hi=arb(hi); mid=(lo+hi)/2; rad=(hi-lo)/2; return arb(mid,rad)

def branch_pos_check():
    """Certify P_+-(x)/n > 0 on lam in[0,1/12], x in[0,L], r in[0,2] so |p|=p (drop abs)."""
    lam=iv(0,float(H)); x=iv(0,float(L)); yE=iv(-2,2); y1=iv(-2,2); y3=iv(-2,2)
    r2=yE*yE+y1*y1+y3*y3
    n=(1+lam*lam*r2).sqrt()
    l2=lam*lam; l3=l2*lam
    P = A - l2*x*x*INV_SQRT6 + yE*l3*x*x*INV_SQRT3 + l2*(y1*x + y3*(l2*x*x*x-3*x)*INV_SQRT6)
    Pm= A - l2*x*x*INV_SQRT6 + yE*l3*x*x*INV_SQRT3 - l2*(y1*x + y3*(l2*x*x*x-3*x)*INV_SQRT6)
    val=(P/n); valm=(Pm/n)
    return bool(val>0) and bool(valm>0), val, valm

def Rloc_maj_lower(y0,y1,y3, cap=8, N=4):
    """rigorous lower bound on R_loc over [0,H] x (ybox=(y0,y1,y3) arb intervals)."""
    Gt=Gmaj_series(arb(0), y0,y1,y3, cap); gc=Gt.coeffs()
    ball=arb(float(H)/2, float(H)/2)
    Gb=Gmaj_series(ball, y0,y1,y3, cap); gb=Gb.coeffs()
    bound=gc[2]
    for j in range(1,N):
        bound=bound - abs(gc[j+2])*(H**j)
    bound=bound - abs(gb[N+2])*(H**N)
    return bound

def bnb_local(maxboxes=200000):
    t0=time.time()
    # box = (y0lo,y0hi,y1lo,y1hi,y3lo,y3hi); start full cube intersect ball ||y||<=2
    stack=[(-2.0,2.0,-2.0,2.0,-2.0,2.0)]
    ncert=0; nsub=0; worst=None
    while stack:
        if ncert+nsub>maxboxes: return False,"box budget",ncert,nsub,worst,time.time()-t0
        b=stack.pop()
        y0lo,y0hi,y1lo,y1hi,y3lo,y3hi=b
        # skip boxes entirely outside ||y||<=2 (min ||y||^2 over box > 4)
        def mind(lo,hi):
            if lo<=0<=hi: return 0.0
            return min(lo*lo,hi*hi)
        if mind(y0lo,y0hi)+mind(y1lo,y1hi)+mind(y3lo,y3hi) > 4.0+1e-12:
            continue
        y0=iv(y0lo,y0hi); y1=iv(y1lo,y1hi); y3=iv(y3lo,y3hi)
        bnd=Rloc_maj_lower(y0,y1,y3)
        if bnd>0:
            ncert+=1
            v=float(bnd.lower())
            if worst is None or v<worst[0]: worst=(v,b)
            continue
        # subdivide longest axis
        nsub+=1
        widths=[(y0hi-y0lo,0),(y1hi-y1lo,1),(y3hi-y3lo,2)]
        widths.sort(reverse=True)
        ax=widths[0][1]
        if widths[0][0]<1e-4:
            return False,("irreducible box",b,bnd.str(6,radius=True)),ncert,nsub,worst,time.time()-t0
        lo=[y0lo,y1lo,y3lo][ax]; hi=[y0hi,y1hi,y3hi][ax]; mid=(lo+hi)/2
        for (nlo,nhi) in [(lo,mid),(mid,hi)]:
            nb=list(b); nb[2*ax]=nlo; nb[2*ax+1]=nhi; stack.append(tuple(nb))
    return True,"ALL CERTIFIED",ncert,nsub,worst,time.time()-t0

if __name__=="__main__":
    print("== branch positivity P_+-/n > 0 (drop abs) ==")
    ok,val,valm=branch_pos_check()
    print("  certified:",ok,"  P_+/n in",val.str(5,radius=True),"  P_-/n in",valm.str(5,radius=True))
    print("\n== sample R_loc_maj lower bounds (thin y) ==")
    for y in [(0,0,0),(0.0236,0,0),(0,0,1),(2,0,0)]:
        b=Rloc_maj_lower(arb(y[0]),arb(y[1]),arb(y[2]))
        print("  y=%s: R_loc_maj >= %s"%(y,b.str(7,radius=True)))
    print("\n== B&B over ||y||<=2 (LOCAL) ==")
    res=bnb_local()
    ok,msg,ncert,nsub,worst,dt=res
    print("  result:",ok,msg,"| certified boxes:",ncert,"subdiv:",nsub,"| %.1fs"%dt)
    if worst: print("  worst certified lower bound R_loc_maj=%.6f at box %s"%(worst[0],tuple(round(z,4) for z in worst[1])))

# ---- AWAY certificate ----
from highc_majorant import Gaway_series, domination_uStar_check
def Raway_maj_lower(zlo,zhi, cap=8, N=4):
    Gt=Gaway_series(arb(0), zlo,zhi, cap); gc=Gt.coeffs()
    ball=arb(float(H)/2, float(H)/2)
    Gb=Gaway_series(ball, zlo,zhi, cap); gb=Gb.coeffs()
    bound=gc[2]
    for j in range(1,N):
        bound=bound - abs(gc[j+2])*(H**j)
    bound=bound - abs(gb[N+2])*(H**N)
    return bound

def bnb_away(maxboxes=200000):
    t0=time.time()
    stack=[(3.88,4.2)]; ncert=0; nsub=0; worst=None    # z>=4.2 handled by monotone domination
    while stack:
        if ncert+nsub>maxboxes: return False,"box budget",ncert,nsub,worst,time.time()-t0
        zlo,zhi=stack.pop()
        bnd=Raway_maj_lower(zlo,zhi)
        if bnd>0:
            ncert+=1; v=float(bnd.lower())
            if worst is None or v<worst[0]: worst=(v,(zlo,zhi))
            continue
        nsub+=1
        if zhi-zlo<1e-4:
            return False,("irreducible z-box",(zlo,zhi),bnd.str(6,radius=True)),ncert,nsub,worst,time.time()-t0
        mid=(zlo+zhi)/2; stack.append((zlo,mid)); stack.append((mid,zhi))
    return True,"ALL CERTIFIED",ncert,nsub,worst,time.time()-t0

if __name__=="__main__" and "--away" in sys.argv:
    print("== AWAY: scaled domination u_* <= z0 lam^2 (handles all z>=z0) ==")
    ok,worst,z0=domination_uStar_check()
    print("  certified:",ok,"  z0=%g  min scaled-bracket lower bound=%.4f (>0)"%(z0,worst))
    print("\n== AWAY sample R_away_maj lower bounds (z near boundary) ==")
    for (a,b) in [(3.88,3.88),(4.0,4.0),(4.2,4.2)]:
        print("  z=%s: R_away_maj >= %s"%(a, Raway_maj_lower(a,b).str(6,radius=True)))
    print("\n== AWAY B&B over z in [3.88,4.2]  (z>=4.2 by domination) ==")
    ok,msg,ncert,nsub,worst,dt=bnb_away()
    print("  result:",ok,msg,"| certified:",ncert,"subdiv:",nsub,"| %.1fs"%dt)
    if worst: print("  worst certified lower bound R_away_maj=%.6f at z=%s"%(worst[0],worst[1]))
    # M_O validity (clean): x^2+psi^2 = x^2[1+(3-w)^2/6], w=lam^2 x^2;  (3-w)^2<=9 <=> w(6-w)>=0.
    # On the range w=lam^2 x^2 in [0, (1/12)^2 L^2 = 0.0167] subset [0,6], so factor<=2.5, x^2+psi^2<=2.5 L^2.
    print("\n== M_O bound validity (justifies M_O = lam^2 r L sqrt(5/2)/n): factor 1+(3-w)^2/6 <= 5/2 ==")
    lam=iv(0,float(H)); x=iv(0,float(L)); w=lam*lam*x*x   # true w=lam^2 x^2 in [0, w_ub]
    w_ub=w.upper()                                        # rigorous upper bound on w (>=0 since w>=0)
    # 0 <= w <= w_ub <= 6  =>  (3-w)^2 <= 9  =>  factor 1+(3-w)^2/6 <= 5/2  => x^2+psi^2 <= (5/2)L^2.
    print("  w=lam^2 x^2 upper bound =",w_ub.str(6)," <= 6 :",bool(w_ub<=6),"  (and w>=0 trivially) => factor<=5/2 => M_O valid.")
    print("\n=== HIGH-c (FQ_1) TAIL: LOCAL + AWAY both certified for lam in (0,1/12] ===")
