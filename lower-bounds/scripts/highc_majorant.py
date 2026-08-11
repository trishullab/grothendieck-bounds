#!/usr/bin/env python
"""
Certificate (iv), high-c tail — core interval mathematics: the MOVING-CUTOFF MAJORANT.

For c >= 12 set lam = 1/c.  The dual bound J(c,p) <= d(c) is certified through an explicit
majorant of J built with a FIXED cutoff A = sqrt(3/2), which avoids a moving-root Newton step
(whose interval-dependency blowup defeats a naive Taylor model).

Moving-cutoff lemma:   int_0^L (A - x + delta)_+ w  <=  int_0^A (A - x + delta) w + phi0 Delta^2,
    w = phi(lam x) <= phi0,   |delta| <= Delta.       (boundary-layer loss <= Delta^2/2 each side.)

Single tube branch P_+-(x): integrand (P/n - x)_+ phi(lam x), with delta = P/n - A.
W_j(lam) = int_0^A x^j phi(lam x) dx = phi0 sum_m (-1)^m/(2^m m! (j+2m+1)) lam^{2m} A^{j+2m+1}
(FIXED A, no root).  I_tube <= U_loc (two branches; odd-in-(y1,y3) parts cancel):
  U_loc = 2(A W0 - W1) + 2A(1/n - 1)W0 - (2 lam^2/(sqrt6 n))W2 + (2 yE lam^3/(sqrt3 n))W2
          + phi0 (M_+^2 + M_-^2)
  M_+- <= M_E + M_O,   M_E = A(1 - 1/n) + lam^2 L^2/(sqrt6 n) + |yE| lam^3 L^2/(sqrt3 n),
                       M_O = lam^2 r L sqrt(5/2)/n.
The LOCAL chart certifies R_loc_maj = (D - U_loc - 0.03 lam^2)/lam^2 >= 0 on lam in (0, 1/12],
||y|| <= 2; the AWAY chart (Gaway_series + domination_uStar_check below) covers the rest.
The driver highc_certificate.py imports Gmaj_series, Gaway_series, domination_uStar_check.

Run standalone for the series validation:  $FLINT scripts/highc_majorant.py
"""
from flint import arb, arb_series, ctx

ctx.prec = 300
SQRT3=arb(3).sqrt(); SQRT6=arb(6).sqrt(); SQRT52=(arb(5)/2).sqrt()
INV_SQRT3=1/SQRT3; INV_SQRT6=1/SQRT6
PI=arb.pi(); PHI0=1/(2*PI).sqrt()
Nrm=(arb(2)/PI).sqrt(); ALPHA=3*Nrm
A=3/SQRT6                       # sqrt(3/2)
L=arb("1.55"); P003=arb("0.03")

def _ser(c): return arb_series([arb(z) for z in c])

def W_series(j, lam, lamsq, Mmax=10):
    """W_j(lam)=int_0^A x^j phi(lam x) dx as arb_series (lam,lamsq already series around the centre)."""
    S=_ser([0]); lpow=_ser([1]); m=0; fact=arb(1)
    while m<Mmax:
        coef=((-1)**m)/((arb(2)**m)*fact*(j+2*m+1))
        S=S + coef*lpow*(A**(j+2*m+1))
        m+=1; fact=fact*m; lpow=lpow*lamsq
    return PHI0*S

def D_series(lamsq):
    return ALPHA*((2*((1+lamsq).sqrt()+1)).inv())

def Gmaj_series(lam0, y0,y1,y3, cap, Mmax=10):
    """G_maj = D - U_loc - 0.03 lam^2 as arb_series in t around lam=lam0. y0=yE,y1,y3 are arb (box)."""
    ctx.cap=cap
    y0,y1,y3=arb(y0),arb(y1),arb(y3)
    lam=arb_series([lam0,1]); lamsq=lam*lam
    r2=y0*y0+y1*y1+y3*y3
    # r only enters the overshoot M_O as an UPPER bound; use rigorous r <= sqrt(upper(r2)).
    # (r2 keeps its tiny spurious-negative lower bound for n=sqrt(1+lam^2 r2), which stays >0.)
    r=r2.upper().sqrt()
    ninv=(1+lamsq*r2).sqrt().inv()           # 1/n
    W0=W_series(0,lam,lamsq,Mmax); W1=W_series(1,lam,lamsq,Mmax); W2=W_series(2,lam,lamsq,Mmax)
    D=D_series(lamsq)
    lam3=lam*lamsq
    # M_E, M_O (use |yE| upper)
    yEabs=abs(y0)
    M_E = A*(1-ninv) + lamsq*L*L*INV_SQRT6*ninv + yEabs*lam3*L*L*INV_SQRT3*ninv
    M_O = lamsq*r*L*SQRT52*ninv
    Mpm = M_E + M_O
    Uloc = 2*(A*W0 - W1) + 2*A*(ninv-1)*W0 - (2*lamsq*INV_SQRT6)*ninv*W2 \
           + (2*y0*lam3*INV_SQRT3)*ninv*W2 + PHI0*(2*Mpm*Mpm)
    return D - Uloc - P003*lamsq

if __name__=="__main__":
    print("STEP A: validate G_maj leading coeff vs true R_loc; TEST ball-centre tameness (no Newton).")
    cap=8
    print("\nTHIN (lam0=0) g2 of G_maj (=R_loc_maj(0)); true R_loc(0): y=0->0.094669, y=(0,0,1)->0.693083")
    for y in [(0,0,0),(0,0,1),(1,0,0),(2,0,0)]:
        G=Gmaj_series(arb(0),*y,cap); gc=G.coeffs()
        print("  y=%s: g0=%s g1=%s g2=%s g4=%s"%(y, gc[0].str(3,radius=True),gc[1].str(3,radius=True),
              gc[2].str(8,radius=True), gc[4].str(5,radius=True)))
    print("\nBALL-CENTRE [0,1/12] g-coeffs (should be TAME, no Newton):")
    ball=arb("0.0416666666667","0.0416666666667")
    for y in [(0,0,0),(2,0,0)]:
        G=Gmaj_series(ball,*y,cap); gc=G.coeffs()
        print("  y=%s: g2=%s g4=%s g6=%s"%(y, gc[2].str(4,radius=True), gc[4].str(4,radius=True), gc[6].str(4,radius=True)))

# ---- AWAY region majorant ----
def Gaway_series(lam0, zlo, zhi, cap, Mmax=10):
    """G_away = D - U_away - 0.03 lam^2 as arb_series around lam=lam0; z in [zlo,zhi] (arb interval)."""
    ctx.cap=cap
    z=arb((arb(zlo)+arb(zhi))/2,(arb(zhi)-arb(zlo))/2) if zlo!=zhi else arb(zlo)
    lam=arb_series([lam0,1]); lamsq=lam*lam
    q=(1-lamsq*z).sqrt()
    W0=W_series(0,lam,lamsq,Mmax); W1=W_series(1,lam,lamsq,Mmax); W2=W_series(2,lam,lamsq,Mmax)
    D=D_series(lamsq)
    s5z2=(arb(5)*z/2).sqrt()           # sqrt(5z/2)
    Uaway = 2*(A*W0 - W1) + 2*( A*(q-1)*W0 - q*lamsq*INV_SQRT6*W2 + lamsq*s5z2*W1 )
    Mz = A*(1-q) + lamsq*L*L*INV_SQRT6 + lamsq*L*s5z2
    Uaway = Uaway + PHI0*(2*Mz*Mz)
    return D - Uaway - P003*lamsq

def domination_uStar_check(z0="4.2", nlam=8, nx=24):
    """Certify u_* = Kperp/(p0^2+Kperp) <= z0 lam^2 on lam in[0,1/12], x in[0,L], so that for z>=z0
       the away amplitude a(u) is decreasing in z (=> z>=z0 dominated by z=z0).
       SCALED bracket (divide out lam^2): B = z0 p0(lam x)^2 - Kp_s (1 - z0 lam^2) > 0,
       Kp_s = Kperp(lam x)/lam^2 = 2.5 x^2 - (2/3) lam^2 x^4 + (1/6) lam^4 x^6.  (lam,x) B&B."""
    z0=arb(z0); hL=float(L); hh=float(arb(1)/12); worst=None; ok=True
    for i in range(nlam):
        la=i*hh/nlam; lb=(i+1)*hh/nlam; lam=arb((la+lb)/2,(lb-la)/2)
        for j in range(nx):
            xa=j*hL/nx; xb=(j+1)*hL/nx; x=arb((xa+xb)/2,(xb-xa)/2)
            l2=lam*lam; s2=l2*x*x
            p0=(3-s2)*INV_SQRT6
            Kps=arb("2.5")*x*x - (arb(2)/3)*l2*x*x*x*x + (arb(1)/6)*l2*l2*x**6
            B = z0*p0*p0 - Kps*(1 - z0*l2)
            if not bool(B>0): ok=False
            v=float(B.lower())
            if worst is None or v<worst: worst=v
    return ok, worst, float(z0)
