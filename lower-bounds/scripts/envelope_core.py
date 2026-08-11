"""
Certificate (ii), medium dual band — core interval mathematics of the full-S^3 envelope
branch-and-bound for the fiber-inequality dual bound

    J(c,p) = int (|p| - c|s|)_+ dgamma  <=  d(c) = (alpha/2)(sqrt(1+c^2) - c),   alpha = 3 nu,

for ALL unit cubics p = a0 psi0 + a1 psi1 + a2 psi2 + a3 psi3 (a in S^3) and a band of c.

Even/odd split: p = p_even(a0,a2) + p_odd, with the odd part bounded pointwise via the
Christoffel envelope |p_odd(s)| <= r_U sqrt(Ko(s)).  For an even-coefficient disk box centered
a = (a0,a2), circumradius rho (||a_e|| <= 1):

  Abar(s) = |p_a(s)| + rho sqrt(Ke(s)),    Ke = psi0^2 + psi2^2 = 3/2 - s^2 + s^4/2
  l = max(0, ||a|| - rho),  r_U = sqrt(1-l^2)  (max odd-coefficient norm),
                                           Ko = psi1^2 + psi3^2 = s^6/6 - s^4 + 5 s^2/2
  Ubar = int_0^inf [ (Abar + r_U sqrt(Ko) - cL s)_+ + (|Abar - r_U sqrt(Ko)| - cL s)_+ ] phi ds

(using that {|p(s)|, |p(-s)|} = {|e|+|o|, ||e|-|o||} pointwise).  The box is certified — i.e.
J(c,p) <= d(c) holds for ALL p with even part in the box and ANY odd part — iff
Ubar <= d(cU), evaluated with outward-rounded panel sums on [0, S] plus a closed-form tail
majorant on [S, inf).  Within a c-band [cL, cU] this uses the monotonicities
J(c,p) <= J(cL,p) and d(c) >= d(cU).

Runnable standalone (defaults c in [c_M, 1.75]); the band driver envelope_band.py imports
build_panels, tail_upper, Ubar, d_lower from here and parametrizes the c-tiling.
Run with the flint interpreter (see README.md).
"""
import sys, math, time
from flint import arb, ctx
ctx.prec = 256
SQRT2=arb(2).sqrt(); PI=arb.pi(); SQRT2PI=(2*PI).sqrt()
N=(arb(2)/PI).sqrt(); ALPHA=3*N; INV_SQRT2=1/SQRT2
def Phi(a): return (1+(a/SQRT2).erf())/2
def phi(s): return (s*s/(-2)).exp()/SQRT2PI
def d_lower(cU): cU=arb(cU); return arb(((ALPHA/2)*((1+cU*cU).sqrt()-cU)).lower())

def build_panels(S,npan):
    """Panels on [0,S]: per panel (s2 ball, |s| ball, sqrtKe ball, sqrtKo ball, weight_upper)."""
    panels=[]; h=S/npan
    for k in range(npan):
        sL=k*h; sU=(k+1)*h
        sb=arb((sL+sU)/2,(sU-sL)/2)
        s2=sb*sb
        sKe=(arb(3)/2 - s2 + s2*s2/2).sqrt()        # sqrt(Ke), Ke>0
        sKo=(s2*s2*s2/6 - s2*s2 + arb(5)/2*s2).sqrt()  # sqrt(Ko), Ko>=0
        w=arb((Phi(arb(sU))-Phi(arb(sL))).upper())
        panels.append((s2, sb, sKe, sKo, w))
    return panels

def tail_upper(S):
    # int_S^inf |p|+|odd| phi.  Crude: |p_even|<=1+(s^2+1)/sqrt2, |odd|<= sqrt(Ko)<= (s^3+3s)/sqrt6 ~ s^3.
    # bound the integrand positive part by (1 + (s^2+1)/sqrt2 + s^3) phi and integrate S..inf (one-sided; U is [0,inf)).
    S=arb(S); t0=1-Phi(S); t1=phi(S); t2=S*phi(S)+(1-Phi(S)); t3=(S*S+2)*phi(S)
    return (1+INV_SQRT2)*t0 + INV_SQRT2*t2 + t3   # >= int_S^inf (1+(s^2+1)/sqrt2 + s^3) phi over [S,inf)

def Ubar(a0,a2,rho,cL,panels,tailU):
    a0=arb(a0); a2=arb(a2); rho=arb(rho); cL=arb(cL)
    nrm=(a0*a0+a2*a2).sqrt(); l=nrm-rho; l_lo=arb(l.lower())
    if bool(l_lo<0): l_lo=arb(0)
    rU=(1-l_lo*l_lo).sqrt()
    total=arb(0)
    for s2,sb,sKe,sKo,w in panels:
        pa=a0+a2*(s2-1)*INV_SQRT2
        Abar=abs(pa)+rho*sKe                 # upper env of |p_even| over the disk box
        cs=cL*sb
        t1=Abar+rU*sKo-cs                     # (Abar + rU sqrtKo - cL s)
        t2=abs(Abar-rU*sKo)-cs                # (|Abar - rU sqrtKo| - cL s)
        u1=arb(t1.upper()); u2=arb(t2.upper())
        contrib=arb(0)
        if bool(u1>0): contrib=contrib+u1
        if bool(u2>0): contrib=contrib+u2
        if bool(contrib>0): total=total+contrib*w
    return arb((total+tailU).upper())

def main():
    CMAX=float(sys.argv[1]) if len(sys.argv)>1 else 1.75
    TLIMIT=float(sys.argv[2]) if len(sys.argv)>2 else 480.0
    S=8.0; npan=480; cM=0.993405
    t0=time.time()
    panels=build_panels(S,npan); tailU=arb(tail_upper(S).upper())
    print("FULL-S^3 envelope rigorous Arb B&B for (FQ_1).  c in [%.4f,%.3f], S=%.0f, npan=%d, tail=%.2e (%.1fs)"%(
        cM,CMAX,S,npan,float(tailU.mid()),time.time()-t0))
    # disk grid over (a0,a2), ||.||<=1, mod sign (a0>=0).
    def resolve_band(cL0,cU0):
        dU=d_lower(cU0)
        d0=0.08
        stk=[]
        n=int(math.ceil(1.0/d0))
        for i in range(0,n+1):           # a0 in [0,1] (mod sign)
            for j in range(-n,n+1):      # a2 in [-1,1]
                a0=i*d0; a2=j*d0
                if a0*a0+a2*a2 <= (1+2*d0)**2:
                    stk.append((a0,a2,d0,0))
        worst=arb(1e9); fl=[]; nb=0
        while stk:
            if time.time()-t0>TLIMIT: return (None,worst,fl,nb)
            a0,a2,hw,dep=stk.pop(); nb+=1
            rho=hw*math.sqrt(2.0)        # box circumradius covering [a0+-hw]x[a2+-hw]
            U=Ubar(a0,a2,rho,cL0,panels,tailU)
            m=dU-U
            if bool(m>0):
                if bool(m<worst): worst=m
            else:
                if hw<6e-4:
                    fl.append((a0,a2,hw,float(m.mid())))
                else:
                    h2=hw/2
                    for da in (-h2,h2):
                        for db in (-h2,h2):
                            stk.append((a0+da,a2+db,h2,dep+1))
        return (len(fl)==0,worst,fl,nb)
    nbands=int(sys.argv[3]) if len(sys.argv)>3 else 14
    cs=[cM*(CMAX/cM)**(i/nbands) for i in range(nbands+1)]
    c_top=cM; worst=arb(1e9); total=0; last_fail=None
    # adaptive c within each band on failure
    bstk=[(cs[i],cs[i+1]) for i in range(nbands)][::-1]
    while bstk:
        cL,cU=bstk.pop()
        ok,w,fl,nb=resolve_band(cL,cU); total+=nb
        if ok is None:
            print("  [time cap hit in band c~[%.3f,%.3f]]"%(cL,cU)); break
        if bool(w<worst): worst=w
        if ok:
            c_top=cU
        else:
            if (cU-cL)/cL>1e-3:   # bisect the c-band and retry
                cM2=math.sqrt(cL*cU); bstk.append((cM2,cU)); bstk.append((cL,cM2)); continue
            last_fail=(cL,cU,fl); break
    print("  boxes processed: %d ;  worst certified margin (rigorous): %.3e"%(total,float(worst.mid())))
    print("  ==> RIGOROUS FULL-S^3 certification J(c,p)<=d(c) for ALL unit p,  ALL c in [%.4f, %.4f]."%(cM,c_top))
    if last_fail:
        cl,cu,fl=last_fail; fl.sort(key=lambda x:x[3])
        print("  first uncertified c-band [%.4f,%.4f]; worst even-box (a0,a2,hw,margin):"%(cl,cu))
        for f in fl[:5]: print("    a0=%.4f a2=%.4f hw=%.4f margin~%.2e"%f)
    print("  elapsed %.1fs"%(time.time()-t0))

if __name__=="__main__": main()
