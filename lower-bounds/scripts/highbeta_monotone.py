#!/usr/bin/env python
"""
Certificate (i'), high-budget region of the fiber inequality (FQ_1)  [point-check + monotonicity].

Proves the high-budget tail of (FQ_1) by ONE point-check plus analytic monotonicity — no
infinite grid.  With  g(r) = 3 nu beta - beta^2 - (2 Phi(r) - 1),  beta(r) = nu (1 - e^{-r^2/2}):

    g'(r) = 2 phi(r) B(r),        B(r) = r nu (1 + 2 e^{-r^2/2}) - 1,
    B increasing on r >= 1   <=>   2 e^{-r^2/2} (r^2 - 1) <= 4 e^{-3/2} < 1.

Hence  B(r0) > 0  and  g(r0) > 0  at  r0 = 1.081596  imply  g >= g(r0) > 0 for all r >= r0.
The script certifies g(r0) > 0, B(r0) > 0, 4 e^{-3/2} < 1, the r -> inf limit
g(inf) = 2 nu^2 - 1 > 0, and (as an independent double-check of the monotonicity of B) an
interval scan B'(r) > 0 on [1, 8).

Run:  $FLINT scripts/highbeta_monotone.py
"""
from flint import arb, ctx
ctx.prec=300
SQRT2=arb(2).sqrt()
N=(arb(2)/arb.pi()).sqrt()
def Phi(a): return (1+(arb(a)/SQRT2).erf())/2
def beta(r): r=arb(r); return N*(1-(-(r*r)/2).exp())
def g(r):
    r=arb(r); b=N*(1-(-(r*r)/2).exp()); return 3*N*b-b*b-(2*Phi(r)-1)
def B(r): r=arb(r); return r*N*(1+2*(-(r*r)/2).exp())-1
def Bprime(rlo,rhi):
    mid=(arb(rlo)+arb(rhi))/2; rad=(arb(rhi)-arb(rlo))/2; r=arb(mid,rad)
    return N*(1+2*(-(r*r)/2).exp()*(1-r*r))
r0=arb("1.081596"); rb=arb(r0.mid(),1e-7)
print("high-beta monotonicity certificate (Arb prec=300):")
print("  g(r0)  =",g(rb).str(8,radius=True),"  >0:",bool(g(rb)>0))
print("  B(r0)  =",B(rb).str(8,radius=True),"  >0:",bool(B(rb)>0))
print("  4 e^{-3/2} =",(4*arb("-1.5").exp()).str(8),"  <1:",bool(4*arb("-1.5").exp()<1))
print("  g(inf)=2N^2-1 =",(2*N*N-1).str(8),"  >0:",bool(2*N*N-1>0))
# rigorous interval scan B'(r)>0 on [1,8) (independent of the 4e^{-3/2} bound)
allpos=True; worst=arb(1e9); r=1.0
while r<8.0:
    bp=Bprime(r,r+0.01)
    if not bool(bp>0): allpos=False; print("  B' NOT certified at",r); break
    if bool(bp<worst): worst=bp
    r+=0.01
print("  B'(r)>0 certified on [1,8): %s  (worst lower bd %s)"%(allpos,worst.str(6)))
print("  => g increasing on [r0,inf), g>=g(r0)>0 there. (FQ_1) high-beta tail CERTIFIED.")
