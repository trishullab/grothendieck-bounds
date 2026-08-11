#!/usr/bin/env python
"""
Certificate (ii), splice constants of the fiber inequality (FQ_1)  [fine scan + gap check].

Computes rigorous enclosures of the high-budget boundary beta_0 = beta(r_1) at
r_1 = 1.081596 (the point-check location of highbeta_monotone.py) and of the Fenchel
tangent budget beta_*(c_M) = (3N/2)(1 - c_M/sqrt(1+c_M^2)) at c_M = 0.993405 (where the
dual-envelope certificate begins), and certifies the splice condition of the coverage
lemma:

    beta_0  <  beta_*(c_M)          (certified margin ~ +1.90e-6).

Along the way it re-verifies g(r) := 3 N beta - beta^2 - (2 Phi(r) - 1) >= 0 on
[r_1, 1.0816] with fine interval balls (h = 2e-6), redundantly with the monotonicity
certificate.  The fine step matters: with coarse balls (width ~4e-4) interval conservatism
would place the certified boundary ~2e-8 ABOVE beta_*(c_M), and the two regimes would not
visibly overlap.

Run:  $FLINT scripts/highbeta_refine.py          (expected splice margin ~ +1.90e-6)
"""
from flint import arb, ctx
ctx.prec = 400
SQRT2 = arb(2).sqrt()
N = (arb(2)/arb.pi()).sqrt()
cM = arb("0.993405")
beta_star = (3*N/2)*(1 - cM/(1+cM*cM).sqrt())     # Fenchel tangent budget at c_M
def Phi(a): return (1+(arb(a)/SQRT2).erf())/2
def beta_of(r): return N*(1-(arb(r)*arb(r)/(-2)).exp())
def g_interval(rlo, rhi):                          # ball enclosure of g over [rlo, rhi]
    mid=(arb(rlo)+arb(rhi))/2; rad=(arb(rhi)-arb(rlo))/2
    r=arb(mid, rad)
    beta=N*(1-(r*r/(-2)).exp())
    d=2*Phi(r)-1
    return 3*N*beta - beta*beta - d
def num(x): return float(x.mid()) if hasattr(x,'mid') else float(x)

print("FINE re-scan of the high-beta support bound (prec=400)")
print("  beta_*(c_M) =", beta_star.str(12, radius=True))
bstar = num(beta_star)
h = 2e-6
r = 1.0816
last_ok = None
first_fail = None
while r > 1.05:
    gb = g_interval(r - h, r)
    if bool(gb > 0):
        last_ok = r - h
        r -= h
        # stop once comfortably below beta_*(c_M) by a clean 1e-6 budget margin
        if bstar - num(beta_of(last_ok)) >= 1e-6:
            break
    else:
        first_fail = (r - h, r, repr(gb))
        break
rMp = last_ok
betaMp = beta_of(rMp)
gap = beta_star - betaMp
print("  new r_M' (finest certified, h=%.0e) = %.8f" % (h, rMp))
print("  new beta_0 = beta(r_M')              =", betaMp.str(12, radius=True))
print("  g at r_M' (thin ball) =", g_interval(rMp - 1e-9, rMp + 1e-9).str(6, radius=True))
print("  gap = beta_*(c_M) - beta_0           =", gap.str(8, radius=True))
print("  RIGOROUS  beta_0 <= beta_*(c_M):", bool(gap > 0), "  margin lower bound = %.3e" % float(gap.lower()))
if first_fail:
    print("  (first uncertified interval scanning down:", first_fail[0], first_fail[1], ")")
print("  => high-beta certified for beta>=beta_0 with beta_0 < beta_*(c_M): splice CLOSED:", bool(gap > 0))
