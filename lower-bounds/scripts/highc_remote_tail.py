#!/usr/bin/env python
"""
Certificate (iv), localization + far-tail allowance for the high-c charts (c >= 12).

For ANY unit cubic p, Cauchy-Schwarz (Christoffel) gives |p(s)|^2 <= K(s) := sum_j psi_j(s)^2
= 3/2 + (3/2)s^2 - (1/2)s^4 + (1/6)s^6.  With x = s^2 and

    F_c(x) := c^2 x - (3/2 + (3/2)x - x^2/2 + x^3/6),

the active condition |p(s)| >= c s implies F_c(s^2) <= 0.  This script certifies, for ALL
c >= 12:

 (1) LOCALIZATION:  F_c > 0 on [(1.5/c)^2, 1.55^2 c].  F_c'(x) = c^2 - 3/2 + x - x^2/2 is a
     downward parabola, positive at the left endpoint, so F_c is increasing-then-decreasing
     on the interval and its minimum is at an endpoint.  Certified endpoints:
       left :  F_c((1.5/c)^2) = 3/4 - (3/2)u + u^2/2 - u^3/6 > 0,  u = 2.25/c^2 in (0, 1/64];
       right:  G(c) := F_c(1.55^2 c) = a c^3 + (b^4/2)c^2 - (3/2)b^2 c - 3/2,  b = 1.55,
               a = b^2(1 - b^4/6) > 0,  with G(12) > 0 and G'(c) >= G'(12) > 0.
     Hence every active point has  c s < 1.5 (< L = 1.55)  or  s > 1.55 sqrt(c).

 (2) FAR-TAIL ALLOWANCE:  on the remote ray, (|p(s)| - c|s|)_+ <= sqrt(K(s)) <= s^3
     (for s >= 2:  K <= s^6  <=>  9 + 9 s^2 <= 3 s^4 + 5 s^6, true since 3 s^4 >= 12 s^2).
     Using int_a^inf s^3 phi ds = (a^2 + 2) phi(a) on both half-lines,
        J_rem <= 2 (1.55^2 c + 2) phi(1.55 sqrt c) =: t(c)/c^3 ,
     and t(c) <= 0.03 for all c >= 12, because t(12) <= 0.03 and
        (ln t)'(c) = 3/c + b^2/(b^2 c + 2) - b^2/2
                  <= 3/12 + b^2/(12 b^2 + 2) - b^2/2  <  0 .

 So J_rem <= 0.03/c^3, i.e. the remote components contribute at most 0.03 lam^2 to the scaled
 integral I(lam, p).  This is exactly the reserve 0.03 lam^2 (P003) deducted inside
 G_maj/G_away in highc_majorant.py: certifying (D - U - 0.03 lam^2)/lam^2 > 0 on the central
 window therefore certifies the full dual bound  J(c,p) <= d(c).

Run:  $FLINT scripts/highc_remote_tail.py          (expected: t(12) ~ 0.0233 <= 0.03)
"""
from flint import arb, ctx
ctx.prec = 300
TWOPI = 2*arb.pi()
def phi(s): s = arb(s); return (s*s/(-2)).exp()/TWOPI.sqrt()
b = arb("1.55")

ok = True
def chk(label, val, cond):
    global ok
    ok = ok and bool(cond)
    print("  %-58s %s   certified: %s" % (label, val, bool(cond)))

print("high-c localization + far-tail certificate (Arb prec=300), all c >= 12:")

print("(1) localization endpoints of F_c > 0 on [(1.5/c)^2, 1.55^2 c]:")
# left endpoint, uniform in c >= 12:  u = 2.25/c^2 in (0, 1/64]; ball [0, 1/64] (exact dyadic)
ub = arb("0.0078125", "0.0078125")
Lleft = arb(3)/4 - (arb(3)/2)*ub + ub*ub/2 - ub*ub*ub/6
chk("left  F = 3/4 - (3/2)u + u^2/2 - u^3/6, u in [0,1/64]", Lleft.str(8, radius=True), Lleft > 0)
# right endpoint G(c), certified at c=12 and increasing beyond
a = b*b*(1 - b**4/6)
chk("right leading coeff a = b^2(1-b^4/6)", a.str(8, radius=True), a > 0)
G12 = a*(12**3) + (b**4/2)*144 - (arb(3)/2)*b*b*12 - arb(3)/2
chk("right G(12)", G12.str(8, radius=True), G12 > 0)
Gp12 = 3*a*144 + (b**4)*12 - (arb(3)/2)*b*b
chk("right G'(12) = 3a*144 + 12 b^4 - (3/2)b^2  (G' increasing)", Gp12.str(8, radius=True), Gp12 > 0)
# interior: F_c' is a downward parabola with F_c'(left) >= 144 - 3/2 - (1/64)^2/2 + 0 > 0 (analytic)

print("(2) far-tail allowance t(c) = c^3 * 2(1.55^2 c + 2) phi(1.55 sqrt c) <= 0.03:")
t12 = arb(12)**3 * 2*(b*b*12 + 2)*phi(b*arb(12).sqrt())
chk("t(12)", t12.str(8, radius=True), t12 < arb("0.03"))
brk = arb(3)/12 + b*b/(12*b*b + 2) - b*b/2
chk("(ln t)' upper bound 3/12 + b^2/(12b^2+2) - b^2/2", brk.str(8, radius=True), brk < 0)

print("=> active sets: central cs < 1.5 < L = 1.55, remote s > 1.55 sqrt(c);")
print("   J_rem <= 0.03/c^3 for ALL c >= 12 — the 0.03 lam^2 reserve inside G_maj/G_away pays for it.")
print("REMOTE TAIL CERTIFIED:", ok)
