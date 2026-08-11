"""Test the rigorous per-arc N upper bound (point-A moments + mean-value + Chernoff)."""
import sys, time, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parents[0]))
from flint import arb, acb, ctx
from gkcore.b3moment import B3Moment
ctx.prec = 140
M = B3Moment(L=7, n_gl=20, n_pan=10, prec=140)
F = M.F

def arc_N(pa, extra, theta_mid, dtheta, K=50):
    aa, struct, xmodes = M.term_modes(pa, extra)
    Xv = M.xmode_vals(pa, extra, aa, xmodes)
    # arc enclosures
    th = arb(repr(theta_mid)) + arb(0, dtheta/2)
    tc = acb(th.cos(), th.sin())
    r_arc = F.rho_of(tc); d_arc = acb(1) - r_arc*r_arc
    A_int = (acb(1)/d_arc).real
    B_int = (r_arc/d_arc).real
    A_lo = arb(A_int.lower()); A_hi = arb(A_int.upper())
    beta = arb(abs(B_int).upper())
    absd = (d_arc*d_arc.conjugate()).real.sqrt()
    invd = arb(1)/absd                      # 1/|d|, interval (upper used at end)
    a2 = M.a2
    # moments with A as a REAL interval -> exp(-[A] a2 h^2) is tight (monotone)
    Mx = M.moments(Xv, xmodes, A_int, K)
    # Chernoff q, lam
    if beta > arb(0):
        q = (arb(1) + A_lo/beta)/arb(2)
    else:
        q = arb(2)
    lam = A_lo - q*beta
    Labs = M.moments_abs(Xv, xmodes, lam, [0])   # m=0
    def Mxa(p, q_, k):
        return Mx[(p, q_, k)]
    # cmap at r_arc
    cm = M.cmap_at(struct, r_arc, d_arc)
    # 2 B a2 (interval)
    twoBa2 = acb(2)*acb(B_int)*acb(a2)
    fact = [arb(1)]
    for k in range(1, K+1): fact.append(fact[-1]*arb(k))
    qinvK = q ** (-(K + 1))
    N = acb(0); Ttot = arb(0)
    items = list(cm.items())
    for (xm, ym), c1 in items:
        for (xm2, ym2), c2 in items:
            cc = c1 * c2.conjugate()
            sk = acb(0)
            for k in range(K + 1):
                sk = sk + (twoBa2 ** k / acb(fact[k])) * acb(Mxa(xm, xm2, k)) * acb(Mxa(ym, ym2, k))
            N = N + cc * sk
            # Chernoff bound on the omitted k>K terms: |cc| * qinvK * Labs * Labs
            tail = qinvK * Labs[(xm, xm2, 0)] * Labs[(ym, ym2, 0)]
            Ttot = Ttot + (arb(cc.abs_upper()) * tail).upper()
    Nr = (N.real + arb(0, Ttot)) * invd
    return Nr, A_lo, A_hi, beta, q

for dth in (0.0, 0.02, 0.05):
    t0 = time.time()
    Nr, A_lo, A_hi, beta, q = arc_N((0,3), 1, 0.489, dth, K=50)
    print(f"dtheta={dth}: N_upper={Nr.upper().str(8)}  width={(arb(Nr.upper())-arb(Nr.lower())).str(4)}  "
          f"A=[{A_lo.str(5)},{A_hi.str(5)}] beta={beta.str(4)} q={q.str(4)}  [{time.time()-t0:.1f}s]")
