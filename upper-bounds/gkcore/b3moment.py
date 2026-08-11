"""Rigorous per-arc upper bound on N_{p,a,extra}(rho(theta)) via the 1D-moment
factorization (point-A moments + mean-value A-enclosure + Chernoff k-tail).

N(r) = (1/|d|) sum_{(xm,ym),(xm',ym')} c_{xm,ym}(r) cbar_{xm',ym'}(r)
        [ sum_{k=0}^K (2 B a2)^k/k! Mx(xm,xm',k) Mx(ym,ym',k) + Chernoff tail ],
A=Re(1/d), B=Re(r/d), a2=alpha^2, c(r,d) the W-mode coefficients,
Mx(p,p',k) = E[ X_p(X) X_p'(X) h(X)^k exp(-A alpha^2 h(X)^2) ],  X_{(i,s)}=B_{aa,i}(x)(alpha h)^s.

Moments at POINT A via certified GL nodes (tight); A-interval over the arc handled by
mean-value:  Mx(k) in arc  subset  Mx(A_mid,k) +/- (dA/2) alpha^2 Mabs(A_-,k+2),
Mabs(A_-,m)=E[|X X| h^m exp(-A_- a2 h^2)] (point, monotone upper since A>=A_-).
Chernoff tail: sum_{k>K}(2|B|a2)^k/k!|h_x h_y|^k <= q^{-(K+1)} e^{...}, giving
 tail <= q^{-(K+1)} Labs(.,.;lam) Labs(.,.;lam), lam=A_- - q*beta, q in (1, A_-/beta).
"""
from __future__ import annotations
from collections import defaultdict
from flint import arb, acb, ctx as fctx
from .phi3 import Phi3


class B3Moment:
    def __init__(self, L=7, n_gl=20, n_pan=10, prec=140):
        from kg_certificate.bseries.gauss_legendre import (
            certify_gl_nodes_weights, certified_scale_gl_to_interval)
        fctx.prec = prec
        self.prec = prec
        self.F = F = Phi3()
        self.alpha = arb(F.alpha)
        self.a2 = self.alpha * self.alpha
        sqrt6 = arb(6).sqrt()
        refn, refw = certify_gl_nodes_weights(n_gl, prec=prec)
        La = arb(L); pw = (arb(2) * La) / arb(n_pan)
        nodes, wts = [], []
        for pp in range(n_pan):
            al = -La + arb(pp) * pw; bl = al + pw
            sn, sw = certified_scale_gl_to_interval(refn, refw, al, bl)
            nodes += sn; wts += sw
        isp = arb(1) / (arb(2) * arb.pi()).sqrt()
        self.xs = nodes
        self.h = [(z**3 - arb(3) * z) / sqrt6 for z in nodes]          # h(x_i), arb
        self.base = [wts[i] * (-nodes[i]**2 / arb(2)).exp() * isp       # w_i * gamma weight
                     for i in range(len(nodes))]
        self.ah = [self.alpha * hh for hh in self.h]                    # alpha h
        self.n = len(nodes)
        # per-term cache of x-mode evaluations (independent of r/A)
        self._xmode_cache = {}

    # ---- term structure ----
    def term_modes(self, pa, extra):
        """Return (aa, ijlist, xmodes set, builder of cmap(r,d))."""
        F = self.F; p, a = pa; aa = a + extra
        ijlist = ([(i, j) for i in range(1, aa + 1) for j in range(1, aa + 1)] if p == 0
                  else [(i, j) for i in range(aa + 1) for j in range(aa + 1)])
        ijlist = [(i, j) for (i, j) in ijlist
                  if F.B.get((aa, i)) is not None and F.B.get((aa, j)) is not None]
        # which (xmode=(i,up)) appear
        xmodes = set()
        struct = []  # (i, j, pidx, [(rp,up,vp,dp,co)...])
        for (i, j) in ijlist:
            pidx = (0, i - 1, j - 1) if p == 0 else (p - 1, i, j)
            mons = list(F.pref[pidx].items())
            struct.append((i, j, mons))
            for (rp, up, vp, dp), co in mons:
                xmodes.add((i, up)); xmodes.add((j, vp))
        return aa, struct, sorted(xmodes)

    def xmode_vals(self, pa, extra, aa, xmodes):
        """X_{(i,s)}(x_node) for all nodes (arb), cached per (pa,extra)."""
        key = (pa, extra)
        if key in self._xmode_cache:
            return self._xmode_cache[key]
        F = self.F
        out = {}
        for (i, s) in xmodes:
            Bv = [F._bell_eval(aa, i, acb(z)).real for z in self.xs]   # B_{aa,i}(x_i), arb
            out[(i, s)] = [Bv[k] * (self.ah[k] ** s) for k in range(self.n)]
        self._xmode_cache[key] = out
        return out

    def cmap_at(self, struct, r, d):
        """W-mode coeffs c_{(xmode),(ymode)}(r,d) as acb (r,d may be intervals)."""
        cm = defaultdict(lambda: acb(0))
        for (i, j, mons) in struct:
            for (rp, up, vp, dp), co in mons:
                cm[((i, up), (j, vp))] += acb(co) * (r ** rp) * (d ** dp)
        return cm

    # ---- moment matrices at point A ----
    def moments(self, Xv, xmodes, A_pt, kmax):
        """Mx[(xa,xb,k)] (signed) at point A; also returns helper for k-pow."""
        aA = A_pt * self.a2
        EX = [(-aA * (self.h[i] ** 2)).exp() for i in range(self.n)]
        basef = [self.base[i] * EX[i] for i in range(self.n)]
        hp = [[arb(1)] for _ in range(self.n)]
        for i in range(self.n):
            for k in range(1, kmax + 1):
                hp[i].append(hp[i][-1] * self.h[i])
        Mx = {}
        for ia, xa in enumerate(xmodes):
            Xa = Xv[xa]
            for xb in xmodes[ia:]:
                Xb = Xv[xb]
                col = [Xa[i] * Xb[i] for i in range(self.n)]
                for k in range(kmax + 1):
                    s = arb(0)
                    for i in range(self.n):
                        s += basef[i] * hp[i][k] * col[i]
                    Mx[(xa, xb, k)] = s
                    Mx[(xb, xa, k)] = s
        return Mx

    def point_N(self, pa, extra, theta, K=40):
        """Tight rigorous N_{p,a,extra}(rho(e^{i theta})) at a POINT theta."""
        F = self.F; a2 = self.a2
        aa, struct, xmodes = self.term_modes(pa, extra)
        Xv = self.xmode_vals(pa, extra, aa, xmodes)
        th = arb(theta) if not isinstance(theta, arb) else theta
        tc = acb(th.cos(), th.sin())
        r = F.rho_of(tc); d = acb(1) - r * r
        A = (acb(1) / d).real          # point A
        B = (r / d).real               # point B
        absd = (d * d.conjugate()).real.sqrt()
        invd = arb(1) / absd
        Mx = self.moments(Xv, xmodes, A, K)
        # Chernoff tail params
        beta = arb(abs(B).upper())
        q = (arb(1) + A.lower() / beta) / arb(2) if beta > arb(0) else arb(2)
        lam = arb(A.lower()) - q * beta
        Labs = self.moments_abs(Xv, xmodes, lam, [0])
        qinvK = q ** (-(K + 1))
        cm = self.cmap_at(struct, r, d)
        twoBa2 = acb(2) * acb(B) * acb(a2)
        fact = [arb(1)]
        for k in range(1, K + 1): fact.append(fact[-1] * arb(k))
        N = acb(0); Ttot = arb(0)
        items = list(cm.items())
        for (xm, ym), c1 in items:
            for (xm2, ym2), c2 in items:
                cc = c1 * c2.conjugate()
                sk = acb(0)
                for k in range(K + 1):
                    sk = sk + (twoBa2 ** k / acb(fact[k])) * acb(Mx[(xm, xm2, k)]) * acb(Mx[(ym, ym2, k)])
                N = N + cc * sk
                tail = qinvK * Labs[(xm, xm2, 0)] * Labs[(ym, ym2, 0)]
                Ttot = Ttot + (arb(cc.abs_upper()) * tail).upper()
        return (N.real + arb(0, Ttot)) * invd

    def moments_abs(self, Xv, xmodes, A_pt, klist):
        """Mabs[(xa,xb,m)] = E[|X X| h^m exp(-A alpha^2 h^2)] (>=0) at point A, m in klist."""
        aA = A_pt * self.a2
        EX = [(-aA * (self.h[i] ** 2)).exp() for i in range(self.n)]
        basef = [self.base[i] * EX[i] for i in range(self.n)]
        habs = [abs(self.h[i]) for i in range(self.n)]
        hp = {0: [arb(1)] * self.n}
        mm = max(klist)
        cur = [arb(1)] * self.n
        for m in range(1, mm + 1):
            cur = [cur[i] * habs[i] for i in range(self.n)]
            hp[m] = cur
        Ma = {}
        for ia, xa in enumerate(xmodes):
            for xb in xmodes[ia:]:
                col = [abs(Xv[xa][i] * Xv[xb][i]) for i in range(self.n)]
                for m in klist:
                    s = arb(0)
                    for i in range(self.n):
                        s += basef[i] * hp[m][i] * col[i]
                    Ma[(xa, xb, m)] = s; Ma[(xb, xa, m)] = s
        return Ma
