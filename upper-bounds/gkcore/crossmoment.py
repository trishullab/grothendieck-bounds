"""Rigorous combined-kernel S(theta) = ||Phi_3||^2 + 4 ||d_x d_y Phi_3||^2 and the
composite-GL panel remainder for its theta-average.

Phi_3(t) = sum_pa c_pa(t) G_pa(x,y; rho(t)) is the COMBINED kernel: the sum is formed
before any norm is taken, preserving the cross-term cancellation that the per-term
Minkowski split (certify_b3_* drivers) loses — that split's analytic floor is
B_3 ~ 54.5, while the combined kernel gives B_3 ~ 14.

Point values (full cancellation):

  ||Phi||^2 = (1/|d|) sum_{items m1, m2} C_{m1} conj(C_{m2})
              [ sum_{k<=K} (2 B a2)^k / k!  Mx(m1x, m2x, k) Mx(m1y, m2y, k)
                + Chernoff tail  q^{-(K+1)} sqrt(J[m1x] J[m2x] J[m1y] J[m2y]) ],

with A = Re(1/d), B = Re(r/d), d = 1 - rho(t)^2, a2 = alpha^2, item coefficients
C = c_pa(t) * (prefactor-monomial coefficient), and the 1D moments

  Mx((aa,i,up), (aa',i',up'), k) = E[ B_{aa,i}(X) B_{aa',i'}(X) (alpha h(X))^{up+up'}
                                      h(X)^k  e^{-A alpha^2 h(X)^2} ]

reduced by the exact normal form x^n = sum (a + b sqrt6) x^eps h^s to the certified
base moments I_{eps,q}(A) of rig_moment.RigMoments.base_moments (acb.integral over
[-L, L] + explicit analytic exterior-tail ball: full measure, nothing trusted).
This is the audited machinery of rig_moment.assemble_N generalized to CROSS terms
(mode keys carry their Bell degree aa; Bell products B_{aa,i} B_{aa',j} are reduced
by the same exact normal form).

Panel remainder (for the composite 4-point Gauss-Legendre theta-average): interval-
theta evaluation of the combined norm loses the cross-item cancellation at first
order in the arc width and is useless.  Instead the average uses POINT nodes plus
the classical Gauss remainder  C4 * Delta^9 * sup_panel |S^(8)|  per panel, with the
8th derivative bounded cancellation-FREE via gderiv.mode_coeffs theta-jets on the
panel interval:

  ||d_theta^a Phi~|| <= sum_pa a! * sum_mu |p^{pa}_{a,mu}| sqrt(L_X(0.49) L_Y(0.49))
                     =: sqV[a]          (valid because mu(theta) = A - |B| >= 1/2 > 0.49,
                                         certified separately over the whole circle),
  sup_panel |S^(8)|  <= sum_a C(8,a) sqV0[a] sqV0[8-a]
                      + 4 sum_a C(8,a) sqV1[a] sqV1[8-a].

Note the jets p_a are Taylor coefficients (d^a/a!), hence the explicit a! factors,
and mode_coeffs' scalar prefactor already contains c_pa(theta) d^{-1/2}, so no
further |d|^{-1} factor is applied.  (The archived per-term panel_D8 omits the a!
factors and multiplies an extra |d|^{-1}; its remainder was ~1e-3 of a ~1800 total
so its conclusion is unaffected, but the corrected form is used here.)

No floats in the trusted path.  All theta inputs are arb (exact decimal strings or
certified GL nodes).
"""
from __future__ import annotations
from collections import defaultdict
from math import comb, factorial

from flint import arb, acb, ctx as fctx

from .phi3 import Phi3
from .b3moment import B3Moment
from .rig_moment import RigMoments, normal_form, _polymul
from .gderiv import GDeriv


class CrossS:
    """Combined-kernel rigorous S(theta): point values + panel-D8 remainders."""

    def __init__(self, prec=256, L="10"):
        fctx.prec = prec
        self.prec = prec
        # B3Moment serves as the parameter/structure carrier (term_modes, a2, F);
        # its GL node tables are NOT part of this rigorous path.
        self.B3 = B3Moment(L=6, n_gl=18, n_pan=8, prec=prec)
        self.RM = RigMoments(self.B3, L=L, prec=prec)
        self.GD = GDeriv(self.B3)
        self.F = self.B3.F
        self.alpha = self.B3.alpha
        self.a2 = self.B3.a2
        self._nf2_cache = {}
        self._struct = {}
        for pa in self.F.cs:
            for extra in (0, 1):
                aa, struct, _ = self.B3.term_modes(pa, extra)
                self._struct[(pa, extra)] = (aa, struct)
        self.modes = {0: set(), 1: set()}
        for (pa, extra), (aa, struct) in self._struct.items():
            for (i, j, mons) in struct:
                for (rp, up, vp, dp), co in mons:
                    self.modes[extra].add((aa, i, up))
                    self.modes[extra].add((aa, j, vp))
        self.modes = {e: sorted(v) for e, v in self.modes.items()}
        allmodes = sorted(set(self.modes[0]) | set(self.modes[1]))
        self._R = {}
        self.gmaxsh = 0
        for m1 in allmodes:
            for m2 in allmodes:
                R = self._Rpair(m1, m2)
                self._R[(m1, m2)] = R
                for (_e, s, _c) in R:
                    self.gmaxsh = max(self.gmaxsh, s)
        self._Lt = None

    # ---- cross Bell normal form ----
    def _bb_nf2(self, aa1, i, aa2, j):
        key = (aa1, i, aa2, j)
        hit = self._nf2_cache.get(key)
        if hit is not None:
            return hit
        nf = normal_form(_polymul(self.F.B.get((aa1, i)), self.F.B.get((aa2, j))))
        self._nf2_cache[key] = nf
        return nf

    def _Rpair(self, m1, m2):
        (aa1, i, up1), (aa2, j, up2) = m1, m2
        nf = self._bb_nf2(aa1, i, aa2, j)
        sh = up1 + up2
        ap = self.alpha ** sh if sh else arb(1)
        return [(eps, s + sh, c * ap) for (eps, s), c in nf.items()]

    # ---- combined item list {(m1,m2): C} for one `extra` at acb t ----
    def combined_items(self, extra, tc, r, d):
        cm = defaultdict(lambda: acb(0))
        for pa in self.F.cs:
            aa, struct = self._struct[(pa, extra)]
            cpa = self.F.c_of(pa, tc)
            for (i, j, mons) in struct:
                for (rp, up, vp, dp), co in mons:
                    cm[((aa, i, up), (aa, j, vp))] += cpa * acb(co) * (r ** rp) * (d ** dp)
        return dict(cm)

    def theta_ctx(self, th, K):
        F = self.F
        tc = acb(th.cos(), th.sin())
        r = F.rho_of(tc)
        d = acb(1) - r * r
        A = (acb(1) / d).real
        B = (r / d).real
        absd = (d * d.conjugate()).real.sqrt()
        invd = arb(1) / absd
        beta = arb(abs(B).upper())
        q = (arb(1) + A.lower() / beta) / arb(2) if beta > arb(0) else arb(2)
        lam = arb(A.lower()) - q * beta
        I_A = self.RM.base_moments(A, self.gmaxsh + K)
        I_lam = self.RM.base_moments(lam, self.gmaxsh)
        return dict(tc=tc, r=r, d=d, A=A, B=B, invd=invd, q=q, lam=lam,
                    I_A=I_A, I_lam=I_lam, K=K)

    def _mode_tables(self, ctx, modes):
        I_A = ctx['I_A']; I_lam = ctx['I_lam']; K = ctx['K']
        Mx = {}
        for m1 in modes:
            for m2 in modes:
                if (m2, m1) in Mx:
                    Mx[(m1, m2)] = Mx[(m2, m1)]
                    continue
                R = self._R[(m1, m2)]
                col = []
                for k in range(K + 1):
                    s = acb(0)
                    for (eps, sh, c) in R:
                        s = s + c * acb(I_A[(eps, sh + k)])
                    col.append(s)
                Mx[(m1, m2)] = col
        J = {}
        for m in modes:
            s = arb(0)
            for (eps, sh, c) in self._R[(m, m)]:
                s = s + arb(c.real) * I_lam[(eps, sh)]
            J[m] = arb(s.upper()) if s.upper() > 0 else arb(0)
        return Mx, J

    def assemble_norm(self, ctx, extra):
        """Rigorous enclosure of ||sum_pa c_pa G_pa^{(extra)}||^2_{L2(gamma_2)}."""
        K = ctx['K']
        items = list(self.combined_items(extra, ctx['tc'], ctx['r'], ctx['d']).items())
        Mx, J = self._mode_tables(ctx, self.modes[extra])
        twoBa2 = acb(2) * acb(ctx['B']) * acb(self.a2)
        fact = [arb(1)]
        for k in range(1, K + 1):
            fact.append(fact[-1] * arb(k))
        w = [acb(1)]
        for k in range(1, K + 1):
            w.append(w[-1] * twoBa2)
        wk = [w[k] / acb(fact[k]) for k in range(K + 1)]
        qinvK = ctx['q'] ** (-(K + 1))
        Jsq = {m: J[m].sqrt() for m in self.modes[extra]}
        N = acb(0); Ttot = arb(0)
        for (xm, ym), c1 in items:
            for (xm2, ym2), c2 in items:
                cc = c1 * c2.conjugate()
                Ma = Mx[(xm, xm2)]; Mb = Mx[(ym, ym2)]
                sk = acb(0)
                for k in range(K + 1):
                    sk = sk + wk[k] * Ma[k] * Mb[k]
                N = N + cc * sk
                tail = qinvK * (Jsq[xm] * Jsq[xm2]) * (Jsq[ym] * Jsq[ym2])
                Ttot = Ttot + (arb(cc.abs_upper()) * tail).upper()
        return (N.real + arb(0, Ttot)) * ctx['invd']

    def S_at(self, theta, K=110):
        """Rigorous S(theta) at a point (theta: arb or exact decimal string)."""
        th = theta if isinstance(theta, arb) else arb(theta)
        ctx = self.theta_ctx(th, K)
        return self.assemble_norm(ctx, 0) + arb(4) * self.assemble_norm(ctx, 1)

    # ---- cancellation-free panel bound on sup |S^(8)| ----
    def lhalf_tables(self, lam="0.49"):
        """L_X(lam) tables for every (pa, extra); cached.  Valid for the V bounds
        because mu(theta) = A - |B| >= 1/2 > lam on the whole circle (certified
        separately by mu_check)."""
        if self._Lt is None:
            self._Lt = {(pa, extra): self.GD.lhalf_table(pa, extra, 8, lam=lam)
                        for pa in self.F.cs for extra in (0, 1)}
        return self._Lt

    def panel_S8(self, th_mid, th_rad):
        """Rigorous sup_{theta in panel} |S^(8)(theta)| via theta-jets + L-tables.

        For each term: ||d_theta^a Gtilde_pa|| <= a! sum_mu |p_{a,mu}| sqrt(Lx Ly)
        (mode_coeffs jets are Taylor coefficients and already include c_pa d^{-1/2});
        Minkowski over terms, then |n_e^(8)| <= sum_a C(8,a) sqV[a] sqV[8-a].
        """
        Lt = self.lhalf_tables()
        th_mid = th_mid if isinstance(th_mid, arb) else arb(th_mid)
        thI = th_mid + arb(0, arb(th_rad))
        D8 = {0: arb(0), 1: arb(0)}
        for extra in (0, 1):
            sqV = [arb(0)] * 9
            for pa in self.F.cs:
                _aa, polys = self.GD.mode_coeffs(pa, extra, thI, 8)
                sL = {m: Lt[(pa, extra)][m].sqrt() for m in Lt[(pa, extra)]}
                for a in range(9):
                    s = arb(0)
                    for ((i, up), (j, vp)), c in polys[a].items():
                        s = s + arb(c.abs_upper()) * sL[(i, up)] * sL[(j, vp)]
                    sqV[a] = sqV[a] + arb(factorial(a)) * s
            tot = arb(0)
            for a in range(9):
                tot = tot + arb(comb(8, a)) * sqV[a] * sqV[8 - a]
            D8[extra] = tot
        return (D8[0] + arb(4) * D8[1]).upper()

    def mu_check(self, npanels=4000, mu_min="0.49", dmin="0.3724"):
        """Certify mu(theta) = A - |B| >= mu_min and |d| >= dmin on [0, pi]
        (S(2pi - theta) = S(theta): all construction coefficients are real).
        Returns the number of failing panels (must be 0)."""
        F = self.F
        bad = 0
        for i in range(npanels):
            c = arb.pi() * (arb(i) + arb(1) / arb(2)) / arb(npanels)
            rad = arb.pi() / arb(2 * npanels)
            thI = arb(c, rad)
            tc = acb(thI.cos(), thI.sin())
            r = F.rho_of(tc); d = acb(1) - r * r
            A = (acb(1) / d).real; B = (r / d).real
            mu = A - abs(B)
            absd = (d * d.conjugate()).real.sqrt()
            if not (mu.lower() >= arb(mu_min)) or not (absd.lower() >= arb(dmin)):
                bad += 1
        return bad
