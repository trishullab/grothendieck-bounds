"""theta-derivatives of the kernel G_{p,a} via theta-jets, for the composite-GL
remainder bound D8 (Cauchy-Schwarz on L2 norms).

Key identity (validated):  with  c_pa(theta) the outer coefficient and
    Gtilde_theta(x,y) = c_pa(theta) * d^{-1/2} * exp(-Q/(2d)) * sum_mu c_mu(r,d) X_mu(x,y),
    Q = u^2 - 2 r u v + v^2,  u = alpha h(x),  v = alpha h(y),
one has   g_pa(theta) := |c_pa|^2 N(theta) = || Gtilde_theta ||^2_{L2(gamma_x gamma_y)} .

ALL theta-dependence is through the scalars  r, d, 1/d, r/d, d^{-1/2}, c_pa.
Hence  d_theta^n Gtilde = n! * e^{-Q/(2d)|_theta0} * poly_n(u,v)   where poly_n is an
X-mode polynomial whose (complex) coefficients are got by theta-jet arithmetic, and
    V_n(theta) := || d_theta^n Gtilde ||^2 = (n!)^2 * < poly_n, poly_n >
is computed by the SAME moment factorization as point_N (point A=Re(1/d), B=Re(r/d)
Gaussian measure + Chernoff k-tail).  V_0 reproduces |c_pa|^2 * point_N exactly.

Cauchy-Schwarz then gives, with Lambda_n = sup_theta V_n(theta),
    sup_theta |d_theta^8 g| <= sum_{n=0}^8 C(8,n) sqrt(Lambda_n Lambda_{8-n}) =: D8.
"""
from __future__ import annotations
from collections import defaultdict
from math import comb, factorial
from flint import arb, acb, arb_mat, acb_mat

from .b3moment import B3Moment


# --------------------------------------------------------------------------- #
#  theta-jet arithmetic:  jet = [c_0, c_1, ..., c_N],  f(theta0+e) = sum c_k e^k
#  (so c_k = d_theta^k f / k!).  All entries acb.
# --------------------------------------------------------------------------- #
def jadd(p, q):
    n = max(len(p), len(q))
    return [(p[i] if i < len(p) else acb(0)) + (q[i] if i < len(q) else acb(0))
            for i in range(n)]

def jscale(p, s):
    s = acb(s)
    return [c * s for c in p]

def jmul(p, q, N):
    r = [acb(0)] * (N + 1)
    for i in range(min(len(p), N + 1)):
        pi = p[i]
        for j in range(min(len(q), N + 1 - i)):
            r[i + j] = r[i + j] + pi * q[j]
    return r

def jrecip(p, N):
    q = [acb(0)] * (N + 1)
    q[0] = acb(1) / p[0]
    for k in range(1, N + 1):
        s = acb(0)
        for i in range(1, k + 1):
            if i < len(p):
                s = s + p[i] * q[k - i]
        q[k] = -q[0] * s
    return q

def jsqrt(p, N):
    q = [acb(0)] * (N + 1)
    q[0] = p[0].sqrt()
    for k in range(1, N + 1):
        s = acb(0)
        for i in range(1, k):
            s = s + q[i] * q[k - i]
        q[k] = (p[k] - s) / (acb(2) * q[0])
    return q

def jpow_int(base, invbase, e, N):
    """base^e (e integer, negative uses invbase) as a jet."""
    if e == 0:
        return [acb(1)] + [acb(0)] * N
    b = base if e > 0 else invbase
    out = [acb(1)] + [acb(0)] * N
    for _ in range(abs(e)):
        out = jmul(out, b, N)
    return out

def series_jet(coeffs, theta0, N):
    """jet of sum_n coeff_n e^{i n theta} at theta0 (coeffs: {n: acb})."""
    out = [acb(0)] * (N + 1)
    th = arb(theta0)
    for n, co in coeffs.items():
        co = acb(co)
        en = acb(0, arb(n) * th).exp()          # e^{i n theta0}
        inn = acb(0, n)                          # i n
        pw = acb(1); fk = 1
        for k in range(N + 1):
            out[k] = out[k] + co * en * pw / acb(fk)
            pw = pw * inn
            fk = fk * (k + 1)
    return out


# --------------------------------------------------------------------------- #
class GDeriv:
    """Computes V_n(theta) = || d_theta^n Gtilde_{pa,extra} ||^2 for n=0..Nmax."""

    def __init__(self, M: B3Moment | None = None, L=6, n_gl=18, n_pan=8, prec=110):
        self.M = M if M is not None else B3Moment(L=L, n_gl=n_gl, n_pan=n_pan, prec=prec)
        self.F = self.M.F
        self.a2 = self.M.a2

    # ---- X-mode node values for an arbitrary (i, s) set ----
    def _xmode_vals(self, aa, modes):
        F = self.F; Mh = self.M
        bell = {}
        out = {}
        for (i, s) in modes:
            if i not in bell:
                bell[i] = [F._bell_eval(aa, i, acb(z)).real for z in Mh.xs]
            Bv = bell[i]
            out[(i, s)] = [Bv[k] * (Mh.ah[k] ** s) for k in range(Mh.n)]
        return out

    # ---- build poly_n mode-coefficient dicts (n=0..N) at point theta ----
    def mode_coeffs(self, pa, extra, theta, N):
        F = self.F
        aa, struct, _ = self.M.term_modes(pa, extra)
        th = arb(theta)
        # scalar jets
        rj = series_jet(F.rho, th, N)
        cj = series_jet(F.cs[pa], th, N)
        dj = jadd([acb(1)], jscale(jmul(rj, rj, N), -1))     # d = 1 - r^2
        invd = jrecip(dj, N)                                 # 1/d
        rdj = jmul(rj, invd, N)                              # r/d
        dinvsqrt = jrecip(jsqrt(dj, N), N)                   # d^{-1/2}
        Pscalar = jmul(cj, dinvsqrt, N)                      # c_pa * d^{-1/2}
        # r^rp, d^dp power cache
        rpow = {}; dpow = {}
        def Rp(e):
            if e not in rpow: rpow[e] = jpow_int(rj, None, e, N)
            return rpow[e]
        def Dp(e):
            if e not in dpow: dpow[e] = jpow_int(dj, invd, e, N)
            return dpow[e]
        # cmode_jet[mu] = sum_mons co r^rp d^dp ; mu = ((i,up),(j,vp))
        cmode = {}
        for (i, j, mons) in struct:
            for (rp, up, vp, dp), co in mons:
                mu = ((i, up), (j, vp))
                term = jscale(jmul(Rp(rp), Dp(dp), N), acb(co))
                cmode[mu] = jadd(cmode.get(mu, [acb(0)] * (N + 1)), term)
        # Pmode_jet[mu] = Pscalar * cmode[mu]
        Pmode = {mu: jmul(Pscalar, v, N) for mu, v in cmode.items()}
        # exp-jet of Phi - Phi0:  Phi_l (l>=1): coeff u^2,v^2 = -1/2 invd[l]; uv = rd[l]
        # p_0 = {(0,0):1};  p_m = (1/m) sum_{l=1}^m l * (Phi_l . p_{m-l})
        half = acb(-1) / acb(2)
        p = [None] * (N + 1)
        p[0] = {(0, 0): acb(1)}
        for m in range(1, N + 1):
            acc = defaultdict(lambda: acb(0))
            for l in range(1, m + 1):
                c_uu = half * invd[l] * acb(l)
                c_uv = rdj[l] * acb(l)
                for (du, dv), pc in p[m - l].items():
                    acc[(du + 2, dv)] += c_uu * pc
                    acc[(du, dv + 2)] += c_uu * pc
                    acc[(du + 1, dv + 1)] += c_uv * pc
            invm = acb(1) / acb(m)
            p[m] = {k: v * invm for k, v in acc.items()}
        # poly_n[mu'] = sum_{m=0}^n sum_mu Pmode[mu][n-m] * p_m[(du,dv)]
        polys = []
        for n in range(N + 1):
            pn = defaultdict(lambda: acb(0))
            for m in range(n + 1):
                pm = p[m]
                for ((i, up), (j, vp)), jet in Pmode.items():
                    s = jet[n - m]
                    for (du, dv), pc in pm.items():
                        pn[((i, up + du), (j, vp + dv))] += s * pc
            polys.append(dict(pn))
        return aa, polys

    # ---- moment setup: returns (polys, bil) where bil(pp,qq) = <pp, qq> ----
    def _setup(self, pa, extra, theta, N, Kbase=40):
        Mh = self.M
        aa, polys = self.mode_coeffs(pa, extra, theta, N)
        modes = set()
        for pn in polys:
            for ((i, up), (j, vp)) in pn:
                modes.add((i, up)); modes.add((j, vp))
        Xv = self._xmode_vals(aa, modes)
        xmodes = sorted(modes)
        th = arb(theta)
        tc = acb(th.cos(), th.sin())
        r = self.F.rho_of(tc); d = acb(1) - r * r
        A = (acb(1) / d).real; B = (r / d).real
        a2 = self.a2
        # ---- direct 2D real-grid inner product (exact: no k-series, no tail) ----
        #   <pp,qq> = sum_{i,j} W[i,j] pp(x_i,y_j) conj(qq(x_i,y_j)),
        #   W[i,j] = base_i base_j exp(-A a2 (h_i^2+h_j^2) + 2 B a2 h_i h_j)
        #   (= the 2D Gaussian quadrature of |Gtilde|^2 over the fixed GL nodes; the
        #    k-sum of the old factorization reconstructs exactly exp(2 B a2 h_i h_j)).
        nx = len(xmodes)
        idx = {m: p for p, m in enumerate(xmodes)}
        nn = Mh.n; hh = Mh.h; base = Mh.base
        Xmat = acb_mat(nn, nx)
        for a, m in enumerate(xmodes):
            col = Xv[m]
            for i in range(nn):
                Xmat[i, a] = acb(col[i])
        XmatT = Xmat.transpose()
        Aa = A * a2; twoBa = arb(2) * B * a2
        ah2 = [Aa * (hh[i] * hh[i]) for i in range(nn)]
        W = [None] * nn
        for i in range(nn):
            bi = base[i]; hi = hh[i]; ai = ah2[i]
            row = [bi * base[j] * (-(ai + ah2[j]) + twoBa * hi * hh[j]).exp()
                   for j in range(nn)]
            W[i] = row
        gcache = {}
        def grideval(pp):
            key = id(pp)
            hit = gcache.get(key)
            if hit is not None:
                return hit
            C = acb_mat(nx, nx)
            for (xm, ym), c in pp.items():
                C[idx[xm], idx[ym]] = c
            PP = Xmat * C * XmatT                      # PP[i,j] = pp(x_i, y_j)
            PPl = [[PP[i, j] for j in range(nn)] for i in range(nn)]
            PPc = [[PPl[i][j].conjugate() for j in range(nn)] for i in range(nn)]
            gcache[key] = (PPl, PPc)
            return gcache[key]

        def bil(pp, qq):
            """< pp, qq > = sum_{i,j} W[i,j] pp(x_i,y_j) conj(qq(x_i,y_j))  (exact)."""
            PPl, _ = grideval(pp)
            _, QQc = grideval(qq)
            s = acb(0)
            for i in range(nn):
                Wi = W[i]; Pi = PPl[i]; Qi = QQc[i]
                si = acb(0)
                for j in range(nn):
                    si = si + Wi[j] * Pi[j] * Qi[j]
                s = s + si
            return s
        return polys, bil

    # ---- V_n for n=0..N at point theta ----
    def vnorms(self, pa, extra, theta, N, Kbase=40):
        polys, bil = self._setup(pa, extra, theta, N, Kbase)
        out = []
        for n, pn in enumerate(polys):
            nf2 = arb(factorial(n)) ** 2
            out.append(nf2 * bil(pn, pn).real)
        return out

    # ---- RIGOROUS high derivatives: bilinears via acb.integral base moments ----
    def _setup_rig(self, pa, extra, theta, N, K):
        """Like _setup but the moment matrices T_k come from rigorous base moments
        I_{eps,q}(A) (acb.integral) instead of the trusted GL node sum."""
        from .rig_moment import RigMoments
        if getattr(self, "_RM", None) is None:
            self._RM = RigMoments(self.M, L="10", prec=self.M.prec)
        RM = self._RM; a2 = self.a2
        aa, polys = self.mode_coeffs(pa, extra, theta, N)
        modes = set()
        for pn in polys:
            for ((i, up), (j, vp)) in pn:
                modes.add((i, up)); modes.add((j, vp))
        xmodes = sorted(modes); nx = len(xmodes)
        idx = {m: p for p, m in enumerate(xmodes)}
        th = arb(theta) if not isinstance(theta, arb) else theta
        tc = acb(th.cos(), th.sin())
        r = self.F.rho_of(tc); d = acb(1) - r * r
        A = (acb(1) / d).real; B = (r / d).real
        beta = arb(abs(B).upper())
        q = (arb(1) + A.lower() / beta) / arb(2) if beta > arb(0) else arb(2)
        lam = arb(A.lower()) - q * beta
        Rab = {}; maxsh = 0
        for a_ in xmodes:
            for b_ in xmodes:
                R = RM._Rab(aa, a_, b_); Rab[(a_, b_)] = R
                for (_e, s, _c) in R: maxsh = max(maxsh, s)
        I_A = RM.base_moments(A, maxsh + K)
        I_lam = RM.base_moments(lam, maxsh)
        Tk = []
        for k in range(K + 1):
            Mmat = acb_mat(nx, nx)
            for p in range(nx):
                xp = xmodes[p]
                for qd in range(p, nx):
                    val = acb(0)
                    for (eps, s, c) in Rab[(xp, xmodes[qd])]:
                        val = val + c * acb(I_A[(eps, s + k)])
                    Mmat[p, qd] = val; Mmat[qd, p] = val
            Tk.append(Mmat)
        vJ = [arb(0)] * nx
        for p in range(nx):
            s = arb(0)
            for (eps, sh, c) in Rab[(xmodes[p], xmodes[p])]:
                s = s + arb(c.real) * I_lam[(eps, sh)]
            u = s.upper(); vJ[p] = arb(u).sqrt() if u > 0 else arb(0)
        qinvK = q ** (-(K + 1))
        twoBa2 = acb(2) * acb(B) * acb(a2)
        fact = [arb(1)]
        for k in range(1, K + 1): fact.append(fact[-1] * arb(k))
        wk = [acb(1)]
        for k in range(1, K + 1): wk.append(wk[-1] * twoBa2)
        wk = [wk[k] / acb(fact[k]) for k in range(K + 1)]

        def bil(pp, qq):
            C1 = acb_mat(nx, nx); C2dag = acb_mat(nx, nx)
            Spp = arb(0); Sqq = arb(0)
            for (xm, ym), c in pp.items():
                C1[idx[xm], idx[ym]] = c
                Spp = Spp + arb(c.abs_upper()) * vJ[idx[xm]] * vJ[idx[ym]]
            for (xm, ym), c in qq.items():
                C2dag[idx[ym], idx[xm]] = c.conjugate()
                Sqq = Sqq + arb(c.abs_upper()) * vJ[idx[xm]] * vJ[idx[ym]]
            val = acb(0)
            for k in range(K + 1):
                val = val + wk[k] * (Tk[k] * C1 * Tk[k] * C2dag).trace()
            tail = (qinvK * Spp * Sqq).upper()
            return acb(val.real + arb(0, tail), val.imag + arb(0, tail))
        return polys, bil

    # ---- cancellation-free panelwise D8 via Minkowski/AM-GM (no k-series, immune to 0,pi) ----
    def lhalf_table(self, pa, extra, N, lam="0.49"):
        """L_X(lam) = int |X|^2 e^{-lam alpha^2 h^2} dgamma for every x-mode in poly_0..N
        (positive 1D integral; upper bound).  Used by panel_D8 (valid since mu(theta)>=1/2>lam)."""
        from .rig_moment import RigMoments
        if getattr(self, "_RM", None) is None:
            self._RM = RigMoments(self.M, L="10", prec=self.M.prec)
        RM = self._RM
        aa, _, _ = self.M.term_modes(pa, extra)
        _, polys = self.mode_coeffs(pa, extra, arb("1.0"), N)
        modes = set()
        for pn in polys:
            for ((i, up), (j, vp)) in pn:
                modes.add((i, up)); modes.add((j, vp))
        Rm = {}; maxsh = 0
        for m in modes:
            R = RM._Rab(aa, m, m); Rm[m] = R
            for (_e, s, _c) in R: maxsh = max(maxsh, s)
        I_lam = RM.base_moments(arb(lam), maxsh)
        Lt = {}
        for m in modes:
            s = arb(0)
            for (eps, sh, c) in Rm[m]:
                s = s + arb(c.real) * I_lam[(eps, sh)]
            Lt[m] = arb(s.upper())
        return Lt

    def panel_D8(self, pa, extra, th_mid, th_rad, Lt, N=8):
        """Rigorous D_{8,I} >= sup_{theta in I}|g^{(8)}| on panel I=[th_mid +/- th_rad],
        via V_a(theta) <= |d|^{-1}(sum_mu |p_{a,mu}| sqrt(Lx Ly))^2 + Cauchy-Schwarz."""
        thI = arb(th_mid, th_rad)
        _, polys = self.mode_coeffs(pa, extra, thI, N)
        tc = acb(thI.cos(), thI.sin())
        r = self.F.rho_of(tc); d = acb(1) - r * r
        Dinv = (arb(1) / (d * d.conjugate()).real.sqrt()).upper()
        sL = {m: Lt[m].sqrt() for m in Lt}
        V = []
        for a in range(N + 1):
            S = arb(0)
            for ((i, up), (j, vp)), c in polys[a].items():
                S = S + arb(c.abs_upper()) * sL[(i, up)] * sL[(j, vp)]
            V.append(arb(Dinv) * S * S)
        D8 = arb(0)
        for a in range(9):
            D8 = D8 + arb(comb(8, a)) * (V[a] * V[8 - a]).sqrt()
        return D8.upper()

    def rig_vnorms(self, pa, extra, theta, N, K=120):
        """[V_n] rigorous, V_n = ||d_theta^n Gtilde||^2 (positive -> cancellation-free)."""
        polys, bil = self._setup_rig(pa, extra, theta, N, K)
        return [(arb(factorial(n)) ** 2) * bil(polys[n], polys[n]).real for n in range(N + 1)]

    def rig_high_derivs(self, pa, extra, theta, orders, K=80):
        """{n: g^{(n)}(theta)} rigorous enclosures, n in orders."""
        N = max(orders)
        polys, bil = self._setup_rig(pa, extra, theta, N, K)
        out = {}
        for n in orders:
            s = arb(0)
            for a in range((n + 1) // 2):
                s = s + arb(2) * bil(polys[a], polys[n - a]).real
            if n % 2 == 0:
                s = s + bil(polys[n // 2], polys[n // 2]).real
            out[n] = s
        return out

    # ---- only the high derivatives g^{(n)} for n in `orders` (fast) ----
    def high_derivs(self, pa, extra, theta, orders, Kbase=40):
        """{n: g^{(n)}(theta)} for n in orders, using only the needed cross
        inner products (conjugate symmetry halves the work)."""
        N = max(orders)
        polys, bil = self._setup(pa, extra, theta, N, Kbase)
        out = {}
        for n in orders:
            s = arb(0)
            for a in range((n + 1) // 2):       # pairs (a, n-a) with a < n-a
                s = s + arb(2) * bil(polys[a], polys[n - a]).real
            if n % 2 == 0:                       # middle term (a = n/2)
                s = s + bil(polys[n // 2], polys[n // 2]).real
            out[n] = s
        return out

    # ---- theta-Taylor coefficients of g(theta) = ||Gtilde||^2 (validation) ----
    def g_jet(self, pa, extra, theta, N, Kbase=40):
        """[d_theta^n g / n!] for n=0..N, via cross inner products."""
        polys, bil = self._setup(pa, extra, theta, N, Kbase)
        out = []
        for n in range(N + 1):
            s = acb(0)
            for a in range(n + 1):
                s = s + bil(polys[a], polys[n - a])
            out.append(s.real)
        return out
