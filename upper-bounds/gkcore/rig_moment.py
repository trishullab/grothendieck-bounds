"""Rigorous (acb.integral-certified) N(theta) -- removes the trusted 144-node GL.

Key reduction (other-assistant's normal form): h=(x^3-3x)/sqrt6, so x^3 = sqrt6 h + 3x,
and every polynomial in x collapses to   P(x) = sum_{eps=0,1,2} sum_s c_{eps,s} x^eps h^s.
Hence every 1D moment is a combination of the BASE moments
    I_{eps,q}(A) = E[ X^eps h(X)^q e^{-A alpha^2 h(X)^2} ]   (eps in {0,1,2}),
each a 1D integral of a real-analytic super-Gaussian integrand -> rigorous via acb.integral
(adaptive real subdivision; the off-axis blow-up is far-field and never reached).
I_{eps,q}=0 unless eps+q even (parity).  Only ~100 base moments per theta, SHARED by all terms.

Assembly mirrors point_N (k-series + Chernoff), but:
  M(a,b,k) = sum_{eps,s} R^{ab}_{eps,s} I_{eps,s+k}(A),   R^{ab} = normal form of X_a X_b,
  Chernoff tail uses Cauchy-Schwarz  Labs(xa,xb,0) <= sqrt(J_xa J_xb),
    J_a(lam) = E[X_a^2 e^{-lam alpha^2 h^2}] = sum R^{aa}_{eps,s} I_{eps,s}(lam)  (rigorous).
"""
from __future__ import annotations
from functools import lru_cache
from collections import defaultdict
from flint import arb, acb


# --- exact normal form: x^n = sum_{eps,s} (a + b sqrt6) x^eps h^s,  coeffs (a,b) integer ---
@lru_cache(maxsize=None)
def _reduce_xpow(n):
    """x^n in basis {x^eps h^s}; returns {(eps,s): (a,b)} meaning coeff a + b*sqrt6."""
    if n == 0: return {(0, 0): (1, 0)}
    if n == 1: return {(1, 0): (1, 0)}
    if n == 2: return {(2, 0): (1, 0)}
    # x^n = sqrt6 * h * x^{n-3} + 3 x^{n-2}
    out = defaultdict(lambda: (0, 0))
    for (eps, s), (a, b) in _reduce_xpow(n - 3).items():       # h-shift then * sqrt6
        # (a + b sqrt6) * sqrt6 = 6b + a sqrt6  -> (6b, a), at (eps, s+1)
        ca, cb = out[(eps, s + 1)]
        out[(eps, s + 1)] = (ca + 6 * b, cb + a)
    for (eps, s), (a, b) in _reduce_xpow(n - 2).items():       # + 3 x^{n-2}
        ca, cb = out[(eps, s)]
        out[(eps, s)] = (ca + 3 * a, cb + 3 * b)
    return dict(out)


def normal_form(poly):
    """poly {deg: acb coeff} -> {(eps,s): acb coeff}, using x^n = sum (a+b sqrt6) x^eps h^s."""
    s6 = arb(6).sqrt()
    out = defaultdict(lambda: acb(0))
    for deg, c in poly.items():
        c = acb(c)
        for (eps, s), (a, b) in _reduce_xpow(deg).items():
            out[(eps, s)] = out[(eps, s)] + c * (acb(a) + acb(b) * s6)
    return {k: v for k, v in out.items() if not (v.real.is_zero() and v.imag.is_zero())}


def _polymul(p, q):
    r = defaultdict(lambda: acb(0))
    for a, ca in p.items():
        for b, cb in q.items():
            r[a + b] = r[a + b] + ca * cb
    return dict(r)


class RigMoments:
    """Rigorous moment + N engine sharing a B3Moment's phi3/params."""

    def __init__(self, B3, L="10", prec=200):
        self.M = B3
        self.F = B3.F
        self.alpha = B3.alpha
        self.a2 = B3.a2
        self.L = arb(L)
        self.prec = prec
        self.sqrt6 = arb(6).sqrt()
        self._isp = arb(1) / (arb(2) * arb.pi()).sqrt()
        self._nf_cache = {}   # (i,j,aa) -> normal form of B_i B_j  {(eps,s): acb}
        self._term_cache = {}

    # normal form of B_{aa,i}(x) B_{aa,j}(x)
    def _bb_nf(self, aa, i, j):
        key = (aa, i, j)
        hit = self._nf_cache.get(key)
        if hit is not None: return hit
        Bi = self.F.B.get((aa, i)); Bj = self.F.B.get((aa, j))
        nf = normal_form(_polymul(Bi, Bj))
        self._nf_cache[key] = nf
        return nf

    # base moments I_{eps,q}(Apar) for q=0..Q  (Apar an arb), via acb.integral + tail
    def base_moments(self, Apar, Q):
        a2 = self.a2; s6 = self.sqrt6; isp = self._isp; L = self.L
        Aa = Apar * a2
        prec = self.prec
        out = {}
        # tail factor at x=L:  f(L) = L^eps |h(L)|^q exp(-Aa h(L)^2 - L^2/2) isp ; tail <= 2 f(L)/L
        hL = (L**3 - arb(3) * L) / s6
        hL2 = hL * hL
        base_tailexp = (-(Aa * hL2) - L * L / arb(2)).exp() * isp
        for eps in (0, 1, 2):
            for q in range(Q + 1):
                if (eps + q) & 1:
                    out[(eps, q)] = arb(0); continue
                def f(x, _e, eps=eps, q=q, Aa=Aa, s6=s6, isp=isp):
                    h = (x**3 - acb(3) * x) / acb(s6)
                    val = (-(acb(Aa)) * h * h - x * x / acb(2)).exp() * acb(isp)
                    if q: val = val * h**q
                    if eps: val = val * x**eps
                    return val
                I = acb.integral(f, acb(-L), acb(L)).real
                tail = (L**eps * abs(hL)**q * base_tailexp * arb(2) / L).upper()
                out[(eps, q)] = I + arb(0, tail)
        return out

    # M(a,b,k) for a=(i,up), b=(j,vp):  sum_{eps,s} R I_{eps, s+up+vp+k}
    def _Rab(self, aa, a, b):
        (i, up), (j, vp) = a, b
        nf = self._bb_nf(aa, i, j)
        sh = up + vp
        ap = self.alpha ** sh
        return [(eps, s + sh, c * ap) for (eps, s), c in nf.items()]

    # per-term R-tables (X_a X_b normal form) and max h-shift; cached
    def term_R(self, pa, extra):
        key = (pa, extra)
        hit = self._term_cache.get(key)
        if hit is not None: return hit
        aa, struct, xmodes = self.M.term_modes(pa, extra)
        Rab = {}; maxsh = 0
        for a in xmodes:
            for b in xmodes:
                R = self._Rab(aa, a, b); Rab[(a, b)] = R
                for (_e, s, _c) in R: maxsh = max(maxsh, s)
        self._term_cache[key] = (aa, struct, xmodes, Rab, maxsh)
        return self._term_cache[key]

    def global_maxsh(self, terms):
        return max(self.term_R(pa, ex)[4] for (pa, ex) in terms)

    # per-theta context with SHARED base moments (computed once, used by all terms)
    def theta_ctx(self, theta, K, gmaxsh):
        F = self.F
        th = arb(theta) if not isinstance(theta, arb) else theta
        tc = acb(th.cos(), th.sin())
        r = F.rho_of(tc); d = acb(1) - r * r
        A = (acb(1) / d).real; B = (r / d).real
        absd = (d * d.conjugate()).real.sqrt(); invd = arb(1) / absd
        beta = arb(abs(B).upper())
        q = (arb(1) + A.lower() / beta) / arb(2) if beta > arb(0) else arb(2)
        lam = arb(A.lower()) - q * beta
        I_A = self.base_moments(A, gmaxsh + K)
        I_lam = self.base_moments(lam, gmaxsh)
        return dict(r=r, d=d, A=A, B=B, invd=invd, q=q, lam=lam, I_A=I_A, I_lam=I_lam, K=K)

    # assemble rigorous N for one term using a shared theta context
    def assemble_N(self, ctx, pa, extra):
        a2 = self.a2
        aa, struct, xmodes, Rab, maxsh = self.term_R(pa, extra)
        I_A = ctx['I_A']; I_lam = ctx['I_lam']; K = ctx['K']; B = ctx['B']
        def Mabk(a, b, k):
            s = acb(0)
            for (eps, sh, c) in Rab[(a, b)]:
                s = s + c * acb(I_A[(eps, sh + k)])
            return s
        Jlam = {}
        for a in xmodes:
            s = arb(0)
            for (eps, sh, c) in Rab[(a, a)]:
                s = s + arb(c.real) * I_lam[(eps, sh)]
            Jlam[a] = arb(s.upper()) if s.upper() > 0 else arb(0)
        qinvK = ctx['q'] ** (-(K + 1))
        twoBa2 = acb(2) * acb(B) * acb(a2)
        fact = [arb(1)]
        for k in range(1, K + 1): fact.append(fact[-1] * arb(k))
        tbpow = [acb(1)]
        for k in range(1, K + 1): tbpow.append(tbpow[-1] * twoBa2)
        cm = self.M.cmap_at(struct, ctx['r'], ctx['d'])
        items = list(cm.items())
        N = acb(0); Ttot = arb(0)
        for (xm, ym), c1 in items:
            for (xm2, ym2), c2 in items:
                cc = c1 * c2.conjugate()
                sk = acb(0)
                for k in range(K + 1):
                    sk = sk + (tbpow[k] / acb(fact[k])) * Mabk(xm, xm2, k) * Mabk(ym, ym2, k)
                N = N + cc * sk
                tail = qinvK * (Jlam[xm] * Jlam[xm2]).sqrt() * (Jlam[ym] * Jlam[ym2]).sqrt()
                Ttot = Ttot + (arb(cc.abs_upper()) * tail).upper()
        return (N.real + arb(0, Ttot)) * ctx['invd']

    def rig_point_N(self, pa, extra, theta, K=80):
        maxsh = self.term_R(pa, extra)[4]
        ctx = self.theta_ctx(theta, K, maxsh)
        return self.assemble_N(ctx, pa, extra)
