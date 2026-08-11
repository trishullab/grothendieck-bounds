"""Exact-acb port of the combined-kernel Phi_3 machinery (user's polynomial form).

Phi_3(t;x,y) = sum_{p+a<=3} c_{p,a}(t) d_r^p d_x^a d_y^a K_r(u(x),u(y))|_{r=rho(t)},
with u(x)=alpha h(x), h=(x^3-3x)/sqrt6, and every derivative reduced to
    d_r^ell d_u^i d_v^j phi_r = P_{ell,i,j}(r,u,v,1-r^2) * phi_r.
All construction coefficients are EXACT acb (no floats in the trusted path); the
prefactor polynomials have integer coefficients.

Evaluate ``terms(x,y,t)`` at acb x,y,t (points OR intervals): returns, per (p,a),
the pair (c_{p,a}(t) * G_{p,a}, c_{p,a}(t) * dxdy G_{p,a}) as acb.
"""
from __future__ import annotations

from collections import defaultdict
from math import sqrt

from flint import arb, acb

from .params import make_params, ETA, S3, S5


# ---------------------------------------------------------------------------
# tiny polynomial helpers (coefficients are acb or int; exponents are tuples/ints)
# ---------------------------------------------------------------------------
def _padd(p, q):
    r = defaultdict(lambda: acb(0));
    for k, v in p.items(): r[k] = r[k] + v
    for k, v in q.items(): r[k] = r[k] + v
    return dict(r)

def _pmul(p, q):
    r = defaultdict(lambda: acb(0))
    for a, ca in p.items():
        for b, cb in q.items():
            r[a + b] = r[a + b] + ca * cb
    return dict(r)

def _pD(p):  # t d/dt on a t-poly {exp: coeff}
    return {e: acb(e) * c for e, c in p.items() if e != 0}

def _pderx(p):  # d/dx on an x-poly {deg: coeff}
    return {k - 1: acb(k) * v for k, v in p.items() if k > 0}

def _peval(p, z):  # evaluate {exp:coeff} at acb z
    s = acb(0)
    for e, c in p.items():
        s = s + c * (z ** e)
    return s


# ---------------------------------------------------------------------------
# prefactor polynomials  P_{ell,i,j}:  d_r^ell d_u^i d_v^j phi = P * phi.
# monomial key = (rp, up, vp, dp) for r^rp u^up v^vp (1-r^2)^dp ; integer coeffs.
# ---------------------------------------------------------------------------
_Au = {(0, 1, 0, -1): -1, (1, 0, 1, -1): 1}
_Av = {(0, 0, 1, -1): -1, (1, 1, 0, -1): 1}
_Ar = {(1, 0, 0, -1): 1, (0, 1, 1, -1): 1, (1, 2, 0, -2): -1, (2, 1, 1, -2): 2, (1, 0, 2, -2): -1}

def _radd(p, q):
    r = defaultdict(int); r.update(p)
    for k, v in q.items(): r[k] += v
    return {k: v for k, v in r.items() if v != 0}

def _rmul(p, q):
    r = defaultdict(int)
    for (a, b, c, d), co in p.items():
        for (e, f, g, h), co2 in q.items():
            r[(a + e, b + f, c + g, d + h)] += co * co2
    return {k: v for k, v in r.items() if v != 0}

def _rderiv(p, var):
    r = defaultdict(int)
    for (a, b, c, d), co in p.items():
        if var == "r":
            if a: r[(a - 1, b, c, d)] += co * a
            if d: r[(a + 1, b, c, d - 1)] += co * d * (-2)
        elif var == "u":
            if b: r[(a, b - 1, c, d)] += co * b
        elif var == "v":
            if c: r[(a, b, c - 1, d)] += co * c
    return {k: v for k, v in r.items() if v != 0}

def _rop(p, var):
    Amap = {"r": _Ar, "u": _Au, "v": _Av}[var]
    return _radd(_rderiv(p, var), _rmul(p, Amap))

def _make_prefactor(ell, i, j):
    p = {(0, 0, 0, 0): 1}
    for _ in range(ell): p = _rop(p, "r")
    for _ in range(i): p = _rop(p, "u")
    for _ in range(j): p = _rop(p, "v")
    return p


class Phi3:
    """Builds the exact polynomials once; evaluates G_{p,a} in acb."""

    def __init__(self, eta=ETA, s3=S3, s5=S5):
        P = make_params(eta, s3, s5)
        self.P = P
        self.alpha = P.alphaW            # alpha = eta/sqrt(V)
        self.sqrt6 = arb(6).sqrt()
        # rho(t) as t-poly with acb coeffs
        self.rho = {1: P.rho1, 3: P.rho3, 5: P.rho5}
        Drho = {e: acb(e) * c for e, c in self.rho.items()}
        lam = {1: acb(-1)}
        # c_{p,a}(t)
        cs = {(0, 0): {0: acb(1)}}
        for _ in range(3):
            new = {}
            for (p, a), poly in cs.items():
                q = _pD(poly)
                if q: new[(p, a)] = _padd(new.get((p, a), {}), q)
                new[(p + 1, a)] = _padd(new.get((p + 1, a), {}), _pmul(poly, Drho))
                new[(p, a + 1)] = _padd(new.get((p, a + 1), {}), _pmul(poly, lam))
            cs = new
        self.cs = {k: v for k, v in cs.items() if v}
        # Bell polynomials B_{a,i}(x): u'(x)=alpha*(3x^2-3)/sqrt6
        co = acb(self.alpha) * acb(3) / acb(self.sqrt6)
        up = {2: co, 0: -co}
        B = {(0, 0): {0: acb(1)}}
        for a in range(4):
            for i in range(a + 2):
                expr = _padd(_pderx(B.get((a, i), {})), _pmul(up, B.get((a, i - 1), {})))
                if expr: B[(a + 1, i)] = expr
        self.B = B
        self.pref = {(ell, i, j): _make_prefactor(ell, i, j)
                     for ell in range(3) for i in range(5) for j in range(5)}
        self._two_pi = acb(2) * acb.pi()
        self._ualpha = acb(self.alpha) / acb(self.sqrt6)   # u(x)=ualpha*(x^3-3x)

    def u_of(self, x):
        return self._ualpha * (x ** 3 - acb(3) * x)

    def _pref_eval(self, key, r, u, v):
        d = acb(1) - r * r
        s = acb(0)
        for (rp, up, vp, dp), c in self.pref[key].items():
            term = acb(c)
            if rp: term = term * (r ** rp)
            if up: term = term * (u ** up)
            if vp: term = term * (v ** vp)
            if dp: term = term * (d ** dp)
            s = s + term
        return s

    def _phi(self, r, u, v):
        d = acb(1) - r * r
        Q = u * u - acb(2) * r * u * v + v * v
        return (-(Q / (acb(2) * d))).exp() / (self._two_pi * d.sqrt())

    def _bell_eval(self, aa, i, x):
        poly = self.B.get((aa, i))
        if poly is None:
            return None
        return _peval(poly, x)

    def basis_term(self, p, a, r, x, y, u, v, extra):
        """G_{p,a} (extra=0) or dxdy G_{p,a} (extra=1) at acb (x,y), thresholds (u,v)."""
        aa = a + extra
        out = acb(0)
        phi = self._phi(r, u, v)
        if p >= 1:
            ell = p - 1
            for i in range(aa + 1):
                bx = self._bell_eval(aa, i, x)
                if bx is None: continue
                for j in range(aa + 1):
                    by = self._bell_eval(aa, j, y)
                    if by is None: continue
                    out = out + bx * by * self._pref_eval((ell, i, j), r, u, v)
            return self._two_pi * out * phi
        else:
            for i in range(1, aa + 1):
                bx = self._bell_eval(aa, i, x)
                if bx is None: continue
                for j in range(1, aa + 1):
                    by = self._bell_eval(aa, j, y)
                    if by is None: continue
                    out = out + bx * by * self._pref_eval((0, i - 1, j - 1), r, u, v)
            return self._two_pi * out * phi

    def rho_of(self, t):
        return _peval(self.rho, t)

    def c_of(self, pa, t):
        return _peval(self.cs[pa], t)

    def terms_at(self, x, y, t):
        """Return {(p,a): (c*G, c*dxyG)} at acb x,y,t (t on/near unit circle)."""
        r = self.rho_of(t)
        u = self.u_of(x); v = self.u_of(y)
        out = {}
        for pa in self.cs:
            c = self.c_of(pa, t)
            G = self.basis_term(pa[0], pa[1], r, x, y, u, v, 0)
            dG = self.basis_term(pa[0], pa[1], r, x, y, u, v, 1)
            out[pa] = (c * G, c * dG)
        return out

    def batch_G(self, x, y, r, u, v):
        """All 18 G_{p,a} (extra=0 and 1) at one node, sharing phi/Bell/prefactors.

        Returns {(p,a,extra): G}.  Much faster than calling basis_term 18x.
        """
        phi = self._phi(r, u, v)
        twopi_phi = self._two_pi * phi
        # Bell B_{aa,i}(x), B_{aa,j}(y) for aa=0..4
        BX = {}; BY = {}
        for aa in range(5):
            for i in range(aa + 2):
                bx = self._bell_eval(aa, i, x)
                if bx is not None: BX[(aa, i)] = bx
                by = self._bell_eval(aa, i, y)
                if by is not None: BY[(aa, i)] = by
        # prefactors P_{ell,i,j}(r,u,v) for ell=0..2, i,j=0..4
        Pv = {}
        for ell in range(3):
            for i in range(5):
                for j in range(5):
                    Pv[(ell, i, j)] = self._pref_eval((ell, i, j), r, u, v)
        out = {}
        for (p, a) in self.cs:
            for extra in (0, 1):
                aa = a + extra
                s = acb(0)
                if p >= 1:
                    ell = p - 1
                    for i in range(aa + 1):
                        bx = BX.get((aa, i))
                        if bx is None: continue
                        for j in range(aa + 1):
                            by = BY.get((aa, j))
                            if by is None: continue
                            s = s + bx * by * Pv[(ell, i, j)]
                else:
                    for i in range(1, aa + 1):
                        bx = BX.get((aa, i))
                        if bx is None: continue
                        for j in range(1, aa + 1):
                            by = BY.get((aa, j))
                            if by is None: continue
                            s = s + bx * by * Pv[(0, i - 1, j - 1)]
                out[(p, a, extra)] = twopi_phi * s
        return out
