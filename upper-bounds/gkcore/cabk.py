"""Certified C_{a,b,k} = E_{Z,X}[ H_a(Z) H_b(X) q_k((Z+eta H_3(X))/S) ].

Primary path (``C_abk_rot``): the (Z,R)-rotation reduces the inner integral to the
closed form D_{a,k}, leaving a single 1D integral over X, done with Arb's rigorous
integrator on [-L,L] plus a Gaussian Cauchy-Schwarz tail for |x|>L.

Cross-check path (``C_abk_brute``): the honest 2D integral as a nested rigorous
integral over (X then Z), sharing nothing with the rotation code.

X-tail bound: |D_{a,k}(c)| <= 1 (it is E[H_a H_k sgn], |sgn|<=1, E|H_a|,E|H_k|<=1),
so  int_{|x|>L} |H_b(x) D_{a,k}| phi(x) dx <= sqrt(erfc(L/sqrt2)) = tail_bound(L),
independent of (a,b,k). Likewise for the inner Z-tail of the brute path.
"""
from __future__ import annotations

from flint import arb, acb, ctx as flint_ctx

from kg_certificate.bseries.hermite import (
    _hermite_orthonormal_acb as H_acb,
    _normal_pdf_acb as phi_acb,
    tail_bound,
)

from .params import Params
from .dak import D_ak_acb
from .hermite import q_acb


def _widen(real_part: arb, tail: arb) -> arb:
    """Return a ball containing [real_part - tail, real_part + tail]."""
    return arb.union(real_part - tail, real_part + tail)


def C_abk_rot(a: int, b: int, k: int, P: Params, L=14, prec: int = 256,
              rel_tol: int | None = None) -> arb:
    """Certified C_{a,b,k} via the rotation 1D integral over X."""
    old = flint_ctx.prec
    flint_ctx.prec = prec
    try:
        La = acb(arb(L))
        eta_c, tau_c, sig_c = P.eta_c, P.tau_c, P.sig_c

        def integrand(x, _):
            c = eta_c * H_acb(3, x)
            return H_acb(b, x) * D_ak_acb(a, k, c, tau_c, sig_c) * phi_acb(x)

        kw = {}
        if rel_tol is not None:
            kw["rel_tol"] = arb(2) ** (-rel_tol)
        val = acb.integral(integrand, -La, La, **kw)
        tail = tail_bound(arb(L))
        return _widen(val.real, tail)
    finally:
        flint_ctx.prec = old


def C_abk_brute(a: int, b: int, k: int, P: Params, L=14, prec: int = 256) -> arb:
    """Certified C_{a,b,k} via the honest nested 2D integral (independent check).

    Inner: g(x) = int_{-L}^{L} H_a(z) q_k((z+eta H_3(x))/S) phi(z) dz.
    Outer: int_{-L}^{L} H_b(x) g(x) phi(x) dx.
    Truncating both variables to [-L,L] discards a region whose integrand mass is
        <= int_{|z|>L}|H_a|phi * int|H_b|phi + int|H_a|phi * int_{|x|>L}|H_b|phi
        <= 2 tail_bound(L)
    (using int|H_n|phi <= sqrt(E[H_n^2]) = 1 and Cauchy-Schwarz). So widen by 2*tb.
    """
    old = flint_ctx.prec
    flint_ctx.prec = prec
    try:
        La = acb(arb(L))
        eta_c = P.eta_c
        S_c = acb(P.S)
        two_tb = arb(2) * tail_bound(arb(L))

        def outer(x, _):
            c = eta_c * H_acb(3, x)

            def inner(z, __):
                u = (z + c) / S_c
                return H_acb(a, z) * q_acb(k, u) * phi_acb(z)

            g = acb.integral(inner, -La, La)
            return H_acb(b, x) * g * phi_acb(x)

        val = acb.integral(outer, -La, La)
        return _widen(val.real, two_tb)
    finally:
        flint_ctx.prec = old
