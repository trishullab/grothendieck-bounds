"""Certified A_{a,b} = E_{W,X}[ H_a(W) H_b(X) sgn(W + alphaW H_3(X)) ].

User's exact 2D reduction: combining the linear Gaussian part Z+s3 G3+s5 G5 into a
single Gaussian W (variance V=1+s3^2+s5^2) makes f a function of just two
independent Gaussians (W,X), and

    H(t) = (pi/2) sum_{a,b>=0} A_{a,b}^2 rho(t)^a (-t)^b,   rho(t)=(t-s3^2 t^3+s5^2 t^5)/V.

Integrating W first,  A_{a,b} = E_X[ H_b(X) q_a(alphaW H_3(X)) ]  (alphaW=eta/sqrt(V)),
a single 1D integral over X.  Certified with acb.integral on [-L,L] plus a Gaussian
Cauchy-Schwarz tail:  |q_a|<=1  =>  int_{|x|>L} |H_b q_a| phi <= tail_bound(L).

Independent checks live elsewhere: ``q_check_real`` validates the q_a closed form
against a direct real split-integral; the full 2D reduction is cross-checked vs the
paper's b_m table and vs the 4D C_{a,b,k} rotation code (gkcore.cabk).
"""
from __future__ import annotations

from flint import arb, acb, ctx as flint_ctx

from kg_certificate.bseries.hermite import (
    hermite_orthonormal_arb as H_arb,
    _hermite_orthonormal_acb as H_acb,
    normal_pdf_arb,
    _normal_pdf_acb as phi_acb,
    tail_bound,
)

from .params import Params
from .hermite import q_acb, q_arb


def _widen(real_part: arb, tail: arb) -> arb:
    return arb.union(real_part - tail, real_part + tail)


def A_ab(a: int, b: int, P: Params, L=16, prec: int = 256) -> arb:
    """Certified A_{a,b} via the 1D X-integral E_X[H_b(X) q_a(alphaW H_3(X))]."""
    old = flint_ctx.prec
    flint_ctx.prec = prec
    try:
        La = acb(arb(L))
        aw = P.alphaW_c

        def integrand(x, _):
            return H_acb(b, x) * q_acb(a, aw * H_acb(3, x)) * phi_acb(x)

        val = acb.integral(integrand, -La, La)
        return _widen(val.real, tail_bound(arb(L)))
    finally:
        flint_ctx.prec = old


def q_check_real(a: int, u: arb, L=18, prec: int = 256) -> arb:
    """Independent check of q_a(u) = E_W[H_a(W) sgn(W+u)] by a direct split-integral.

    sgn(w+u) flips at w=-u, so int H_a(w) sgn(w+u) phi(w) dw
        = int_{-u}^{inf} H_a phi - int_{-inf}^{-u} H_a phi   (truncate to [-L,L]).
    """
    old = flint_ctx.prec
    flint_ctx.prec = prec
    try:
        La = acb(arb(L))
        negc = acb(-u)

        def integ(w, _):
            return H_acb(a, w) * phi_acb(w)

        right = acb.integral(integ, negc, La).real
        left = acb.integral(integ, -La, negc).real
        return _widen(right - left, arb(2) * tail_bound(arb(L)))
    finally:
        flint_ctx.prec = old
