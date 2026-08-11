"""Closed-form inner kernel D_{a,k}(c) (the (Z,R)-rotation reduction).

    D_{a,k}(c) = E_{Z,R}[ H_a(Z) H_k(R) sgn(Z + S R + c) ]
              = tau^a sig^k * sum_{p=max(0,a-k)}^{a} (-1)^{a-p} sqrt(C(a,p)C(k,q))
                              * sum_r L^r_{p,q} q_r(c*tau),     q = k-a+p,

with tau=1/sqrt(1+S^2)=cos(theta), sig=S/sqrt(1+S^2)=sin(theta).
Then  C_{a,b,k} = E_X[ H_b(X) D_{a,k}(eta H_3(X)) ].

Two evaluators: ``D_ak_arb`` (real c) and ``D_ak_acb`` (complex c, for use inside
acb.integral over the X-line). Both return rigorous enclosures.
"""
from __future__ import annotations

from functools import lru_cache

from flint import arb, acb

from .hermite import lin_terms, sqrt_binom, q_arb, q_acb


@lru_cache(maxsize=None)
def _plan(a: int, k: int):
    """Per-(a,k) plan: list of (sign, sqrt_binom_coeff, [(r, L^r_{p,q}), ...])."""
    terms = []
    for p in range(max(0, a - k), a + 1):
        q = k - a + p
        sb = sqrt_binom(a, p) * sqrt_binom(k, q)
        sign = -1 if ((a - p) & 1) else 1
        rterms = list(lin_terms(p, q))
        terms.append((sign, sb, rterms))
    return terms


def D_ak_arb(a: int, k: int, c: arb, tau: arb, sig: arb) -> arb:
    u = c * tau
    acc = arb(0)
    for sign, sb, rterms in _plan(a, k):
        inner = arb(0)
        for r, L in rterms:
            inner += L * q_arb(r, u)
        term = sb * inner
        acc = acc + term if sign > 0 else acc - term
    return (tau ** a) * (sig ** k) * acc


def D_ak_acb(a: int, k: int, c: acb, tau_c: acb, sig_c: acb) -> acb:
    u = c * tau_c
    acc = acb(0)
    for sign, sb, rterms in _plan(a, k):
        inner = acb(0)
        for r, L in rterms:
            inner += acb(L) * q_acb(r, u)
        term = acb(sb) * inner
        acc = acc + term if sign > 0 else acc - term
    return (tau_c ** a) * (sig_c ** k) * acc
