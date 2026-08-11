"""Orthonormal probabilist Hermite, q_k, and Hermite linearization in Arb/Acb.

Reuses the audited kg_certificate Hermite + q_k closed forms. Combinatorial
prefactors use exact Python ``int`` factorials/binomials (arbitrary precision),
with the single irrational ``sqrt`` taken in Arb so the result is a rigorous
enclosure.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from math import comb, factorial
from pathlib import Path

from flint import arb, acb

# audited core
_KG = Path(__file__).resolve().parents[1] / "vendor"
if str(_KG) not in sys.path:
    sys.path.insert(0, str(_KG))

from kg_certificate.bseries.hermite import (  # noqa: E402
    hermite_orthonormal_arb as H_arb,
    _hermite_orthonormal_acb as H_acb,
    compute_g_j_arb as _g_arb,
    _compute_g_j_acb as _g_acb,
)


# ---------------------------------------------------------------------------
# q_k(u) = E_R[ sgn(u+R) H_k(R) ].  Relation to code's g_k:  q_k(u) = g_k(-u).
# ---------------------------------------------------------------------------

def q_arb(k: int, u: arb) -> arb:
    """q_k(u) in Arb. q_0(u)=erf(u/sqrt2); q_k(u)=2 phi(u) H_{k-1}(-u)/sqrt k."""
    return _g_arb(-u, k)


def q_acb(k: int, u: acb) -> acb:
    """q_k(u) for complex u (entire); q_k(u) = g_k(-u)."""
    return _g_acb(-u, k)


# ---------------------------------------------------------------------------
# Orthonormal Hermite linearization:  H_p H_q = sum_r L^r_{p,q} H_r,
#   r in {|p-q|, |p-q|+2, ..., p+q},
#   L^r_{p,q} = C(p,s) C(q,s) s! * sqrt(r! / (p! q!)),   s = (p+q-r)/2.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _sqrt_fac(n: int) -> arb:
    return arb(factorial(n)).sqrt()


def lin_coeff(p: int, q: int, r: int) -> arb:
    """Orthonormal Hermite linearization coefficient L^r_{p,q} (Arb enclosure)."""
    s2 = p + q - r
    if s2 < 0 or s2 % 2 != 0:
        return arb(0)
    s = s2 // 2
    if s > p or s > q:
        return arb(0)
    int_coef = comb(p, s) * comb(q, s) * factorial(s)  # exact Python int
    return arb(int_coef) * _sqrt_fac(r) / (_sqrt_fac(p) * _sqrt_fac(q))


def lin_terms(p: int, q: int):
    """Yield (r, L^r_{p,q}) for the nonzero linearization terms."""
    for r in range(abs(p - q), p + q + 1, 2):
        yield r, lin_coeff(p, q, r)


@lru_cache(maxsize=None)
def sqrt_binom(n: int, k: int) -> arb:
    """sqrt(C(n,k)) as an Arb enclosure (exact integer under the root)."""
    return arb(comb(n, k)).sqrt()
