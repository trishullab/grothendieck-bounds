"""Assemble the arcsine-normalized correlation coefficients b_m from C_{a,b,k}.

    b_m = (pi/2) sum_{a+b+3 b3+5 b5 = m} (-1)^{b+b3} C(k,b3) alpha^{2b3} beta^{2b5}
          C_{a,b,k}^2,   k = b3+b5.

Only odd m are nonzero. C_{a,b,k} depends only on (a,b,k), so it is computed once
per distinct triple and reused. A triple (a,b,k) contributes to some b_m with m<=M
iff a+b+3k <= M (its minimal weighted degree, at b5=0).
"""
from __future__ import annotations

from math import comb
from functools import lru_cache

from flint import arb

from .params import Params


def needed_triples(M: int):
    """All distinct (a,b,k) with a+b+3k <= M (those touching some b_m, m<=M)."""
    out = []
    k = 0
    while 3 * k <= M:
        rem = M - 3 * k
        for a in range(rem + 1):
            for b in range(rem - a + 1):
                out.append((a, b, k))
        k += 1
    return out


def enumerate_terms(m: int):
    """Yield (a,b,b3,b5,k) with a+b+3 b3+5 b5 = m, all >= 0."""
    b5 = 0
    while 5 * b5 <= m:
        b3 = 0
        while 5 * b5 + 3 * b3 <= m:
            rem = m - 5 * b5 - 3 * b3
            for a in range(rem + 1):
                b = rem - a
                yield a, b, b3, b5, b3 + b5
            b3 += 1
        b5 += 1


@lru_cache(maxsize=None)
def _alpha_pow(P_id: int, e: int, alpha_str: str) -> arb:  # pragma: no cover
    return arb(alpha_str) ** e


def assemble_b(C_cache: dict, M: int, P: Params) -> dict:
    """Return {m: b_m (arb)} for odd m in [1, M], from a cache {(a,b,k): C arb}."""
    half_pi = arb.pi() / arb(2)
    a2 = P.alpha * P.alpha
    b2 = P.beta * P.beta
    # powers of alpha^2, beta^2
    max_k = M // 3 + 1
    a2pow = [arb(1)] * (max_k + 1)
    b2pow = [arb(1)] * (max_k + 1)
    for i in range(1, max_k + 1):
        a2pow[i] = a2pow[i - 1] * a2
        b2pow[i] = b2pow[i - 1] * b2

    out = {}
    for m in range(1, M + 1, 2):
        s = arb(0)
        for a, b, b3, b5, k in enumerate_terms(m):
            C = C_cache[(a, b, k)]
            term = arb(comb(k, b3)) * a2pow[b3] * b2pow[b5] * (C * C)
            if (b + b3) & 1:
                s = s - term
            else:
                s = s + term
        out[m] = half_pi * s
    return out
