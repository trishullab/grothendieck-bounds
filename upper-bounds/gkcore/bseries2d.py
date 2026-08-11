"""Certified b_m assembly from the 2D reduction.

    H(t) = (pi/2) sum_{a,b>=0} A_{a,b}^2 rho(t)^a (-t)^b,
    rho(t) = rho1 t + rho3 t^3 + rho5 t^5 = (t - s3^2 t^3 + s5^2 t^5)/V.

    b_m = (pi/2) sum_{a,b} (-1)^b A_{a,b}^2 [t^{m-b}] rho(t)^a.

A_{a,b} is nonzero only for a+b odd (parity of H_b(X) q_a(alphaW H_3(X)) under X->-X).
Everything is Arb; b_m is a rigorous enclosure given enclosures of A_{a,b}.
"""
from __future__ import annotations

from typing import Dict, List

from flint import arb

from .params import Params


def poly_mul(p: List[arb], q: List[arb], M: int) -> List[arb]:
    """Truncated polynomial product, degree <= M, in Arb."""
    out = [arb(0)] * (M + 1)
    for i, pi in enumerate(p):
        if i > M:
            break
        if pi.is_zero():
            continue
        for j, qj in enumerate(q):
            k = i + j
            if k > M:
                break
            out[k] = out[k] + pi * qj
    return out


def rho_poly(P: Params, M: int) -> List[arb]:
    r = [arb(0)] * (M + 1)
    r[1] = P.rho1
    if M >= 3:
        r[3] = P.rho3
    if M >= 5:
        r[5] = P.rho5
    return r


def rho_powers(P: Params, A_max: int, M: int) -> List[List[arb]]:
    """[rho^0, rho^1, ..., rho^{A_max}] as coeff lists truncated at degree M."""
    r = rho_poly(P, M)
    powers = [[arb(1)] + [arb(0)] * M]  # rho^0
    cur = powers[0]
    for _ in range(1, A_max + 1):
        cur = poly_mul(cur, r, M)
        powers.append(cur)
    return powers


def assemble_b_2d(A: Dict, A_max: int, B_max: int, M: int, P: Params) -> Dict[int, arb]:
    """Return {m: b_m (arb)} for m in [1, M] from A = {(a,b): arb enclosure}.

    Uses all (a,b) with a<=A_max, b<=B_max, a+b odd.
    """
    powers = rho_powers(P, A_max, M)
    coeff = [arb(0)] * (M + 1)
    for a in range(A_max + 1):
        rp = powers[a]
        for b in range(B_max + 1):
            if (a + b) % 2 == 0:
                continue
            Aab = A.get((a, b))
            if Aab is None:
                continue
            val = Aab * Aab
            sign_neg = (b & 1)
            # add (-1)^b * val * rp shifted by b  ->  coeff[b + j] += sign * val * rp[j]
            for j in range(0, M + 1 - b):
                term = val * rp[j]
                if sign_neg:
                    coeff[b + j] = coeff[b + j] - term
                else:
                    coeff[b + j] = coeff[b + j] + term
    half_pi = arb.pi() / arb(2)
    return {m: half_pi * coeff[m] for m in range(1, M + 1)}
