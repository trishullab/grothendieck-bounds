"""Scalar-Sobolev tail certificate (the cancellation-respecting tail).

For the odd correlation series H(t)=sum_{m odd} b_m t^m define the scalar Sobolev
norm of order s (D = t d/dt, the Euler operator, D t^m = m t^m):

    B_s^2 = sum_{m>=1, odd} m^{2s} |b_m|^2 = (1/2pi) int_0^{2pi} |D^s H(e^{i th})|^2 dth.

This sees the ALREADY-CANCELLED scalar coefficients, not the (huge) positive
Hermite mass.  Given any upper bound B_s on B_s, Cauchy-Schwarz yields the ell^1
tails (for an odd cutoff N):

    T_0(N) = sum_{m>N} |b_m|   <= B_s * ( sum_{m>N, odd} m^{-2s} )^{1/2},
    T_1(N) = sum_{m>N} m|b_m|  <= B_s * ( sum_{m>N, odd} m^{2-2s} )^{1/2}.

Everything is Arb; the odd power-sum tails are enclosed by a finite head plus a
rigorous integral remainder (upper bound).
"""
from __future__ import annotations

from flint import arb


def odd_power_sum_tail(N: int, p: int, cutoff: int = 2_000_000) -> arb:
    """Rigorous Arb upper bound on  sum_{m > N, m odd} m^{-p}   (p >= 2).

    Finite odd sum on (N, cutoff] plus a tail bound for m > cutoff:
    odd m have density 1/2, and x^{-p} is decreasing, so
        sum_{m>cutoff, odd} m^{-p} <= (1/2) int_{cutoff}^{inf} x^{-p} dx
                                    = cutoff^{1-p} / (2 (p-1)).
    """
    assert p >= 2
    start = N + 1 if (N + 1) % 2 == 1 else N + 2
    s = arb(0)
    for m in range(start, cutoff + 1, 2):
        s = s + arb(m) ** (-p)
    # remainder for m > cutoff (use cutoff as the lower limit -> conservative)
    rem = arb(cutoff) ** (1 - p) / (arb(2) * arb(p - 1))
    return s + arb(0, rem)  # widen upward by the (positive) remainder bound


def cs_tail_bounds(B_s: arb, N: int, s: int = 4):
    """Return (T0_upper, T1_upper): certified upper bounds on sum_{m>N}|b_m| and
    sum_{m>N} m|b_m|, given B_s >= sqrt(sum m^{2s} b_m^2).
    """
    f0 = odd_power_sum_tail(N, 2 * s).sqrt()        # (sum m^{-2s})^{1/2}
    f1 = odd_power_sum_tail(N, 2 * s - 2).sqrt()     # (sum m^{2-2s})^{1/2}
    return B_s * f0, B_s * f1


def b4_sq_head(b: dict, M: int) -> arb:
    """Exact (certified) head of B_4^2 = sum_{1<=m<=M, odd} m^8 b_m^2."""
    s = arb(0)
    for m in range(1, M + 1, 2):
        bm = b.get(m)
        if bm is None:
            continue
        s = s + (arb(m) ** 8) * (bm * bm)
    return s
