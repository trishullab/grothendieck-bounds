"""
Head sum of the inverse-majorant:

    head_N(gamma) = sum_{n = 0..N} |a_n| gamma^n,

computed in Arb interval arithmetic from a list of Arb coefficients.

This module performs no series inversion of its own. It assumes the
caller supplies the Arb-certified a_n coefficients of H^{-1} -- e.g.
via Lagrange inversion in Arb, or via ``arb_series`` inverse-series.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

from flint import arb

from .arb_utils import to_arb


def head_majorant_sum(
    a_coeffs: Iterable[arb],
    gamma,
    N: Optional[int] = None,
) -> arb:
    """Certified Arb enclosure of sum_{n=0..N} |a_n| gamma^n.

    Args:
      a_coeffs: iterable of Arb balls, indexed n = 0, 1, 2, .... For an
        odd H the even-index entries should be zero; that is fine --
        |0| = 0 and they contribute nothing.
      gamma: target series radius (number, string, or arb).
      N: highest index to include. If ``None``, uses all available
        coefficients.

    Returns:
      Arb ball containing the exact head sum. The ``.upper()`` of the
      returned ball is a strict upper bound; the ``.lower()`` of the
      returned ball is a strict lower bound. Both are certified.

    Notes on certification:
      - We accumulate gamma^n incrementally to avoid recomputing the
        power, but each multiplication is still an interval product
        and so the accumulated radius can grow with N. For the paper's
        N = 220 at precision >= 256 bits the resulting bound is tight
        enough; bump precision via ``arb_utils.set_prec`` if needed.
      - For computing |a_n|: Arb's ``abs`` returns an interval enclosing
        |a_n|. If a_n's ball straddles zero, ``abs`` will return
        ``[0, max(|lo|, |hi|)]``; this overestimates |a_n| only on the
        wide side, which is exactly what we want for an upper bound.
        For the lower bound to be tight we need each a_n's Arb ball to
        be tighter than its true magnitude -- the caller's
        responsibility (use enough precision in the inversion).
    """
    a_list: List[arb] = list(a_coeffs)
    if N is None:
        N = len(a_list) - 1
    if N < 0:
        return arb(0)
    if N >= len(a_list):
        raise ValueError(
            f"N = {N} requested but only {len(a_list)} coefficients supplied"
        )

    gamma = to_arb(gamma)

    s = arb(0)
    gam_pow = arb(1)  # gamma^0
    for n in range(N + 1):
        if n > 0:
            gam_pow = gam_pow * gamma
        s = s + abs(a_list[n]) * gam_pow
    return s
