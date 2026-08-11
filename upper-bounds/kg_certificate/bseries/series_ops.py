"""
Power-series operations in Arb: linear combination and compositional inverse.

Everything goes through ``flint.arb_series`` so the certified interval
arithmetic carries through end-to-end. No float casts anywhere.
"""

from __future__ import annotations

from typing import Iterable, List

from flint import arb, arb_series, ctx as flint_ctx


def list_to_arb_series(coeffs: Iterable[arb], N: int) -> arb_series:
    """Pack a list of Arb coefficients into an ``arb_series`` of length ``N + 1``.

    Shorter input is right-padded with ``arb(0)``; longer input is
    truncated. ``flint_ctx.cap`` is left untouched -- the caller should
    set it if subsequent series operations depend on the truncation
    length.
    """
    lst = list(coeffs)
    if len(lst) < N + 1:
        lst = lst + [arb(0)] * (N + 1 - len(lst))
    else:
        lst = lst[: N + 1]
    # ``arb_series(lst)`` keeps only ``flint_ctx.cap`` coefficients (default 10),
    # silently truncating long inputs. Build it under cap = N + 1 so all N + 1
    # coefficients survive, then restore.
    old_cap = flint_ctx.cap
    flint_ctx.cap = N + 1
    try:
        s = arb_series(lst)
    finally:
        flint_ctx.cap = old_cap
    # ``arb_series`` trims trailing zero coefficients, so a shorter ``.coeffs()``
    # is fine -- but every *nonzero* input coefficient must survive. Catch a
    # silent cap-truncation (which would drop interior nonzero terms).
    last_nonzero = max((i for i, c in enumerate(lst) if c != arb(0)), default=-1)
    if len(list(s.coeffs())) <= last_nonzero:
        raise AssertionError(
            f"arb_series truncated {len(lst)} coeffs to {len(list(s.coeffs()))} "
            f"(last nonzero input at index {last_nonzero}); raise flint_ctx.cap"
        )
    return s


def coeffs_as_arb_list(series: arb_series, N: int) -> List[arb]:
    """Extract the first ``N + 1`` coefficients of an ``arb_series`` as a list.

    Pads with ``arb(0)`` if the underlying series is shorter.
    """
    lst = list(series.coeffs())
    if len(lst) < N + 1:
        lst = lst + [arb(0)] * (N + 1 - len(lst))
    return lst[: N + 1]


def linear_combination(
    weights: Iterable[arb],
    series_list: Iterable[arb_series],
    N: int,
) -> arb_series:
    """Compute ``sum_i weights[i] * series_list[i]`` truncated at degree ``N``.

    Each weight is multiplied into an ``arb_series`` via Arb arithmetic,
    so the result is an interval-certified series.
    """
    weights = list(weights)
    series_list = list(series_list)
    if len(weights) != len(series_list):
        raise ValueError(
            f"weights and series_list must match in length; "
            f"got {len(weights)} and {len(series_list)}"
        )
    if not series_list:
        return list_to_arb_series([], N)

    acc = [arb(0)] * (N + 1)
    for w, s in zip(weights, series_list):
        sc = coeffs_as_arb_list(s, N)
        for i, ci in enumerate(sc):
            acc[i] = acc[i] + w * ci
    # ``arb_series(acc)`` would keep only ``flint_ctx.cap`` (default 10) of the
    # N + 1 accumulated coefficients, silently collapsing the result to a
    # 10-term series. Build it under cap = N + 1 via the guarded packer.
    return list_to_arb_series(acc, N)


def revert_series(b: arb_series, N: int) -> arb_series:
    """Compositional inverse of ``B(z)`` truncated at degree ``N``.

    Requires ``B(0) = 0`` and ``B'(0)`` certified non-zero. Implemented
    via ``arb_series.reversion()``, which uses Lagrange inversion
    internally and preserves Arb interval certification end-to-end.
    """
    old_cap = flint_ctx.cap
    flint_ctx.cap = N + 1
    try:
        return b.reversion()
    finally:
        flint_ctx.cap = old_cap
