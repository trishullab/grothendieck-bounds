"""
Shared Arb ball-arithmetic utilities for the Rouche-style certified pipeline.

Strict policy: there are no ``float(...)`` casts anywhere in this package.
Every comparison is done with Arb's native rich comparison operators, which
return ``True`` only when the comparison is certified at full Arb precision.
A certified margin of, say, 10^{-30} is well below the precision of a Python
``float`` and must never be silently rounded to zero.
"""

from __future__ import annotations

from typing import List

from flint import arb, ctx as flint_ctx


def set_prec(prec: int) -> None:
    """Set the global Arb precision (in bits)."""
    flint_ctx.prec = prec


def to_arb(x) -> arb:
    """Coerce a Python number or string into an Arb ball without precision loss.

    For exact decimals (``str``), this is the safest path. For ``int``,
    Arb constructs an exact ball. ``float`` inputs are routed through
    ``str`` so the binary representation of the float does not silently
    widen the ball -- but ``float`` inputs are discouraged; pass strings.
    """
    if isinstance(x, arb):
        return x
    if isinstance(x, int):
        return arb(x)
    if isinstance(x, str):
        return arb(x)
    # Last resort: a float-like. Use str to avoid binary-float surprises.
    return arb(str(x))


def certified_lt(a: arb, b: arb) -> bool:
    """Certify the entire ball ``a`` lies strictly below the entire ball ``b``.

    True iff ``upper(a) < lower(b)``. Implemented as the Arb-level
    comparison ``b - a > arb(0)``: we compute the difference in Arb
    first so that cancellation does not throw away digits, and then use
    Arb's certified ``>`` against zero.
    """
    return (b - a) > arb(0)


def certified_gt(a: arb, b: arb) -> bool:
    """Certify ``a`` lies strictly above ``b`` (i.e. lower(a) > upper(b))."""
    return (a - b) > arb(0)


def certified_positive(a: arb) -> bool:
    """Certify ``a > 0`` strictly (i.e. lower(a) > 0)."""
    return a > arb(0)


def certified_nonnegative(a: arb) -> bool:
    """Certify ``a >= 0`` (i.e. the entire ball lies in [0, +inf))."""
    return a >= arb(0)


def arb_list_to_json(coeffs) -> list:
    """Serialize Arb balls exactly as ``(mant, rmant, exp)`` integer tuples.

    Uses ``arb.mid_rad_10exp`` so no precision is lost. On reload via
    ``arb_list_from_json`` the balls *contain* the originals (possibly slightly
    wider), so any certified inequality that holds for the reloaded balls also
    holds for the originals.
    """
    out = []
    for c in coeffs:
        mant, rmant, exp = c.mid_rad_10exp()
        out.append({"mant": str(mant), "rmant": str(rmant), "exp": int(exp)})
    return out


def arb_list_from_json(data) -> List[arb]:
    """Inverse of ``arb_list_to_json``: rebuild Arb balls from the tuples."""
    out: List[arb] = []
    for c in data:
        mant = arb(c["mant"])
        rmant = arb(c["rmant"])
        e = arb(10) ** int(c["exp"])
        out.append(arb(mant * e, rmant * e))
    return out
