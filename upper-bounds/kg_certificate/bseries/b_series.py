"""
Forward b-series of an odd-partition pair (f, g), in Arb.

Given two polynomials ``P, Q : R -> R`` (passed as Arb / Acb callables)
defining the partition pair

    f(X, Y) = sgn(Y - P(X)),
    g(X, Y) = sgn(Y - Q(X)),

with ``X, Y ~ N(0, 1)``, this module computes the b-series

    b_n = sum_{i + j = n}  I_f[i, j] * I_g[i, j],

where ``I_f, I_g`` are the Hermite-coefficient matrices computed by
``compute_coefficient_matrix_certified``. The output is the codebase
b-series; the arcsine-units b-series of the correlation function is
``b_arcsin[n] = (pi/2) * b_codebase[n]``.

For the standard sign-flipped pair of the paper, ``Q = -P``, which
mirrors ``g(x, y) = f(-x, y)`` for odd ``P``.
"""

from __future__ import annotations

from typing import Callable

from flint import arb, acb, arb_series, ctx as flint_ctx

from .hermite import compute_coefficient_matrix_certified


def compute_b_series_codebase(
    P_arb: Callable[[arb], arb],
    Q_arb: Callable[[arb], arb],
    K_max: int,
    P_arb_acb: Callable[[acb], acb] | None = None,
    Q_arb_acb: Callable[[acb], acb] | None = None,
    n_gl: int = 32,
    n_panels: int = 20,
    L: int = 25,
    prec: int = 256,
    verbose: bool = False,
) -> list[arb]:
    """Certified codebase b-series ``[b_0, b_1, ..., b_{K_max}]``.

    The two partitions are
        f(X, Y) = sgn(Y - P_arb(X)),
        g(X, Y) = sgn(Y - Q_arb(X)).

    Convention: the polynomials are in the *probabilist orthonormal*
    Hermite basis, i.e. the variables are standard Gaussian. For the
    sign-flipped paper-pair pass ``Q_arb(x) = -P_arb(x)``.

    Returns the codebase b-series. Multiply by pi/2 elementwise to get
    the arcsine-units b-series used by the rest of the certification
    pipeline (``head_majorant_sum`` and ``certify_KG_bound``).
    """
    old_prec = flint_ctx.prec
    flint_ctx.prec = prec
    try:
        if verbose:
            print(f"  computing I_f matrix (K_max={K_max})")
        I_f = compute_coefficient_matrix_certified(
            P_arb, K_max,
            P_func_acb=P_arb_acb,
            n_gl=n_gl, n_panels=n_panels, L=L, prec=prec,
            verbose=verbose,
        )
        if verbose:
            print(f"  computing I_g matrix (K_max={K_max})")
        I_g = compute_coefficient_matrix_certified(
            Q_arb, K_max,
            P_func_acb=Q_arb_acb,
            n_gl=n_gl, n_panels=n_panels, L=L, prec=prec,
            verbose=verbose,
        )

        sz = K_max + 1
        b = [arb(0)] * (K_max + 1)
        for n in range(K_max + 1):
            s = arb(0)
            for i in range(n + 1):
                j = n - i
                if i < sz and j < sz:
                    s = s + I_f[i][j] * I_g[i][j]
            b[n] = s
    finally:
        flint_ctx.prec = old_prec
    return b


def compute_b_series_codebase_oddP_sym(
    P_arb: Callable[[arb], arb],
    K_max: int,
    P_arb_acb: Callable[[acb], acb] | None = None,
    n_gl: int = 32,
    n_panels: int = 20,
    L: int = 25,
    prec: int = 256,
    verbose: bool = False,
) -> list[arb]:
    """Certified codebase b-series when ``Q = -P`` and ``P`` is odd.

    Uses the parity identity ``I_g[i, j] = (-1)^i * I_f[i, j]``, so

        b_n = sum_{i + j = n}  (-1)^i * I_f[i, j]^2.

    This cuts runtime exactly in half versus ``compute_b_series_codebase``
    by skipping the I_g matrix.

    Derivation. With ``Q = -P`` and ``P`` odd, substituting ``X -> -X`` in
    ``I_g[i, j] = E[sgn(Y - Q(X)) h_i(X) h_j(Y)]`` and using
    ``h_i(-x) = (-1)^i h_i(x)`` (probabilist orthonormal Hermites) gives
    the stated identity.
    """
    old_prec = flint_ctx.prec
    flint_ctx.prec = prec
    try:
        if verbose:
            print(f"  computing I_f matrix (K_max={K_max})  [symmetric variant]")
        I_f = compute_coefficient_matrix_certified(
            P_arb, K_max,
            P_func_acb=P_arb_acb,
            n_gl=n_gl, n_panels=n_panels, L=L, prec=prec,
            verbose=verbose,
        )

        sz = K_max + 1
        b = [arb(0)] * (K_max + 1)
        for n in range(K_max + 1):
            s = arb(0)
            for i in range(n + 1):
                j = n - i
                if i < sz and j < sz:
                    term = I_f[i][j] * I_f[i][j]
                    if i & 1:
                        s = s - term
                    else:
                        s = s + term
            b[n] = s
    finally:
        flint_ctx.prec = old_prec
    return b


def b_codebase_to_b_arcsin(b_codebase: list[arb]) -> list[arb]:
    """Multiply each entry by pi/2 to convert codebase -> arcsine units."""
    pi_half = arb.pi() / arb(2)
    return [pi_half * bk for bk in b_codebase]


def b_arcsin_to_arb_series(b_arcsin: list[arb]) -> arb_series:
    """Wrap a list of arcsine-units b-coefficients as an ``arb_series``.

    The truncation length is ``len(b_arcsin)``.
    """
    return arb_series(list(b_arcsin))


def arcsin_b_series(K_max: int, prec: int = 256) -> arb_series:
    """Arcsine b-series ``[z^k] arcsin(z)`` up to degree ``K_max``.

    Closed-form via ``arb_series.asin``: this is the b-series of the
    hyperplane partition (whose H equals ``arcsin`` in arcsine units).
    """
    old_prec = flint_ctx.prec
    old_cap = flint_ctx.cap
    flint_ctx.prec = prec
    flint_ctx.cap = K_max + 1
    try:
        z = arb_series([arb(0), arb(1)])
        return z.asin()
    finally:
        flint_ctx.prec = old_prec
        flint_ctx.cap = old_cap
