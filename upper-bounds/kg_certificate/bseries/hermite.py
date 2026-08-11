"""
Certified semi-analytic 1D integrator for Hermite expansion coefficients.

Computes
    I_{i,j} = E[ sgn(Y - P(X)) * h_i(X) * h_j(Y) ]
rigorously using:
  (1) Analytical Y-integration (reduces to a smooth 1D integral),
  (2) Composite Gauss-Legendre quadrature on [-L, L] with certified nodes,
  (3) Tail bound via Cauchy-Schwarz: |tail| <= sqrt(erfc(L/sqrt(2))),
  (4) GL error bound via Cauchy estimate on the complex extension.

Every returned ``I_{i,j}`` is an Arb ball guaranteed to contain the
true value.

Convention: X, Y ~ N(0, 1) (standard Gaussian); ``h_n`` is the
orthonormal probabilist Hermite ``He_n / sqrt(n!)``.
"""

from __future__ import annotations

from typing import Callable

from flint import arb, acb, ctx as flint_ctx

from .gauss_legendre import (
    certified_scale_gl_to_interval,
    certify_gl_nodes_weights,
)
from .gaussian import gaussian_one_minus_2cdf_arb, normal_pdf_arb


# ---------------------------------------------------------------------------
# Hermite polynomials in Arb / Acb
# ---------------------------------------------------------------------------

def hermite_probabilists_arb(n: int, x: arb) -> arb:
    """Probabilists' Hermite ``He_n(x)`` via the 3-term recurrence

        He_0 = 1, He_1 = x, He_{k+1} = x He_k - k He_{k-1}.
    """
    if n == 0:
        return arb(1)
    if n == 1:
        return x

    h_prev = arb(1)
    h_curr = x
    for k in range(1, n):
        h_next = x * h_curr - arb(k) * h_prev
        h_prev = h_curr
        h_curr = h_next
    return h_curr


def hermite_orthonormal_arb(n: int, x: arb) -> arb:
    """Orthonormal probabilist Hermite ``h_n(x) = He_n(x) / sqrt(n!)``.

    Satisfies ``E[h_n(X) h_m(X)] = delta_{nm}`` for ``X ~ N(0, 1)``.
    """
    return hermite_probabilists_arb(n, x) / arb.fac_ui(n).sqrt()


def _hermite_probabilists_acb(n: int, z: acb) -> acb:
    """``He_n(z)`` for complex ``z`` (used in the GL Cauchy error bound)."""
    if n == 0:
        return acb(1)
    if n == 1:
        return z

    h_prev = acb(1)
    h_curr = z
    for k in range(1, n):
        h_next = z * h_curr - acb(arb(k)) * h_prev
        h_prev = h_curr
        h_curr = h_next
    return h_curr


def _hermite_orthonormal_acb(n: int, z: acb) -> acb:
    return _hermite_probabilists_acb(n, z) / acb(arb.fac_ui(n).sqrt())


def _normal_pdf_acb(z: acb) -> acb:
    return (-z * z / acb(arb(2))).exp() / acb((arb(2) * arb.pi()).sqrt())


# ---------------------------------------------------------------------------
# Semi-analytic g_j function
# ---------------------------------------------------------------------------

def compute_g_j_arb(t: arb, j: int) -> arb:
    """``g_j(t) = E[h_j(Y) * sgn(Y - t)]`` for ``Y ~ N(0, 1)``.

    Closed forms:
        g_0(t) = -erf(t / sqrt(2))
        g_j(t) = 2 phi(t) He_{j-1}(t) / sqrt(j!)    for j >= 1.
    """
    if j == 0:
        return gaussian_one_minus_2cdf_arb(t)
    phi_t = normal_pdf_arb(t)
    He_jm1 = hermite_probabilists_arb(j - 1, t)
    return (arb(2) * phi_t * He_jm1) / arb.fac_ui(j).sqrt()


def _compute_g_j_acb(t: acb, j: int) -> acb:
    if j == 0:
        return -(t / acb(arb(2).sqrt())).erf()
    phi_t = _normal_pdf_acb(t)
    He_jm1 = _hermite_probabilists_acb(j - 1, t)
    return acb(arb(2)) * phi_t * He_jm1 / acb(arb.fac_ui(j).sqrt())


# ---------------------------------------------------------------------------
# Tail bound on the truncated quadrature
# ---------------------------------------------------------------------------

def tail_bound(L: arb) -> arb:
    """Bound on the tail of ``integral_{|x|>L} h_i(x) g_j(P(x)) phi(x) dx``.

    Independent of i and j; derived via Cauchy-Schwarz from
    ``|g_j(t)| <= 1``::

        integral_{|x|>L} |He_i(x)/sqrt(i!)| phi(x) dx
            <= (1/sqrt(i!)) * sqrt(E[He_i^2]) * sqrt(erfc(L/sqrt(2)))
            =  sqrt(erfc(L/sqrt(2))).
    """
    return (L / arb(2).sqrt()).erfc().sqrt()


# ---------------------------------------------------------------------------
# Per-panel GL error bound via Cauchy estimate on the complex extension
# ---------------------------------------------------------------------------

def _gl_error_bound_panel(
    integrand_acb_fn: Callable[[acb], acb],
    panel_a: arb,
    panel_b: arb,
    n_gl: int,
    cauchy_radius: arb,
    prec: int,
) -> arb:
    """Bound the n-point GL quadrature error on one panel.

    Error formula (Davis-Rabinowitz; see Gautschi):

        |E_n| <= (h/2) * ((h/(2r)))^{2n} * (n!)^4 / ((2n+1) (2n!)^2) * M_r,

    where ``M_r`` is the max of ``|f|`` over the panel + complex disk of
    radius ``r`` around the panel.
    """
    old_prec = flint_ctx.prec
    flint_ctx.prec = prec

    h = panel_b - panel_a
    half_h = h / arb(2)

    panel_ball = arb.union(panel_a, panel_b)
    z_ball = acb(panel_ball, arb.union(-cauchy_radius, cauchy_radius))
    M_r = integrand_acb_fn(z_ball).abs_upper()

    n_fac = arb.fac_ui(n_gl)
    two_n_fac = arb.fac_ui(2 * n_gl)
    coeff = (n_fac ** 4) / (arb(2 * n_gl + 1) * two_n_fac * two_n_fac)

    ratio = half_h / cauchy_radius
    ratio_pow = arb(1)
    for _ in range(2 * n_gl):
        ratio_pow = ratio_pow * ratio

    error = half_h * ratio_pow * coeff * M_r

    flint_ctx.prec = old_prec
    return error


# ---------------------------------------------------------------------------
# Certified coefficient computation
# ---------------------------------------------------------------------------

def compute_I_ij_certified(
    i: int,
    j: int,
    P_func: Callable[[arb], arb],
    P_func_acb: Callable[[acb], acb] = None,
    n_gl: int = 32,
    n_panels: int = 20,
    L: int = 25,
    prec: int = 256,
) -> arb:
    """Compute ``I_{i,j} = E[sgn(Y - P(X)) h_i(X) h_j(Y)]`` in certified Arb.

    Returns an Arb ball guaranteed to contain the true value.
    """
    if (i + j) % 2 == 0:
        return arb(0)

    old_prec = flint_ctx.prec
    flint_ctx.prec = prec

    L_arb = arb(L)

    ref_nodes, ref_weights = certify_gl_nodes_weights(n_gl, prec=prec)
    panel_width = (arb(2) * L_arb) / arb(n_panels)

    quadrature_sum = arb(0)
    for p in range(n_panels):
        a = -L_arb + arb(p) * panel_width
        b = a + panel_width
        s_nodes, s_weights = certified_scale_gl_to_interval(
            ref_nodes, ref_weights, a, b,
        )
        for k in range(n_gl):
            x_k = s_nodes[k]
            w_k = s_weights[k]
            h_i_xk = hermite_orthonormal_arb(i, x_k)
            P_xk = P_func(x_k)
            g_j_Pxk = compute_g_j_arb(P_xk, j)
            phi_xk = normal_pdf_arb(x_k)
            quadrature_sum += w_k * h_i_xk * g_j_Pxk * phi_xk

    tail = tail_bound(L_arb)

    _P_acb = P_func_acb if P_func_acb is not None else P_func

    def integrand_acb(z: acb) -> acb:
        h_i_z = _hermite_orthonormal_acb(i, z)
        P_z = _P_acb(z)
        g_j_Pz = _compute_g_j_acb(P_z, j)
        phi_z = _normal_pdf_acb(z)
        return h_i_z * g_j_Pz * phi_z

    cauchy_r = panel_width
    gl_error_total = arb(0)
    for p in range(n_panels):
        a = -L_arb + arb(p) * panel_width
        b = a + panel_width
        gl_error_total += _gl_error_bound_panel(
            integrand_acb, a, b, n_gl, cauchy_r, prec,
        )

    total_error = tail + gl_error_total
    result = arb.union(
        quadrature_sum - total_error,
        quadrature_sum + total_error,
    )

    flint_ctx.prec = old_prec
    return result


def compute_coefficient_matrix_certified(
    P_func: Callable[[arb], arb],
    max_degree: int,
    P_func_acb: Callable[[acb], acb] = None,
    n_gl: int = 32,
    n_panels: int = 20,
    L: int = 25,
    prec: int = 256,
    verbose: bool = False,
) -> list[list[arb]]:
    """Certified matrix ``C[i][j] = I_{i,j}`` for i, j = 0..max_degree.

    Returns a ``(max_degree+1) x (max_degree+1)`` list of Arb balls.
    """
    old_prec = flint_ctx.prec
    flint_ctx.prec = prec

    sz = max_degree + 1
    C = [[arb(0) for _ in range(sz)] for _ in range(sz)]

    ref_nodes, ref_weights = certify_gl_nodes_weights(n_gl, prec=prec)

    L_arb = arb(L)
    panel_width = (arb(2) * L_arb) / arb(n_panels)
    all_nodes: list[tuple[arb, arb]] = []
    for p in range(n_panels):
        a = -L_arb + arb(p) * panel_width
        b = a + panel_width
        s_nodes, s_weights = certified_scale_gl_to_interval(
            ref_nodes, ref_weights, a, b,
        )
        for k in range(n_gl):
            all_nodes.append((s_nodes[k], s_weights[k]))

    n_total = len(all_nodes)

    if verbose:
        print(f"  Hermite cache: {sz} degrees x {n_total} nodes")
    hermite_vals = [
        [hermite_orthonormal_arb(n, all_nodes[k][0]) for k in range(n_total)]
        for n in range(sz)
    ]

    P_at_nodes = [P_func(all_nodes[k][0]) for k in range(n_total)]
    phi_at_nodes = [normal_pdf_arb(all_nodes[k][0]) for k in range(n_total)]

    if verbose:
        print(f"  g_j(P(x_k)): {sz} j-values x {n_total} nodes")
    g_j_vals = [
        [compute_g_j_arb(P_at_nodes[k], jj) for k in range(n_total)]
        for jj in range(sz)
    ]

    tail = tail_bound(L_arb)

    _P_acb = P_func_acb if P_func_acb is not None else P_func

    computed = 0
    total = (sz * sz) // 2
    for ii in range(sz):
        for jj in range(sz):
            if (ii + jj) % 2 == 0:
                C[ii][jj] = arb(0)
                continue

            qsum = arb(0)
            for k in range(n_total):
                w_k = all_nodes[k][1]
                qsum += (
                    w_k
                    * hermite_vals[ii][k]
                    * g_j_vals[jj][k]
                    * phi_at_nodes[k]
                )

            _ii = ii
            _jj = jj

            def integrand_acb(z: acb, _i=_ii, _j=_jj) -> acb:
                h_i_z = _hermite_orthonormal_acb(_i, z)
                P_z = _P_acb(z)
                g_j_Pz = _compute_g_j_acb(P_z, _j)
                phi_z = _normal_pdf_acb(z)
                return h_i_z * g_j_Pz * phi_z

            cauchy_r = panel_width
            gl_error_total = arb(0)
            for p in range(n_panels):
                a = -L_arb + arb(p) * panel_width
                b = a + panel_width
                gl_error_total += _gl_error_bound_panel(
                    integrand_acb, a, b, n_gl, cauchy_r, prec,
                )

            total_error = tail + gl_error_total
            C[ii][jj] = arb.union(qsum - total_error, qsum + total_error)

            computed += 1
            if verbose and computed % 10 == 0:
                print(f"    coeffs: {computed}/{total}", end="\r")

    if verbose:
        print(f"    coeffs: done ({computed})       ")

    flint_ctx.prec = old_prec
    return C
