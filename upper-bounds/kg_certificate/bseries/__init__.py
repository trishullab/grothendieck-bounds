"""
``kg_certificate.bseries`` -- Arb-certified b-series machinery.

Public surface:

  * ``compute_b_series_codebase(P, Q, K_max, ...)`` -- forward b-series
    of the partition pair ``(sgn(Y - P(X)), sgn(Y - Q(X)))`` via
    composite Gauss-Legendre quadrature with rigorous tail + Cauchy
    error bounds.
  * ``arcsin_b_series(K_max)`` -- closed-form b-series of the
    hyperplane partition (its H is exactly ``arcsin``).
  * ``b_codebase_to_b_arcsin(b)`` -- multiply by pi/2 to switch to
    arcsine units (the convention used by the rest of the certifier).
  * ``linear_combination(weights, series_list, N)`` -- combine
    component b-series into a mixture b-series, in Arb.
  * ``revert_series(b, N)`` -- compositional inverse to obtain the
    a-series (i.e. H^{-1}) via ``arb_series.reversion()``.
"""

from .b_series import (
    arcsin_b_series,
    b_arcsin_to_arb_series,
    b_codebase_to_b_arcsin,
    compute_b_series_codebase,
    compute_b_series_codebase_oddP_sym,
)
from .gauss_legendre import (
    certified_scale_gl_to_interval,
    certify_gl_nodes_weights,
)
from .gaussian import (
    erf_normalized_arb,
    gaussian_one_minus_2cdf_arb,
    normal_cdf_arb,
    normal_pdf_arb,
)
from .hermite import (
    compute_coefficient_matrix_certified,
    compute_g_j_arb,
    compute_I_ij_certified,
    hermite_orthonormal_arb,
    hermite_probabilists_arb,
    tail_bound,
)
from .series_ops import (
    coeffs_as_arb_list,
    linear_combination,
    list_to_arb_series,
    revert_series,
)

__all__ = [
    "arcsin_b_series",
    "b_arcsin_to_arb_series",
    "b_codebase_to_b_arcsin",
    "certified_scale_gl_to_interval",
    "certify_gl_nodes_weights",
    "coeffs_as_arb_list",
    "compute_b_series_codebase",
    "compute_b_series_codebase_oddP_sym",
    "compute_coefficient_matrix_certified",
    "compute_g_j_arb",
    "compute_I_ij_certified",
    "erf_normalized_arb",
    "gaussian_one_minus_2cdf_arb",
    "hermite_orthonormal_arb",
    "hermite_probabilists_arb",
    "linear_combination",
    "list_to_arb_series",
    "normal_cdf_arb",
    "normal_pdf_arb",
    "revert_series",
    "tail_bound",
]
