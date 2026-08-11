"""
Top-level certifier for the Rouche-style K_G bound.

Given certified Arb coefficients a_0, a_1, ..., a_N of the inverse series
H^{-1}(zeta) = sum_n a_n zeta^n, this module:

  1. Picks two test radii gamma_+ < gamma_- with gamma_+ > rho_*.
  2. Computes head_N(gamma) = sum_{n <= N} |a_n| gamma^n in Arb.
  3. Adds the Rouche-derived Cauchy tail from ``tail_bound.py``.
  4. Certifies:
        head_N(gamma_+) + tail(gamma_+) < 1     (so M(gamma_+) < 1)
        head_N(gamma_-) > 1                     (so M(gamma_-) > 1)
     The tail at gamma_- is not needed for the lower direction because
     the head already certifies > 1 and the tail is non-negative.
  5. By the intermediate value theorem applied to the continuous
     monotonic function M(gamma), there exists gamma in
     (gamma_+, gamma_-) with M(gamma) = 1, so

        K_G  <=  pi / (2 gamma)  <  pi / (2 gamma_+).

The output ``KGCertificate`` carries both endpoints so the caller can
report any K_G bound between ``pi/(2 gamma_-)`` (strictest) and
``pi/(2 gamma_+)`` (most-conservative certified). The natural one to
quote is ``pi/(2 gamma_+)``.

This module does *not* compute the a_n. The supporting Arb pipelines
that produce the b_n of H and invert to a_n live elsewhere (see
``docs/PIPELINE.md`` for pointers).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from flint import arb

from .arb_utils import (
    certified_gt,
    certified_lt,
    certified_positive,
    to_arb,
)
from .head_majorant import head_majorant_sum
from .tail_bound import TailBound, inverse_majorant_tail


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MajorantAtGamma:
    """Certified M(gamma) decomposition at a single radius."""
    gamma: arb
    N: int
    head: arb            # Arb enclosure of sum_{n <= N} |a_n| gamma^n
    tail: TailBound      # Cauchy upper bound on sum_{n > N} |a_n| gamma^n
    total_upper: arb     # head + tail upper bound


@dataclass(frozen=True)
class KGCertificate:
    """Output of the full pipeline."""
    rho_star: arb
    gamma_plus: arb
    gamma_minus: arb
    M_plus: MajorantAtGamma   # certifies M(gamma_+) < 1
    head_minus: arb           # certifies head_N(gamma_-) > 1 (hence M(gamma_-) > 1)
    KG_upper_bound: arb       # pi / (2 gamma_+); a valid upper bound on K_G
    improvement_over_krivine: arb  # pi/(2 rho_*) - KG_upper_bound (>= 0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def rho_star() -> arb:
    """Return rho_* = log(1 + sqrt(2)) as an Arb ball at current prec."""
    return (arb(1) + arb(2).sqrt()).log()


def kg_baseline() -> arb:
    """Return Krivine's baseline pi / (2 rho_*) as an Arb ball."""
    return arb.pi() / (arb(2) * rho_star())


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def certify_KG_bound(
    a_coeffs: Iterable[arb],
    gamma_plus,
    gamma_minus,
    sigma=None,
    M_Hinv=None,
    N_head=None,
) -> KGCertificate:
    """Certify K_G < pi / (2 gamma_+) via the inverse-majorant + tail bound.

    Args:
      a_coeffs: list of Arb-certified inverse-Taylor coefficients
        a_0, ..., a_N. (a_0 should be 0 for an odd H, and we expect
        only odd indices to carry mass.)
      gamma_plus: smaller test radius. Must be > rho_*. We certify
        that M(gamma_+) < 1.
      gamma_minus: larger test radius. Must be > gamma_+ and < sigma.
        We certify that M(gamma_-) > 1 (head alone suffices since tail
        is non-negative).
      sigma: Rouche inverse-disk radius; defaults to the paper's 0.975.
      M_Hinv: Arb upper bound on |H^{-1}| over the inverse disk;
        defaults to sinh(0.98).
      N_head: head-truncation degree. The certified head sums n <= N_head
        and the Cauchy tail (which is independent of the cached a_n) covers
        n > N_head. Defaults to the full coefficient length. Choosing a
        moderate N_head excludes high-order a_n whose certified *radii* have
        blown up (catastrophic cancellation in the reversion / quadrature at
        high index) without changing the certified *value*: their gamma^n
        weight is already negligible and the analytic tail bounds them
        rigorously. Must satisfy N_head <= len(a_coeffs) - 1.

    Returns:
      ``KGCertificate`` if every certification check succeeds.

    Raises:
      AssertionError with a diagnostic message if any check fails.
    """
    a_list = list(a_coeffs)
    N_full = len(a_list) - 1
    if N_head is None:
        N_head = N_full
    if not (0 <= N_head <= N_full):
        raise ValueError(f"N_head={N_head} out of range [0, {N_full}]")

    gp = to_arb(gamma_plus)
    gm = to_arb(gamma_minus)
    rs = rho_star()

    # --- Sanity ordering: rho_* < gamma_+ < gamma_-, and gamma_- < sigma ---
    assert certified_gt(gp, rs), (
        f"gamma_+ must be certified > rho_*; got gamma_+ = {gp}, rho_* = {rs}"
    )
    assert certified_gt(gm, gp), (
        f"gamma_- must be certified > gamma_+; got gamma_- = {gm}, gamma_+ = {gp}"
    )

    # --- M(gamma_+) < 1 ---
    head_plus = head_majorant_sum(a_list, gp, N_head)
    tail_plus = inverse_majorant_tail(N_head, gp, sigma=sigma, M_Hinv=M_Hinv)
    M_plus_total = head_plus + tail_plus.upper_bound
    assert certified_lt(M_plus_total, arb(1)), (
        f"FAIL: head({gp}) + tail({gp}) is not certified < 1.\n"
        f"  N_head = {N_head}\n"
        f"  head = {head_plus}\n"
        f"  tail upper = {tail_plus.upper_bound}\n"
        f"  total = {M_plus_total}"
    )

    # --- head(gamma_-) > 1 (so M(gamma_-) > 1) ---
    head_minus = head_majorant_sum(a_list, gm, N_head)
    assert certified_gt(head_minus, arb(1)), (
        f"FAIL: head({gm}) is not certified > 1.\n"
        f"  head = {head_minus}"
    )

    # --- K_G upper bound ---
    kg_upper = arb.pi() / (arb(2) * gp)
    improvement = kg_baseline() - kg_upper
    assert certified_positive(improvement), (
        f"FAIL: pi/(2 rho_*) - pi/(2 gamma_+) must be certified > 0; got "
        f"{improvement}"
    )

    return KGCertificate(
        rho_star=rs,
        gamma_plus=gp,
        gamma_minus=gm,
        M_plus=MajorantAtGamma(
            gamma=gp, N=N_head, head=head_plus, tail=tail_plus,
            total_upper=M_plus_total,
        ),
        head_minus=head_minus,
        KG_upper_bound=kg_upper,
        improvement_over_krivine=improvement,
    )


def format_certificate(cert: KGCertificate, digits: int = 18) -> str:
    """Human-readable summary of a KGCertificate."""
    lines = [
        "=== Rouche-style K_G certificate ===",
        f"  rho_*               = {cert.rho_star.str(digits)}",
        f"  gamma_+             = {cert.gamma_plus.str(digits)}",
        f"  gamma_-             = {cert.gamma_minus.str(digits)}",
        f"  N (head length)     = {cert.M_plus.N}",
        f"  head(gamma_+) ub    = {cert.M_plus.head.upper()}",
        f"  tail(gamma_+) ub    = {cert.M_plus.tail.upper_bound.upper()}",
        f"  M(gamma_+) ub       = {cert.M_plus.total_upper.upper()}",
        f"    certified < 1?      {certified_lt(cert.M_plus.total_upper, arb(1))}",
        f"  head(gamma_-) lb    = {cert.head_minus.lower()}",
        f"    certified > 1?      {certified_gt(cert.head_minus, arb(1))}",
        f"  K_G upper bound     = {cert.KG_upper_bound.str(digits)}",
        f"  pi/(2 rho_*)        = {kg_baseline().str(digits)}",
        f"  improvement         = {cert.improvement_over_krivine.str(digits)}",
    ]
    return "\n".join(lines)
