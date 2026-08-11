"""
Conditions 1 and 2 of Theorem 6.2: the Rouché inverse-disk certificate.

Theorem 6.2 reduces ``K_G <= pi/(2 gamma)`` to four certified inequalities.
Conditions 3 (inverse-majorant head) and 4 (Cauchy tail domination) are handled
by ``head_majorant.py`` + ``tail_bound.py`` + ``certificate.py``. This module
handles the other two, which together *establish* the Rouché inverse disk
``(R, M)`` -- i.e. they derive the constants ``sigma = R`` and
``M_Hinv = sinh(M)`` that the tail bound otherwise has to take on faith.

Setup. For a mixed profile ``H_lambda = sum_l lambda_l H_l`` (Theorem 6.1,
weights ``lambda_l >= 0`` summing to 1) put ``F(w) = H_lambda(sin w)`` and
``D(w) = F(w) - w = sum_{n>=1} d_n w^n``.

  * **Condition 1 (sine-coordinate analytic bound).** ``F`` is holomorphic on
    ``|w| < r0 = 1.1`` and ``|F(w) - w| <= B = 15.3`` there. This is
    *partition-independent*: it follows from the strip bound (Lemma 4.2, which
    uses only ``|f| = |g| = 1``) and Appendix A, and a convex combination of
    profiles inherits the same bound because the weights sum to 1. So this
    module does not recompute it; it records ``(r0, B)`` as the universal
    constants proved in the paper.

  * **Condition 2 (finite perturbation bound).** With ``0 < R < M < r0``,

        sum_{n <= N} |d_n| M^n  +  B (M/r0)^{N+1} / (1 - M/r0)  <  M - R.

    The left side is a finite head plus the condition-1 Cauchy tail of ``D``;
    this module computes both in Arb and certifies the strict inequality.

If condition 2 certifies, then ``sup_{|w|=M} |F(w) - w| < M - R``, so by
Rouché (Lemma 4.5) ``F^{-1}`` is holomorphic on ``R D`` with ``|F^{-1}| < M``,
hence ``H_lambda^{-1} = sin(F^{-1})`` satisfies ``|H_lambda^{-1}| < sinh(M)``
on ``|zeta| < R``. So this module *returns* the pair

    sigma  = R          (inverse-disk radius)
    M_Hinv = sinh(M)    (sup of |H^{-1}| there)

to feed ``inverse_majorant_tail`` -- replacing its hardcoded paper defaults
with values derived from the actual scheme.

Computing ``d_n`` without catastrophic cancellation. Composing ``arcsin(sin w)``
as a truncated series suffers catastrophic cancellation (it equals ``w``
exactly). We avoid it with the analytic identity

    D(w) = sum_l lambda_l (H_l(sin w) - w),

valid because ``sum_l lambda_l = 1``. The hyperplane atom has ``H = arcsin`` and
contributes ``arcsin(sin w) - w = 0`` identically, so it is dropped; each
remaining (smooth) atom profile is composed with ``sin`` directly. ``D`` is
therefore assembled from the *non-hyperplane* atom b-series only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from flint import arb, arb_series, ctx as flint_ctx

from .arb_utils import certified_lt, to_arb
from .bseries.series_ops import coeffs_as_arb_list
from .head_majorant import head_majorant_sum
from .tail_bound import TailBound, rouche_d_tail


# Universal constants proved partition-independently in the paper
# (Lemma 4.4 + Appendix A): F = H(sin .) is holomorphic on |w| < r0 = 1.1 and
# |F(w) - w| <= B = 15.3 there, for every odd partition pair (and hence every
# convex mixture of such pairs).
PAPER_R0 = "1.1"
PAPER_B = "15.3"


@dataclass(frozen=True)
class RoucheDiskCertificate:
    """Certified conditions 1 and 2 of Theorem 6.2, with the derived disk.

    ``sigma`` and ``M_Hinv`` are the inverse-disk constants that
    ``inverse_majorant_tail`` consumes for conditions 3 and 4.
    """
    N: int
    N_head: int          # head-truncation degree (head sums n <= N_head)
    r0: arb              # condition-1 holomorphy radius (1.1)
    B: arb               # condition-1 bound |F(w) - w| <= B  (15.3)
    M: arb               # Rouché evaluation radius
    R: arb               # Rouché inverse-disk radius
    d_coeffs: List[arb]  # d_0, ..., d_N of D(w) = F(w) - w
    d_head: arb          # sum_{n <= N} |d_n| M^n  (Arb enclosure)
    d_tail: TailBound    # B (M/r0)^{N+1} / (1 - M/r0)
    lhs_total: arb       # d_head + d_tail.upper_bound
    margin: arb          # M - R
    sigma: arb           # = R, the derived inverse-disk radius
    M_Hinv: arb          # = sinh(M), the derived sup of |H^{-1}| on sigma D


def perturbation_series(
    atom_b_arcsin_list: Sequence[Sequence[arb]],
    weights: Sequence[arb],
    N: int,
) -> List[arb]:
    """Coefficients ``d_0, ..., d_N`` of ``D(w) = H_lambda(sin w) - w``.

    Args:
      atom_b_arcsin_list: one arcsine-units b-series per *non-hyperplane* atom,
        i.e. ``H_l(t) = sum_n b[n] t^n``. (The hyperplane atom is omitted: its
        contribution ``arcsin(sin w) - w`` is identically zero.)
      weights: the matching mixture weights ``lambda_l`` of those atoms.
      N: truncation degree.

    Returns:
      ``[d_0, ..., d_N]`` as Arb balls, where
      ``D(w) = sum_l lambda_l (H_l(sin w) - w)``.

    Notes:
      Each ``H_l(sin w)`` is computed by native ``arb_series`` composition,
      which is numerically stable here because every ``H_l`` is smooth (no
      ``arcsin``). The ``- w`` is applied once to the weighted sum.
    """
    if len(atom_b_arcsin_list) != len(weights):
        raise ValueError(
            f"atom count {len(atom_b_arcsin_list)} != weight count {len(weights)}"
        )

    old_cap = flint_ctx.cap
    flint_ctx.cap = N + 1
    try:
        sin_series = arb_series([arb(0), arb(1)]).sin()
        acc = [arb(0)] * (N + 1)
        for b_arcsin, lam in zip(atom_b_arcsin_list, weights):
            H_l = arb_series(list(b_arcsin)[: N + 1])
            F_l = coeffs_as_arb_list(H_l(sin_series), N)  # H_l(sin w)
            for n in range(N + 1):
                acc[n] = acc[n] + lam * F_l[n]
        # subtract w (sum of weights is 1, so the linear term of -w applies once)
        wsum = arb(0)
        for lam in weights:
            wsum = wsum + lam
        acc[1] = acc[1] - wsum  # = acc[1] - 1 when weights (incl. hyperplane) sum to 1
    finally:
        flint_ctx.cap = old_cap
    return acc


def certify_rouche_disk(
    atom_b_arcsin_list: Sequence[Sequence[arb]],
    weights: Sequence[arb],
    N: int,
    M="0.98",
    R="0.975",
    r0=None,
    B=None,
    hyperplane_weight=None,
    N_head=None,
) -> RoucheDiskCertificate:
    """Certify conditions 1 and 2 of Theorem 6.2 and return the derived disk.

    Args:
      atom_b_arcsin_list: arcsine-units b-series of each *non-hyperplane* atom.
      weights: mixture weights of those atoms.
      N: truncation degree.
      M, R: Rouché radii with ``0 < R < M < r0``. Paper defaults 0.98, 0.975.
      r0, B: condition-1 universal constants; default to ``PAPER_R0 = 1.1`` and
        ``PAPER_B = 15.3`` (Lemma 4.4 + Appendix A).
      hyperplane_weight: if given, used only to assert that
        ``hyperplane_weight + sum(weights)`` is certified ``== 1`` (Theorem 6.1
        requires the weights to sum to 1, which is what makes the ``- w`` term
        and the convex-combination condition-1 bound valid). Pass ``None`` to
        skip the check.
      N_head: head-truncation degree for condition 2. The certified head sums
        ``|d_n| M^n`` for ``n <= N_head``; the condition-1 Cauchy tail
        ``B (M/r0)^(N_head+1)/(1-M/r0)`` (independent of the cached ``d_n``)
        rigorously covers ``n > N_head``. Defaults to ``N``. A moderate
        ``N_head`` excludes high-order ``d_n`` whose certified radii have blown
        up via catastrophic cancellation in the ``H(sin w)`` composition,
        without weakening the certified bound.

    Returns:
      ``RoucheDiskCertificate`` with ``sigma = R`` and ``M_Hinv = sinh(M)``.

    Raises:
      AssertionError if condition 2 is not certified, or if the weights are
      supplied and do not sum to 1.
    """
    M = to_arb(M)
    R = to_arb(R)
    r0 = to_arb(PAPER_R0 if r0 is None else r0)
    B = to_arb(PAPER_B if B is None else B)
    weights = [to_arb(w) for w in weights]

    assert certified_lt(R, M), f"need R < M; got R={R}, M={M}"
    assert certified_lt(M, r0), f"need M < r0; got M={M}, r0={r0}"

    if hyperplane_weight is not None:
        total = to_arb(hyperplane_weight)
        for w in weights:
            total = total + w
        # certified_lt both ways == certified equality of the two balls' spans
        assert certified_lt(abs(total - arb(1)), to_arb("1e-12")), (
            f"mixture weights must sum to 1; got sum = {total}"
        )

    if N_head is None:
        N_head = N
    if not (0 <= N_head <= N):
        raise ValueError(f"N_head={N_head} out of range [0, {N}]")

    d = perturbation_series(atom_b_arcsin_list, weights, N)

    d_head = head_majorant_sum(d, M, N_head)
    d_tail = rouche_d_tail(N_head, r=M, R_F=r0, M_FminusW=B)
    lhs_total = d_head + d_tail.upper_bound
    margin = M - R

    assert certified_lt(lhs_total, margin), (
        "FAIL: Theorem 6.2 condition 2 not certified.\n"
        f"  N_head                     = {N_head}\n"
        f"  sum_{{n<=N_head}}|d_n| M^n   = {d_head}\n"
        f"  B (M/r0)^(N_head+1)/(1-M/r0)= {d_tail.upper_bound}\n"
        f"  LHS total                  = {lhs_total}\n"
        f"  M - R                      = {margin}"
    )

    return RoucheDiskCertificate(
        N=N, N_head=N_head, r0=r0, B=B, M=M, R=R,
        d_coeffs=d,
        d_head=d_head, d_tail=d_tail, lhs_total=lhs_total, margin=margin,
        sigma=R, M_Hinv=M.sinh(),
    )


def format_rouche_disk(cert: RoucheDiskCertificate, digits: int = 18) -> str:
    """Human-readable summary of the conditions-1&2 certificate."""
    lines = [
        "=== Theorem 6.2 conditions 1 & 2 (Rouché inverse disk) ===",
        f"  r0 (holomorphy radius)   = {cert.r0.str(6)}   [universal, Lemma 4.4]",
        f"  B  (|F(w)-w| bound)      = {cert.B.str(6)}    [universal, App. A]",
        f"  M, R                     = {cert.M.str(6)}, {cert.R.str(6)}",
        f"  N_head (head truncation) = {cert.N_head}  (tail covers n > N_head)",
        f"  cond. 2 head  Σ|d_n|M^n  = {cert.d_head.upper().str(digits)}",
        f"  cond. 2 tail  (Cauchy)   = {cert.d_tail.upper_bound.upper().str(digits)}",
        f"  cond. 2 LHS total        = {cert.lhs_total.upper().str(digits)}",
        f"  M - R                    = {cert.margin.str(digits)}",
        f"    certified LHS < M-R?     {certified_lt(cert.lhs_total, cert.margin)}",
        f"  => derived sigma = R     = {cert.sigma.str(digits)}",
        f"  => derived M_Hinv=sinh(M) = {cert.M_Hinv.str(digits)}",
    ]
    return "\n".join(lines)
