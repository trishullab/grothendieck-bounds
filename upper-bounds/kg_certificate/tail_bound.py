"""
Certified Cauchy-derived tail bounds for the inverse-majorant series.

Given an analytic function

    f(z) = sum_{n >= 0} c_n z^n,

holomorphic on the open disk |z| < R with |f(z)| <= M for |z| < R, the
Cauchy coefficient estimate gives

    |c_n| <= M / R^n             (for all n).

For 0 <= r < R the geometric tail

    sum_{n > N} |c_n| r^n  <=  M * sum_{n > N} (r/R)^n
                            =  M * (r/R)^(N+1) / (1 - r/R)

is exact (no asymptotic slack). We compute the RHS in Arb interval
arithmetic; the upper end of the returned ball is a strict, certified
upper bound on the tail.

Two specialisations are exposed:

  * ``inverse_majorant_tail`` -- for the a_n coefficients of H^{-1},
    with the paper's default constants (Lemma 3.3 of the paper:
    sigma = 0.975, M_Hinv = sinh(0.98)).

  * ``rouche_d_tail`` -- for the d_n coefficients of D(w) = F(w) - w
    used in the Rouche step, with the paper's default constants
    (Lemma 3.2 of the paper: R_F = 1.1, M_FminusW = 15.3).

Correctness checks (raised as ValueError, not silently absorbed):
  - The function requires the ratio r/R to be certified strictly < 1.
    If the input balls are wide enough that this cannot be certified,
    we raise -- it is never correct to report a "tail bound" of a
    divergent geometric series.
"""

from __future__ import annotations

from dataclasses import dataclass

from flint import arb

from .arb_utils import (
    certified_lt,
    certified_nonnegative,
    certified_positive,
    to_arb,
)


@dataclass(frozen=True)
class TailBound:
    """Output of a certified Cauchy-derived tail bound.

    ``upper_bound`` is an Arb ball; the *upper end* of the ball is the
    strict, certified bound. Print via ``t.upper_bound.str(N)`` for an
    N-digit string; do NOT cast to ``float`` -- certified margins can
    sit far below the precision of a Python float.
    """
    N: int          # head length (the head sums n = 0..N inclusive)
    r: arb          # series radius
    R: arb          # Cauchy disk radius (r < R required)
    M: arb          # sup |f| on |z| < R
    upper_bound: arb


# ---------------------------------------------------------------------------
# Core formula
# ---------------------------------------------------------------------------

def cauchy_geometric_tail(
    N: int,
    r,
    R,
    M,
) -> TailBound:
    """Certified upper bound on sum_{n > N} |c_n| r^n.

    Hypotheses (caller's responsibility):
      - f(z) = sum c_n z^n is holomorphic on |z| < R.
      - |f(z)| <= M for |z| < R.

    Then by Cauchy |c_n| R^n <= M, so the geometric tail is bounded by

        M * (r/R)^(N+1) / (1 - r/R).

    Args:
      N: head length; the tail covers n > N.
      r: series radius (number, string, or arb).
      R: Cauchy disk radius (number, string, or arb).
      M: sup |f| on |z| < R (number, string, or arb).

    Returns:
      ``TailBound`` whose ``upper_bound.upper()`` is a strict upper bound.

    Raises:
      ValueError if r/R cannot be certified strictly < 1 (geometric
        series does not converge in the certified sense).
      ValueError if M cannot be certified non-negative.
      ValueError if N is not a non-negative integer.
    """
    if not isinstance(N, int) or N < 0:
        raise ValueError(f"N must be a non-negative integer, got {N!r}")

    r = to_arb(r)
    R = to_arb(R)
    M = to_arb(M)

    # Cauchy gives |c_n| <= M / R^n only if M is a sup of a non-negative
    # quantity. Reject any M whose Arb ball can be negative -- a "tail
    # bound" of the wrong sign is meaningless. Use Arb-native certified
    # comparison; no float casts.
    if not certified_nonnegative(M):
        raise ValueError(
            f"M must be certified non-negative; got M = {M}. "
            f"Increase precision or check the upstream sup bound."
        )

    # The ratio r/R must be certified strictly < 1 for the geometric
    # series sum_{n} (r/R)^n to converge.
    ratio = r / R
    if not certified_lt(ratio, arb(1)):
        raise ValueError(
            f"r/R must be certified strictly less than 1; got r/R = {ratio}. "
            f"Increase precision, or check that r < R."
        )

    # Numerator: (r/R)^(N+1). For large N this is tiny, so precision
    # has to be sufficient. We just use Arb's native power.
    numerator = ratio ** (N + 1)

    # Denominator: 1 - r/R. Certified positive because ratio < 1.
    denom = arb(1) - ratio
    if not certified_positive(denom):
        raise ValueError(
            f"1 - r/R must be certified positive; got {denom}. "
            f"Increase precision."
        )

    # M * num / denom.
    ub = M * numerator / denom
    return TailBound(N=N, r=r, R=R, M=M, upper_bound=ub)


# ---------------------------------------------------------------------------
# Paper-default specialisations
# ---------------------------------------------------------------------------

# Defaults from the paper's Lemma 3.3 (inverse disk radius) and the
# elementary bound |H^{-1}(zeta)| = |sin(F^{-1}(zeta))| <= sinh(|F^{-1}(zeta)|)
# < sinh(0.98) on the inverse disk |zeta| < 0.975.
PAPER_SIGMA = "0.975"
PAPER_F_INV_BOUND = "0.98"  # |F^{-1}(zeta)| < 0.98 on |zeta| < 0.975

# Defaults from the paper's Lemma 3.2: F(w) = H(sin w) is holomorphic on
# |w| < 1.1 and |F(w) - w| < 15.3 there.
PAPER_R_F = "1.1"
PAPER_M_F_MINUS_W = "15.3"


def inverse_majorant_tail(
    N: int,
    gamma,
    sigma=None,
    M_Hinv=None,
) -> TailBound:
    """Tail of sum_{n > N} |a_n| gamma^n for the inverse series H^{-1}.

    H^{-1}(zeta) = sum_n a_n zeta^n is holomorphic on |zeta| < sigma
    with |H^{-1}(zeta)| <= M_Hinv there. (Both bounds come from the
    Rouche step; see the paper, Lemma 3.3.)

    Paper defaults (Theorem 2.1, h_3 partition):
        sigma  = 0.975
        M_Hinv = sinh(0.98)

    Args:
      N: head length.
      gamma: target series radius (the Krivine parameter).
      sigma: Rouche inverse-disk radius; defaults to ``PAPER_SIGMA``.
      M_Hinv: certified upper bound on |H^{-1}| over the inverse disk;
        defaults to ``arb('0.98').sinh()``.

    Returns:
      ``TailBound`` whose ``upper_bound.upper()`` is a strict bound on
      sum_{n > N} |a_n| gamma^n.
    """
    if sigma is None:
        sigma = to_arb(PAPER_SIGMA)
    if M_Hinv is None:
        # M_Hinv = sinh(0.98), computed in Arb so it is itself a
        # certified upper bound.
        M_Hinv = to_arb(PAPER_F_INV_BOUND).sinh()
    return cauchy_geometric_tail(N, gamma, sigma, M_Hinv)


def rouche_d_tail(
    N: int,
    r,
    R_F=None,
    M_FminusW=None,
) -> TailBound:
    """Tail of sum_{n > N} |d_n| r^n for the D-series D(w) = F(w) - w.

    F(w) = H(sin w) is holomorphic on |w| < R_F with |F(w) - w| <= M_FminusW.
    (See the paper, Lemma 3.2.)

    Paper defaults (universal, partition-independent):
        R_F       = 1.1
        M_FminusW = 15.3

    Note: this tail is only used in the Rouche step that produces
    ``sigma`` and ``M_Hinv`` for the inverse_majorant_tail. It is
    included here for completeness so that a fully end-to-end pipeline
    can plug it in without re-deriving the geometric-series formula.
    """
    if R_F is None:
        R_F = to_arb(PAPER_R_F)
    if M_FminusW is None:
        M_FminusW = to_arb(PAPER_M_F_MINUS_W)
    return cauchy_geometric_tail(N, r, R_F, M_FminusW)
