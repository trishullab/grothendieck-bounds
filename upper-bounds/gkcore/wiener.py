"""Wiener-algebra contraction certificates (paper Thm 6.2 simple; Thm 6.5 a-posteriori).

All inputs are Arb balls; all comparisons are certified.  The trusted facts consumed
are:
  - b1   : a certified LOWER bound on b_1 = [t^1] H(t)   (use b1.lower()-side).
  - eta0 : a certified UPPER bound on sum_{m>=3} |b_m|.
  - eta1 : a certified UPPER bound on sum_{m>=3} m |b_m|.
Given gamma>0 with gamma+eta0 < b1 and eta1 < b1, Thm 6.2 yields
    sum_{n>=1} |A_n| gamma^n < 1   =>   K_G <= pi/(2 gamma).
"""
from __future__ import annotations

from dataclasses import dataclass

from flint import arb

from kg_certificate.arb_utils import certified_lt, certified_gt, to_arb


def rho_star() -> arb:
    """rho_* = log(1+sqrt2) = arsinh(1)."""
    return (arb(1) + arb(2).sqrt()).log()


def kg_krivine() -> arb:
    return arb.pi() / (arb(2) * rho_star())


@dataclass(frozen=True)
class SimpleCert:
    gamma: arb
    b1: arb
    eta0: arb
    eta1: arb
    ball_ok: bool          # gamma + eta0 < b1
    contraction_ok: bool   # eta1 < b1
    gamma_gt_rho_star: bool
    kg_upper: arb
    kg_krivine: arb
    improvement: arb       # lower bound on (krivine - kg_upper)
    passes: bool


def certify_simple(b1: arb, eta0: arb, eta1: arb, gamma) -> SimpleCert:
    """Certify the simple Wiener contraction (paper Theorem 6.2).

    b1 should be (an enclosure whose lower end is) a certified lower bound on b_1;
    eta0, eta1 enclosures whose upper ends bound the true sums.  We use the
    worst-case ends so the certified comparisons are sound.
    """
    g = to_arb(gamma)
    # worst-case ends
    b1_lo = arb(b1.lower())
    e0_hi = arb(eta0.upper())
    e1_hi = arb(eta1.upper())

    ball_ok = certified_lt(g + e0_hi, b1_lo)          # gamma + eta0 < b1
    contraction_ok = certified_lt(e1_hi, b1_lo)       # eta1 < b1
    rs = rho_star()
    gamma_gt = certified_gt(g, rs)

    kg_upper = arb.pi() / (arb(2) * g)
    krivine = kg_krivine()
    improvement = krivine - kg_upper

    passes = ball_ok and contraction_ok and gamma_gt and certified_gt(improvement, arb(0))
    return SimpleCert(
        gamma=g, b1=b1_lo, eta0=e0_hi, eta1=e1_hi,
        ball_ok=ball_ok, contraction_ok=contraction_ok, gamma_gt_rho_star=gamma_gt,
        kg_upper=kg_upper, kg_krivine=krivine, improvement=improvement, passes=passes,
    )


def _floor_int_str(x: arb) -> int:
    """Exact floor of a rigorous lower bound on x>0, via string parsing (no float)."""
    lo = arb(x.lower())                 # rigorous lower endpoint as an arb
    s = lo.str(40, radius=False).strip()
    if s.startswith("-"):
        # be conservative for negatives: floor towards -inf
        intpart = s[1:].split(".")[0]
        return -(int(intpart) + 1)
    return int(s.split(".")[0])


def max_gamma_simple(b1: arb, eta0: arb, eta1: arb, ndigits: int = 9) -> arb | None:
    """Largest decimal gamma (ndigits after point) with gamma+eta0<b1 and eta1<b1.

    The candidate is proposed by an exact floor and then *certified* with
    ``certified_lt`` (so the float-free trusted-comparison policy holds).
    """
    b1_lo = arb(b1.lower())
    e0_hi = arb(eta0.upper())
    e1_hi = arb(eta1.upper())
    if not certified_lt(e1_hi, b1_lo):
        return None
    scale = arb(10) ** ndigits
    n = _floor_int_str((b1_lo - e0_hi) * scale)
    for k in range(n + 1, n - 6, -1):  # start a hair high, step down to first certified
        g = arb(k) / scale
        if certified_lt(g + e0_hi, b1_lo):
            return g
    return None
