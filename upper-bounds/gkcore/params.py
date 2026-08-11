"""Scheme parameters as exact Arb balls (outward-rounded derived quantities).

The decimals eta, s3, s5 are EXACT inputs (the certificate is rigorous for these
exact rationals). Derived S, alpha, beta, tau=cos(theta), sig=sin(theta) are Arb
enclosures computed once at the working precision.
"""
from __future__ import annotations

from dataclasses import dataclass

from flint import arb, acb


# Two-reservoir (degree 3/5) parameters, paper eq (3.4)/(params).
ETA = "0.136419125"
S3 = "0.34101124"
S5 = "0.05276111"


@dataclass(frozen=True)
class Params:
    eta: arb
    s3: arb
    s5: arb
    # --- 2D reduction (primary; user's exact reduction) ---
    V: arb          # 1 + s3^2 + s5^2
    alphaW: arb     # eta / sqrt(V)   (the He_3 weight in F(w,x)=sgn(w+alphaW He3(x)))
    rho1: arb       # 1/V        coefficient of t   in rho(t)
    rho3: arb       # -s3^2/V    coefficient of t^3 in rho(t)
    rho5: arb       # +s5^2/V    coefficient of t^5 in rho(t)
    # --- (Z,R)-rotation quantities (kept for the 4D cross-check) ---
    S: arb          # sqrt(s3^2 + s5^2)
    alpha: arb      # s3 / S
    beta: arb       # s5 / S
    tau: arb        # cos(theta) = 1/sqrt(1+S^2)
    sig: arb        # sin(theta) = S/sqrt(1+S^2)

    # acb mirrors (for use inside acb.integral integrands)
    eta_c: acb
    alphaW_c: acb
    tau_c: acb
    sig_c: acb


def make_params(eta: str = ETA, s3: str = S3, s5: str = S5) -> Params:
    e = arb(eta)
    a3 = arb(s3)
    a5 = arb(s5)
    V = arb(1) + a3 * a3 + a5 * a5
    alphaW = e / V.sqrt()
    rho1 = arb(1) / V
    rho3 = -(a3 * a3) / V
    rho5 = (a5 * a5) / V
    S = (a3 * a3 + a5 * a5).sqrt()
    alpha = a3 / S
    beta = a5 / S
    one_plus = arb(1) + S * S
    tau = arb(1) / one_plus.sqrt()
    sig = S / one_plus.sqrt()
    return Params(
        eta=e, s3=a3, s5=a5, V=V, alphaW=alphaW, rho1=rho1, rho3=rho3, rho5=rho5,
        S=S, alpha=alpha, beta=beta, tau=tau, sig=sig,
        eta_c=acb(e), alphaW_c=acb(alphaW), tau_c=acb(tau), sig_c=acb(sig),
    )
