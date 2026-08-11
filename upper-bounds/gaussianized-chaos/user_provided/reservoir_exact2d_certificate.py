#!/usr/bin/env python3
"""
Exact 2D reduction and Wiener-contraction certificate for the Gaussianized 3+5
reservoir scheme.

This is pure Python (numpy/scipy only).  It is designed as the pre-Arb proof checker:
all formulas are the exact formulas to intervalize later.  It deliberately separates
finite head computation from the single analytic tail input.

Key reduction.
Let V=1+s3^2+s5^2 and alpha=eta/sqrt(V).  Put
    F(w,x)=sign(sqrt(V) w + eta He_3(x)) = sign(w + alpha He_3(x)).
For the reservoir scheme
    f=sign(Z+eta He_3(X)+s3 Gamma_3+s5 Gamma_5),
    g=sign(Z-eta He_3(X)-s3 Gamma_3+s5 Gamma_5),
the weighted correlation is
    H(t) = (pi/2) sum_{a,b>=0} A_{a,b}^2 rho(t)^a (-t)^b,
where
    A_{a,b}=E[ H_a(W) H_b(X) F(W,X) ],
    rho(t)=(t-s3^2 t^3+s5^2 t^5)/V.
Equivalently, integrating W first,
    A_{a,b}=E_X[ H_b(X) q_a(alpha He_3(X)) ],
with q_0(u)=erf(u/sqrt(2)) and q_a(u)=2 phi(u) H_{a-1}(-u)/sqrt(a).

The final algebraic lemma is:
If H(t)=b1 t+E(t), eta0=sum_{m>=3}|b_m|, eta1=sum_{m>=3}m|b_m|, and
    gamma+eta0 < b1,    eta1 < b1,
then sum_n |[z^n]H^{-1}(z)| gamma^n < 1.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import erf


@dataclass(frozen=True)
class Params:
    eta: float = 0.136419125
    s3: float = 0.34101124
    s5: float = 0.05276111

    @property
    def V(self) -> float:
        return 1.0 + self.s3 * self.s3 + self.s5 * self.s5

    @property
    def alpha(self) -> float:
        return self.eta / math.sqrt(self.V)

    @property
    def rho_coeffs(self) -> Tuple[Tuple[int, float], ...]:
        V = self.V
        return ((1, 1.0 / V), (3, -self.s3 * self.s3 / V), (5, self.s5 * self.s5 / V))


def orth_hermite_values(x: np.ndarray, nmax: int) -> np.ndarray:
    H = np.empty((nmax + 1, x.size), dtype=np.float64)
    H[0] = 1.0
    if nmax >= 1:
        H[1] = x
    for n in range(1, nmax):
        H[n + 1] = (x * H[n] - math.sqrt(n) * H[n - 1]) / math.sqrt(n + 1)
    return H


def q_table(u: np.ndarray, amax: int) -> np.ndarray:
    q = np.empty((amax + 1, u.size), dtype=np.float64)
    q[0] = erf(u / math.sqrt(2.0))
    if amax == 0:
        return q
    phi = np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
    y = -u
    Hprev = np.ones_like(u)
    q[1] = 2.0 * phi * Hprev
    if amax == 1:
        return q
    Hcur = y.copy()
    q[2] = 2.0 * phi * Hcur / math.sqrt(2.0)
    for n in range(1, amax - 1):
        Hnext = (y * Hcur - math.sqrt(n) * Hprev) / math.sqrt(n + 1)
        q[n + 2] = 2.0 * phi * Hnext / math.sqrt(n + 2)
        Hprev, Hcur = Hcur, Hnext
    return q


def compute_A(params: Params, nmax: int, gh_order: int) -> np.ndarray:
    nodes_raw, weights_raw = hermgauss(gh_order)
    x = math.sqrt(2.0) * nodes_raw
    w = weights_raw / math.sqrt(math.pi)
    H = orth_hermite_values(x, nmax)
    H3 = (x**3 - 3.0 * x) / math.sqrt(6.0)
    q = q_table(params.alpha * H3, nmax)
    return q @ (H * w[None, :]).T


def H_coefficients_from_A(params: Params, A: np.ndarray, degree: int) -> np.ndarray:
    rho = np.zeros(degree + 1, dtype=np.float64)
    for d, c in params.rho_coeffs:
        if d <= degree:
            rho[d] = c
    rho_powers = []
    p = np.zeros(degree + 1, dtype=np.float64)
    p[0] = 1.0
    rho_powers.append(p.copy())
    for _ in range(1, A.shape[0]):
        p = np.convolve(p, rho)[: degree + 1]
        rho_powers.append(p.copy())

    coeff = np.zeros(degree + 1, dtype=np.float64)
    for a in range(A.shape[0]):
        rp = rho_powers[a]
        for b in range(min(A.shape[1] - 1, degree) + 1):
            val = A[a, b] * A[a, b]
            if b & 1:
                val = -val
            coeff[b:] += val * rp[: degree + 1 - b]
    coeff *= math.pi / 2.0
    return coeff


def invert_series(b: np.ndarray, degree: int) -> np.ndarray:
    a = np.zeros(degree + 1, dtype=np.float64)
    a[1] = 1.0 / b[1]
    for n in range(2, degree + 1):
        a[n] = 0.0
        A_poly = a.copy()
        known = 0.0
        pow_poly = np.zeros(degree + 1)
        pow_poly[0] = 1.0
        for k in range(1, min(n, len(b) - 1) + 1):
            pow_poly = np.convolve(pow_poly, A_poly)[: degree + 1]
            known += b[k] * pow_poly[n]
        a[n] = -known / b[1]
    return a


def contraction_report(b: np.ndarray, head_cut: int, tail_l1: float, tail_d1: float, gamma: float) -> dict:
    idx = range(3, min(head_cut, len(b)-1) + 1, 2)
    e0_head = sum(abs(b[m]) for m in idx)
    e1_head = sum(m * abs(b[m]) for m in idx)
    e0 = e0_head + tail_l1
    e1 = e1_head + tail_d1
    rho_star = math.log(1.0 + math.sqrt(2.0))
    return dict(
        b1=b[1],
        e0_head=e0_head,
        e1_head=e1_head,
        tail_l1=tail_l1,
        tail_d1=tail_d1,
        e0_total=e0,
        e1_total=e1,
        gamma=gamma,
        rho_star=rho_star,
        gamma_minus_rho_star=gamma-rho_star,
        ball_margin=b[1]-gamma-e0,
        contraction_margin=b[1]-e1,
        KG=math.pi/(2.0*gamma),
        KG_Krivine=math.pi/(2.0*rho_star),
        KG_improvement=math.pi/(2.0*rho_star)-math.pi/(2.0*gamma),
        passes=(gamma > rho_star and b[1]-gamma-e0 > 0 and b[1]-e1 > 0),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--degree', type=int, default=121)
    ap.add_argument('--gh', type=int, default=300)
    ap.add_argument('--head-cut', type=int, default=41)
    ap.add_argument('--tail-l1', type=float, default=2e-6)
    ap.add_argument('--tail-d1', type=float, default=2e-4)
    ap.add_argument('--gamma', type=float, default=0.88155)
    ap.add_argument('--inverse-degree', type=int, default=31)
    args = ap.parse_args()

    params = Params()
    print('Params:', params)
    print('V =', f'{params.V:.18e}', 'alpha =', f'{params.alpha:.18e}')
    print('rho(t) coefficients:', params.rho_coeffs)

    A = compute_A(params, args.degree, args.gh)
    b = H_coefficients_from_A(params, A, args.degree)
    print('\nSelected b_m:')
    for m in [1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,51,61,81,101,121]:
        if m <= args.degree:
            print(f'b[{m:3d}] = {b[m]: .18e}')
    print('\nFinite sums:')
    print(f'sum_{{3<=m<={args.degree}}}|b_m|   = {sum(abs(b[m]) for m in range(3,args.degree+1,2)):.18e}')
    print(f'sum_{{3<=m<={args.degree}}}m|b_m|  = {sum(m*abs(b[m]) for m in range(3,args.degree+1,2)):.18e}')
    if args.head_cut < args.degree:
        print(f'observed sum_{{m>{args.head_cut}, m<={args.degree}}}|b_m|  = {sum(abs(b[m]) for m in range(args.head_cut+2 if (args.head_cut+2)%2 else args.head_cut+1,args.degree+1,2)):.18e}')

    inv = invert_series(b, min(args.inverse_degree, args.degree))
    print('\nInverse head:')
    for m in range(1, min(args.inverse_degree,21)+1, 2):
        print(f'a[{m:3d}] = {inv[m]: .18e}')
    print(f'inverse majorant through {min(args.inverse_degree,args.degree)} at gamma={args.gamma}:',
          f'{sum(abs(inv[m])*(args.gamma**m) for m in range(1,min(args.inverse_degree,args.degree)+1)):.18e}')

    rep = contraction_report(b, args.head_cut, args.tail_l1, args.tail_d1, args.gamma)
    print('\nContraction report (uses supplied analytic tail bounds):')
    for k,v in rep.items():
        if isinstance(v, bool): print(k, v)
        else: print(f'{k:28s} {v:.18e}')

if __name__ == '__main__':
    main()
