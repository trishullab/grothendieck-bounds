#!/usr/bin/env python3
"""
Numerical checker for the Sobolev B_3 tail certificate for the Gaussianized 3+5
reservoir scheme.

This script implements the cancellation-preserving physical-space formula

    H(t)=T_{-t}[Psi_{rho(t)}],
    Phi_0=Psi_{rho(t)},
    Phi_{k+1}=D_t Phi_k + (-t) partial_x partial_y Phi_k,
    D^k H(t)=T_{-t}[Phi_k].

It then verifies the Hilbert/Sobolev trace bound

    B_3^2 <= (pi^2/6) * Avg_theta S(theta),
    S(theta)=||Phi_3||_2^2+4||partial_x partial_y Phi_3||_2^2.

For a rigorous proof, the floating-point Gauss-Hermite/trapezoid evaluations here
should be replaced by interval enclosures of the same explicit formulas. The
important point is that no inverse coefficients and no unstable reservoir Hermite
expansion appear in the tail proof.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from numpy.polynomial.hermite import hermgauss

Mon = Tuple[int, int, int, int]  # r^a u^b v^c d^e, d=1-r^2
PolyR = Dict[Mon, float]
PolyT = Dict[int, float]
PolyX = Dict[int, float]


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
    def rho_coeff(self) -> PolyT:
        return {1: 1.0 / self.V, 3: -self.s3 * self.s3 / self.V, 5: self.s5 * self.s5 / self.V}


def t_add(p: PolyT, q: PolyT) -> PolyT:
    r = dict(p)
    for e, c in q.items():
        r[e] = r.get(e, 0.0) + c
    return {e: c for e, c in r.items() if abs(c) > 1e-300}


def t_mul(p: PolyT, q: PolyT) -> PolyT:
    r: Dict[int, float] = defaultdict(float)
    for e, c in p.items():
        for f, d in q.items():
            r[e + f] += c * d
    return {e: c for e, c in r.items() if abs(c) > 1e-300}


def t_D(p: PolyT) -> PolyT:
    return {e: e * c for e, c in p.items() if e * c != 0.0}


def t_eval(p: PolyT, t: complex) -> complex:
    return sum(c * (t ** e) for e, c in p.items())


def phi3_coefficients(params: Params) -> Dict[Tuple[int, int], PolyT]:
    """Coefficients c_{p,a}^{(3)}(t) in Phi_3=sum c_{p,a} d_r^p d_xy^a Psi."""
    rho = params.rho_coeff
    D_rho = {e: e * c for e, c in rho.items()}
    lam = {1: -1.0}
    cs: Dict[Tuple[int, int], PolyT] = {(0, 0): {0: 1.0}}
    for _ in range(3):
        new: Dict[Tuple[int, int], PolyT] = {}
        for (p, a), poly in cs.items():
            q = t_D(poly)
            if q:
                new[(p, a)] = t_add(new.get((p, a), {}), q)
            new[(p + 1, a)] = t_add(new.get((p + 1, a), {}), t_mul(poly, D_rho))
            new[(p, a + 1)] = t_add(new.get((p, a + 1), {}), t_mul(poly, lam))
        cs = new
    return cs


def x_add(p: PolyX, q: PolyX) -> PolyX:
    r: Dict[int, float] = defaultdict(float)
    r.update(p)
    for k, v in q.items():
        r[k] += v
    return {k: v for k, v in r.items() if abs(v) > 1e-300}


def x_mul(p: PolyX, q: PolyX) -> PolyX:
    r: Dict[int, float] = defaultdict(float)
    for a, ca in p.items():
        for b, cb in q.items():
            r[a + b] += ca * cb
    return {k: v for k, v in r.items() if abs(v) > 1e-300}


def x_der(p: PolyX) -> PolyX:
    return {k - 1: k * v for k, v in p.items() if k > 0}


def x_eval(p: PolyX, x: np.ndarray) -> np.ndarray:
    out = 0.0
    for k, c in p.items():
        out = out + c * (x ** k)
    return out


def bell_polynomials(alpha: float, max_a: int = 4) -> Dict[Tuple[int, int], PolyX]:
    """B_{a,i}(x) for d_x^a F(u(x))=sum_i B_{a,i}(x) F^{(i)}(u(x))."""
    # u'(x)=alpha*(3x^2-3)/sqrt(6)
    up: PolyX = {2: alpha * 3.0 / math.sqrt(6.0), 0: -alpha * 3.0 / math.sqrt(6.0)}
    B: Dict[Tuple[int, int], PolyX] = {(0, 0): {0: 1.0}}
    for a in range(max_a):
        for i in range(a + 2):
            expr = x_add(x_der(B.get((a, i), {})), x_mul(up, B.get((a, i - 1), {})))
            if expr:
                B[(a + 1, i)] = expr
    return B


# prefactor polynomials P_{ell,i,j}: d_r^ell d_u^i d_v^j phi = P * phi.
Au: PolyR = {(0, 1, 0, -1): -1.0, (1, 0, 1, -1): 1.0}
Av: PolyR = {(0, 0, 1, -1): -1.0, (1, 1, 0, -1): 1.0}
Ar: PolyR = {
    (1, 0, 0, -1): 1.0,
    (0, 1, 1, -1): 1.0,
    (1, 2, 0, -2): -1.0,
    (2, 1, 1, -2): 2.0,
    (1, 0, 2, -2): -1.0,
}


def r_clean(p: PolyR) -> PolyR:
    return {k: v for k, v in p.items() if abs(v) > 1e-14}


def r_add(p: PolyR, q: PolyR) -> PolyR:
    r: Dict[Mon, float] = defaultdict(float)
    r.update(p)
    for k, v in q.items():
        r[k] += v
    return r_clean(r)


def r_mul(p: PolyR, q: PolyR) -> PolyR:
    r: Dict[Mon, float] = defaultdict(float)
    for (a, b, c, d), co in p.items():
        for (e, f, g, h), co2 in q.items():
            r[(a + e, b + f, c + g, d + h)] += co * co2
    return r_clean(r)


def r_deriv(p: PolyR, var: str) -> PolyR:
    r: Dict[Mon, float] = defaultdict(float)
    for (a, b, c, d), co in p.items():
        if var == "r":
            if a:
                r[(a - 1, b, c, d)] += co * a
            if d:
                # d/d r of (1-r^2)^d is -2 d r (1-r^2)^{d-1}
                r[(a + 1, b, c, d - 1)] += co * d * (-2.0)
        elif var == "u":
            if b:
                r[(a, b - 1, c, d)] += co * b
        elif var == "v":
            if c:
                r[(a, b, c - 1, d)] += co * c
        else:
            raise ValueError(var)
    return r_clean(r)


def r_op(p: PolyR, var: str) -> PolyR:
    A = {"r": Ar, "u": Au, "v": Av}[var]
    return r_add(r_deriv(p, var), r_mul(p, A))


def make_prefactor(ell: int, i: int, j: int) -> PolyR:
    p: PolyR = {(0, 0, 0, 0): 1.0}
    for _ in range(ell):
        p = r_op(p, "r")
    for _ in range(i):
        p = r_op(p, "u")
    for _ in range(j):
        p = r_op(p, "v")
    return p


def eval_prefactor(poly: PolyR, rr: complex, uu: np.ndarray, vv: np.ndarray) -> np.ndarray:
    d = 1.0 - rr * rr
    out = 0.0
    for (rp, up, vp, dp), co in poly.items():
        term: complex | np.ndarray = co
        if rp:
            term = term * (rr ** rp)
        if up:
            term = term * (uu ** up)
        if vp:
            term = term * (vv ** vp)
        if dp:
            term = term * (d ** dp)
        out = out + term
    return out


class Evaluator:
    def __init__(self, params: Params, gh_order: int):
        self.params = params
        self.cs = phi3_coefficients(params)
        self.B = bell_polynomials(params.alpha, 4)
        self.P = {(ell, i, j): make_prefactor(ell, i, j) for ell in range(3) for i in range(5) for j in range(5)}
        nodes, weights = hermgauss(gh_order)
        xs = math.sqrt(2.0) * nodes
        ws = weights / math.sqrt(math.pi)
        self.X = xs[:, None]
        self.Y = xs[None, :]
        self.W = ws[:, None] * ws[None, :]
        self.ux = params.alpha * (self.X**3 - 3.0 * self.X) / math.sqrt(6.0)
        self.uy = params.alpha * (self.Y**3 - 3.0 * self.Y) / math.sqrt(6.0)
        self.BX = {k: x_eval(p, self.X) for k, p in self.B.items()}
        self.BY = {k: x_eval(p, self.Y) for k, p in self.B.items()}

    def rho(self, t: complex) -> complex:
        return t_eval(self.params.rho_coeff, t)

    def phi_deriv(self, ell: int, i: int, j: int, rr: complex) -> np.ndarray:
        u = self.ux
        v = self.uy
        d = 1.0 - rr * rr
        Q = u * u - 2.0 * rr * u * v + v * v
        phi = 1.0 / (2.0 * math.pi * np.sqrt(d)) * np.exp(-Q / (2.0 * d))
        return eval_prefactor(self.P[(ell, i, j)], rr, u, v) * phi

    def basis_term(self, p: int, a: int, rr: complex, extra_xy: int) -> np.ndarray:
        aa = a + extra_xy
        out = 0.0
        if p >= 1:
            ell = p - 1
            for i in range(aa + 1):
                bx = self.BX.get((aa, i), 0)
                if isinstance(bx, int):
                    continue
                for j in range(aa + 1):
                    by = self.BY.get((aa, j), 0)
                    if isinstance(by, int):
                        continue
                    out = out + bx * by * self.phi_deriv(ell, i, j, rr)
            return 2.0 * math.pi * out
        else:
            # p=0. We only ever use aa>=1 here. Each x/y derivative hits the sign threshold at least once.
            for i in range(1, aa + 1):
                bx = self.BX.get((aa, i), 0)
                if isinstance(bx, int):
                    continue
                for j in range(1, aa + 1):
                    by = self.BY.get((aa, j), 0)
                    if isinstance(by, int):
                        continue
                    out = out + bx * by * self.phi_deriv(0, i - 1, j - 1, rr)
            return 2.0 * math.pi * out

    def S(self, theta: float) -> float:
        t = complex(math.cos(theta), math.sin(theta))
        rr = self.rho(t)
        Phi = 0.0
        Dxy = 0.0
        for (p, a), poly in self.cs.items():
            c = t_eval(poly, t)
            Phi = Phi + c * self.basis_term(p, a, rr, 0)
            Dxy = Dxy + c * self.basis_term(p, a, rr, 1)
        return float(np.sum(self.W * (np.abs(Phi) ** 2 + 4.0 * np.abs(Dxy) ** 2)).real)

    def minkowski_piece_arrays(self, theta: float):
        t = complex(math.cos(theta), math.sin(theta))
        rr = self.rho(t)
        keys = sorted(self.cs)
        phi_norms = []
        dxy_norms = []
        for p, a in keys:
            c = t_eval(self.cs[(p, a)], t)
            Phi = c * self.basis_term(p, a, rr, 0)
            Dxy = c * self.basis_term(p, a, rr, 1)
            phi_norms.append(float(np.sum(self.W * np.abs(Phi) ** 2).real))
            dxy_norms.append(float(np.sum(self.W * np.abs(Dxy) ** 2).real))
        return keys, np.array(phi_norms), np.array(dxy_norms)


def odd_tail_power(N: int, power: int, cutoff: int = 10_000_000) -> float:
    start = N + 1
    if start % 2 == 0:
        start += 1
    s = 0.0
    for m in range(start, cutoff, 2):
        s += m ** (-power)
    # safe integral majorant for odd subsequence tail past cutoff
    s += 0.5 * (cutoff - 1) ** (1 - power) / (power - 1)
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gh", type=int, default=70)
    parser.add_argument("--theta", type=int, default=121)
    parser.add_argument("--head-l1", type=float, default=1.1331e-5)
    parser.add_argument("--head-d1", type=float, default=1.58e-4)
    parser.add_argument("--b1", type=float, default=0.88157382)
    parser.add_argument("--N", type=int, default=251)
    parser.add_argument("--Savg-bound", type=float, default=2000.0,
                        help="Analytic/certified bound to use for average S(theta).")
    args = parser.parse_args()

    params = Params()
    ev = Evaluator(params, args.gh)
    thetas = np.linspace(0.0, 2.0 * math.pi, args.theta, endpoint=False)

    Svals = np.array([ev.S(float(th)) for th in thetas])
    print("Parameters")
    print("V      =", params.V)
    print("alpha  =", params.alpha)
    print("rho(t) =", params.rho_coeff)
    print()
    print("Direct average S check, not a rigorous quadrature certificate:")
    print("avg S  ~=", float(np.mean(Svals)))
    print("max S  ~=", float(np.max(Svals)))

    # Minkowski termwise bound for average S.
    acc_phi = None
    acc_dxy = None
    keys = None
    for th in thetas:
        keys, ph, dx = ev.minkowski_piece_arrays(float(th))
        if acc_phi is None:
            acc_phi = ph
            acc_dxy = dx
        else:
            acc_phi += ph
            acc_dxy += dx
    avg_phi = acc_phi / args.theta
    avg_dxy = acc_dxy / args.theta
    minkowski_S = float(np.sum(np.sqrt(avg_phi)) ** 2 + 4.0 * np.sum(np.sqrt(avg_dxy)) ** 2)
    print()
    print("Minkowski termwise average bound, not rigorous quadrature certificate:")
    for key, ph, dx in zip(keys, avg_phi, avg_dxy):
        print(f"  {key}: sqrt(avg Phi^2)={math.sqrt(ph): .8e}, sqrt(avg Dxy^2)={math.sqrt(dx): .8e}")
    print("Minkowski avg S bound ~=", minkowski_S)

    B3_from_direct = math.pi / math.sqrt(6.0) * math.sqrt(float(np.mean(Svals)))
    B3_from_minkowski = math.pi / math.sqrt(6.0) * math.sqrt(minkowski_S)
    B3_cert = math.pi / math.sqrt(6.0) * math.sqrt(args.Savg_bound)
    print()
    print("B3 bound from direct average ~=", B3_from_direct)
    print("B3 bound from Minkowski average ~=", B3_from_minkowski)
    print("B3 bound if certified avg S <=", args.Savg_bound, "is", B3_cert)

    # Final Wiener-contraction algebra using certified B3 bound.
    f0 = math.sqrt(odd_tail_power(args.N, 6))
    f1 = math.sqrt(odd_tail_power(args.N, 4))
    tail_l1 = B3_cert * f0
    tail_d1 = B3_cert * f1
    eta0 = args.head_l1 + tail_l1
    eta1 = args.head_d1 + tail_d1
    rho_star = math.log(1.0 + math.sqrt(2.0))
    gamma = args.b1 - eta0 - 1e-8
    KG = math.pi / (2.0 * gamma)
    KG_K = math.pi / (2.0 * rho_star)
    print()
    print("Final algebra if avg S is certified:")
    print("N                 =", args.N)
    print("tail_l1 factor    =", f0)
    print("tail_d1 factor    =", f1)
    print("tail_l1           =", tail_l1)
    print("tail_d1           =", tail_d1)
    print("eta0              =", eta0)
    print("eta1              =", eta1)
    print("gamma             =", gamma)
    print("gamma-rho_star    =", gamma - rho_star)
    print("KG                =", KG)
    print("Krivine KG        =", KG_K)
    print("improvement       =", KG_K - KG)
    print("ball margin       =", args.b1 - gamma - eta0)
    print("contraction margin=", args.b1 - eta1)
    print("passes            =", gamma > rho_star and args.b1 - gamma - eta0 > 0 and args.b1 - eta1 > 0)


if __name__ == "__main__":
    main()
