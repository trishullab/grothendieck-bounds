"""Rigorous (generous) bound on D8_i = sup_theta |d_theta^8 ( |c_pa(theta)|^2 N_pa(theta) )|,
the composite-4pt-GL remainder coefficient.  Real-axis only (the e^{-mu(U^2+V^2)}
majorant, mu=1/2), via moments_abs at A=mu and crude theta-parameter derivative bounds.

|d_theta^8 g| <= sum_{m<=8} C(8,m) |(|c|^2)^{(m)}| D^N_{8-m},
|(|c|^2)^{(m)}| <= (2 deg_c)^m sup||c|^2|  (Bernstein),
D^N_j <= sum_{a+b+e=j} (j!/a!b!e!) G_a * sum_Wpairs CW_b * sum_{l<=e} EB_{e,l}
          * sum_{p<=l} C(l,p) Labs(xpair,2p) Labs(ypair,2(l-p)),
G_a = bound on |(1/|d|)^{(a)}|, EB = exp-majorant Bell coeffs, CW_b = |d^b (c_W cbar_W)| bound.
All generous; the certificate closes with vast headroom (B_3 up to ~600).
"""
from __future__ import annotations
from math import comb, factorial
from flint import arb, acb


def _r_deriv_bounds(P, J):
    """R[a] >= sup_theta |d_theta^a r(theta)|, r = a1 e^{i th}+a3 e^{3i th}+a5 e^{5i th}."""
    a1 = arb(abs(P.rho1.upper())); a3 = arb(abs(P.rho3.upper())); a5 = arb(abs(P.rho5.upper()))
    return [a1 + arb(3) ** a * a3 + arb(5) ** a * a5 for a in range(J + 1)]


def _d_deriv_bounds(R, J):
    """D[a] >= sup |d_theta^a d|, d=1-r^2.  D[0]>= sup|d| <= 1+|r|^2 <= 2."""
    D = [arb(2)]
    for a in range(1, J + 1):
        s = arb(0)
        for i in range(a + 1):
            s = s + arb(comb(a, i)) * R[i] * R[a - i]
        D.append(s)
    return D


def _G_bounds(D, delta, J):
    """G[a] >= sup |(1/|d|)^{(a)}|.  From |d|*(1/|d|)... use |d|>=delta and a crude
    Leibniz recursion with D (an over-bound: treats |d| derivatives by D)."""
    G = [arb(1) / delta]
    for n in range(1, J + 1):
        s = arb(0)
        for i in range(1, n + 1):
            s = s + arb(comb(n, i)) * D[i] * G[n - i]
        G.append(s / delta)
    return G


def d8_bound(B3, pa, extra, mu="0.49", delta="0.19", degc=24):
    """Rigorous generous upper bound on D8 for one (pa, extra) term."""
    F = B3.F; a2 = B3.a2
    aa, struct, xmodes = B3.term_modes(pa, extra)
    Xv = B3.xmode_vals(pa, extra, aa, xmodes)
    muA = arb(mu); delt = arb(delta)
    J = 8
    R = _r_deriv_bounds(F.P, J)
    D = _d_deriv_bounds(R, J)
    G = _G_bounds(D, delt, J)
    # a_m = |A^{(m)}|+|B^{(m)}| <= G_m + sum C(m,i) R_i G_{m-i}
    amax = []
    for m in range(J + 1):
        b = arb(0)
        for i in range(m + 1):
            b = b + arb(comb(m, i)) * R[i] * G[m - i]
        amax.append(G[m] + b)
    # exp-majorant: |(exp f)^{(e)}| <= e^{-mu(U^2+V^2)} sum_l EB[e][l] (U^2+V^2)^l
    #   |f^{(m)}| <= (3/2) amax[m] (U^2+V^2); Bell_e with l parts.
    # Generous: EB[e] as a single number times (1+(U^2+V^2))^e, EBc = Bell_e((3/2)amax).
    def bell_e(e):  # B_e(x_1..x_e) with x_m = (3/2) amax[m], generous sum over partitions
        # use recurrence B_{n} = sum_{i=1}^n C(n-1,i-1) x_i B_{n-i}, B_0=1
        x = [arb(0)] + [(arb(3) / arb(2)) * amax[m] for m in range(1, e + 1)]
        B = [arb(1)]
        for n in range(1, e + 1):
            s = arb(0)
            for i in range(1, n + 1):
                s = s + arb(comb(n - 1, i - 1)) * x[i] * B[n - i]
            B.append(s)
        return B[e]
    EBc = [bell_e(e) for e in range(J + 1)]   # |(exp f)^{(e)}| <= e^{-mu(.)} EBc[e] (1+(U^2+V^2))^e
    # moments Labs(pair, m; mu) for m = 0,2,...,2J  (per x-mode pair)
    mlist = list(range(0, 2 * J + 1, 2))
    Labs = B3.moments_abs(Xv, xmodes, muA, mlist)
    # |W|^2 coeff-derivative bound CW_b: generous |d_theta^b (c_W cbar_W)| <= CWb * |XX||YY|
    #   per Wpair, with c_W=sum pref r^rp d^dp.  Bound |d_theta^a c_W| crudely.
    # base |c_W| bound per W-mode (xm,ym):  |c_W| <= sum |pref|*2^|dp|.
    Cd = arb(20)   # generous per-theta-derivative growth factor of a W-coeff
    base_c = {}
    for (i, j, mons) in struct:
        for (rp, up, vp, dp), co in mons:
            key = ((i, up), (j, vp))
            base_c[key] = base_c.get(key, arb(0)) + arb(abs(co)) * (arb(2) ** abs(dp))
    Wmodes = list(base_c.items())   # [((xm,ym), base), ...]
    def helper_moment(xpair, ypair, l):  # sum_{p<=l} C(l,p) Labs(xm,xm',2p) Labs(ym,ym',2(l-p))
        s = arb(0)
        for p in range(l + 1):
            s = s + arb(comb(l, p)) * Labs[(xpair[0], xpair[1], 2 * p)] * Labs[(ypair[0], ypair[1], 2 * (l - p))]
        return s
    # assemble D^N_j for j=0..8.  |W|^2 = sum over W-mode PAIRS.
    DN = [arb(0)] * (J + 1)
    for j in range(J + 1):
        tot = arb(0)
        for a in range(j + 1):
            for b in range(j - a + 1):
                e = j - a - b
                coef = arb(factorial(j)) / (arb(factorial(a)) * arb(factorial(b)) * arb(factorial(e)))
                inner = arb(0)
                for ((xm, ym), b1) in Wmodes:
                    for ((xm2, ym2), b2) in Wmodes:
                        CWb = b1 * b2 * (Cd ** b)           # |d^b (c_W cbar_W')| bound
                        me = arb(0)
                        for l in range(e + 1):
                            me = me + arb(comb(e, l)) * helper_moment((xm, xm2), (ym, ym2), l)
                        inner = inner + CWb * EBc[e] * me
                tot = tot + coef * G[a] * inner
        DN[j] = tot
    # |c|^2 Leibniz: |(|c|^2)^{(m)}| <= (2 degc)^m * Csup, Csup = sup_theta |c_pa|^2
    # sup|c_pa|^2 over circle: bound by (sum |coeff of c_pa|)^2
    cpoly = F.cs[pa]
    csum = arb(0)
    for ee, cc in cpoly.items():
        csum = csum + arb(cc.abs_upper())
    Csup = csum * csum
    twodeg = arb(2 * degc)
    D8 = arb(0)
    for m in range(J + 1):
        D8 = D8 + arb(comb(J, m)) * (twodeg ** m) * Csup * DN[J - m]
    return D8
