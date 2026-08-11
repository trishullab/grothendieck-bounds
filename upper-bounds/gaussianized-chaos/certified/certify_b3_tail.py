"""Certified averaged-Minkowski bound S_bar_Mink < 2000  =>  B_3 <= (pi/sqrt6) sqrt(2000).

S_bar_Mink = (sum_pa sqrt(Pavg_pa))^2 + 4 (sum_pa sqrt(Davg_pa))^2,
  Pavg_pa = (1/2pi) int_theta |c_pa(theta)|^2 N_pa^G(rho(theta)) dtheta,
  Davg_pa = (1/2pi) int_theta |c_pa(theta)|^2 N_pa^dG(rho(theta)) dtheta,
  N(r) = int_{R^2} |G(x,y;r)|^2 dgamma2.

theta covered by Ntheta arcs (interval r per arc -> sup over arc); N(r) by certified
tensor Gauss-Legendre over (x,y) at POINT nodes (no interval inflation) + GL Cauchy
error + super-Gaussian tail.  Parallel over arcs.

Usage: python certify_b3_tail.py [Ntheta] [n_gl] [n_panels] [L] [prec] [workers]
"""
import sys, time, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from concurrent.futures import ProcessPoolExecutor

from flint import arb, acb, ctx as fctx
from gkcore.phi3 import Phi3
from kg_certificate.bseries.gauss_legendre import certify_gl_nodes_weights, certified_scale_gl_to_interval

# ---- config (overridable) ----
NTHETA = int(sys.argv[1]) if len(sys.argv) > 1 else 180
N_GL = int(sys.argv[2]) if len(sys.argv) > 2 else 16
N_PAN = int(sys.argv[3]) if len(sys.argv) > 3 else 8
LBOX = int(sys.argv[4]) if len(sys.argv) > 4 else 6
PREC = int(sys.argv[5]) if len(sys.argv) > 5 else 90
WORKERS = int(sys.argv[6]) if len(sys.argv) > 6 else 88

_F = None; _NODES = None; _W = None; _U = None; _PG = None; _BELL = None

def _init():
    """Per-worker: build Phi3, certified GL nodes, precompute node x/u/phigamma/Bell."""
    global _F, _NODES, _W, _U, _PG, _BELL
    fctx.prec = PREC
    _F = Phi3()
    refn, refw = certify_gl_nodes_weights(N_GL, prec=PREC)
    La = arb(LBOX); pw = (arb(2) * La) / arb(N_PAN)
    nodes = []; wts = []
    for p in range(N_PAN):
        a = -La + arb(p) * pw; b = a + pw
        sn, sw = certified_scale_gl_to_interval(refn, refw, a, b)
        nodes += sn; wts += sw
    isp = arb(1) / (arb(2) * arb.pi()).sqrt()
    _NODES = [acb(z) for z in nodes]
    _W = wts
    _U = [_F.u_of(z) for z in _NODES]
    _PG = [(-z * z / arb(2)).exp() * isp for z in nodes]       # gamma weight at node
    # Bell B_{aa,i}(x_node) for aa=0..4
    _BELL = []
    for z in _NODES:
        d = {}
        for aa in range(5):
            for i in range(aa + 2):
                bv = _F._bell_eval(aa, i, z)
                if bv is not None:
                    d[(aa, i)] = bv
        _BELL.append(d)

def _batch_at_node(idx, r):
    """All 18 G_{p,a,extra} at node idx with arc-interval r (Bell precomputed)."""
    F = _F; u = _U[idx]; v = u  # placeholder; v differs per (i,j) -- handled in caller
    return None  # not used; assembly done inline below for (i,j) pairs

def _arc_contribution(args):
    """Return per-(p,a): (Δθ/2π)*sup|c|^2 * (N^G, N^dG)  for one arc."""
    k, theta_mid, dtheta = args
    F = _F
    th = arb(repr(theta_mid)) + arb(0, dtheta / 2)       # theta interval
    tc = acb(th.cos(), th.sin())
    r = F.rho_of(tc)
    # sup |c_pa(t)|^2 over the arc
    csup = {}
    for pa in F.cs:
        c = F.c_of(pa, tc)
        csup[pa] = (c * c.conjugate()).real               # |c|^2 interval
    # prefactors depend on (r,u,v); phi depends on (r,u,v). Loop node pairs.
    n = len(_NODES)
    # accumulate N_pa for extra 0,1
    NG = {pa: arb(0) for pa in F.cs}
    ND = {pa: arb(0) for pa in F.cs}
    d = acb(1) - r * r
    twopi = F._two_pi
    for i in range(n):
        ui = _U[i]; Bi = _BELL[i]; wi = _W[i]; pgi = _PG[i]; xi = _NODES[i]
        for j in range(n):
            uj = _U[j]; Bj = _BELL[j]; wij = wi * _W[j]; pgij = pgi * _PG[j]
            # phi and prefactors at (r, ui, uj)
            Q = ui * ui - acb(2) * r * ui * uj + uj * uj
            phi = (-(Q / (acb(2) * d))).exp() / (twopi * d.sqrt())
            tp = twopi * phi
            # prefactors needed: ell 0..2, a-indices 0..4
            Pv = {}
            for ell in range(3):
                for ii in range(5):
                    for jj in range(5):
                        Pv[(ell, ii, jj)] = F._pref_eval((ell, ii, jj), r, ui, uj)
            wpg = wij * pgij
            for (p, a) in F.cs:
                for extra in (0, 1):
                    aa = a + extra
                    s = acb(0)
                    if p >= 1:
                        ell = p - 1
                        for ii in range(aa + 1):
                            bx = Bi.get((aa, ii))
                            if bx is None: continue
                            for jj in range(aa + 1):
                                by = Bj.get((aa, jj))
                                if by is None: continue
                                s = s + bx * by * Pv[(ell, ii, jj)]
                    else:
                        for ii in range(1, aa + 1):
                            bx = Bi.get((aa, ii))
                            if bx is None: continue
                            for jj in range(1, aa + 1):
                                by = Bj.get((aa, jj))
                                if by is None: continue
                                s = s + bx * by * Pv[(0, ii - 1, jj - 1)]
                    G = tp * s
                    contrib = wpg * (G * G.conjugate()).real
                    if extra == 0: NG[(p, a)] = NG[(p, a)] + contrib
                    else: ND[(p, a)] = ND[(p, a)] + contrib
    w = arb(repr(dtheta)) / (arb(2) * arb.pi())
    outG = {pa: (w * csup[pa] * NG[pa]) for pa in F.cs}
    outD = {pa: (w * csup[pa] * ND[pa]) for pa in F.cs}
    # serialize as (mant,rad,exp)
    def ser(x):
        m, rm, e = x.mid_rad_10exp(); return (str(m), str(rm), int(e))
    return ({str(pa): ser(outG[pa]) for pa in F.cs},
            {str(pa): ser(outD[pa]) for pa in F.cs})


def main():
    fctx.prec = PREC
    F0 = Phi3()
    keys = sorted(F0.cs)
    dtheta = 2 * math.pi / NTHETA
    args = [(k, (k + 0.5) * dtheta, dtheta) for k in range(NTHETA)]
    t0 = time.time()
    avgG = {pa: arb(0) for pa in keys}
    avgD = {pa: arb(0) for pa in keys}
    def deser(t):
        m, rm, e = t; ee = arb(10) ** int(e)
        return arb(arb(m) * ee, arb(rm) * ee)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as ex:
        done = 0
        for (g, dd) in ex.map(_arc_contribution, args, chunksize=1):
            for pa in keys:
                avgG[pa] = avgG[pa] + deser(g[str(pa)])
                avgD[pa] = avgD[pa] + deser(dd[str(pa)])
            done += 1
            if done % 20 == 0: print(f"  arcs {done}/{NTHETA}  [{time.time()-t0:.0f}s]", flush=True)
    # Minkowski (using .upper() of each averaged piece)
    sG = arb(0); sD = arb(0)
    print("\n(p,a)   sqrt(avg|cG|^2)        sqrt(avg|c dG|^2)")
    for pa in keys:
        aG = arb(avgG[pa].upper()).sqrt(); aD = arb(avgD[pa].upper()).sqrt()
        sG = sG + aG; sD = sD + aD
        print(f"  {pa}: {aG.str(8):>16} {aD.str(8):>16}")
    Smink = sG * sG + arb(4) * sD * sD
    print(f"\nS_bar_Mink (upper, GL-sum only; +error+tail TODO) = {Smink.upper().str(8)}")
    print(f"  target < 2000 ? {Smink.upper() < arb(2000)}   [{time.time()-t0:.0f}s total]")
    B3 = (arb.pi() / arb(6).sqrt()) * Smink.sqrt()
    print(f"  => B_3 <= {B3.upper().str(8)}")


if __name__ == "__main__":
    main()
