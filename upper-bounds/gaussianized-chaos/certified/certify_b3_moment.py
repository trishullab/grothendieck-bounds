"""Certified S_bar_Mink < 2000 via composite 4-point Gauss-Legendre in theta.

Q_{pa,extra} = (1/2pi) int_0^{2pi} |c_pa(theta)|^2 N_{pa}^{extra}(rho(e^{i theta})) dtheta
            (approx by composite 4-pt GL of certified point values)
            + composite-GL remainder C4 Delta^8 D8  (added separately, crude D8).
S_bar_Mink = (sum_pa sqrt(Q_{pa,0}))^2 + 4 (sum_pa sqrt(Q_{pa,1}))^2 < 2000.

This module computes the certified GL-average Q (point values).  The D8 remainder is
added by the driver (see remainder bound below).  Parallel over panels.

Usage: python certify_b3_moment.py [M_panels] [K] [prec] [workers]
"""
import sys, time, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from concurrent.futures import ProcessPoolExecutor
from flint import arb, acb, ctx as fctx
from gkcore.b3moment import B3Moment

MPAN = int(sys.argv[1]) if len(sys.argv) > 1 else 256
K = int(sys.argv[2]) if len(sys.argv) > 2 else 40
PREC = int(sys.argv[3]) if len(sys.argv) > 3 else 110
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 88

PAS = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)]
_B3 = None; _GLN = None; _GLW = None

def _init():
    global _B3, _GLN, _GLW
    fctx.prec = PREC
    _B3 = B3Moment(L=6, n_gl=18, n_pan=8, prec=PREC)
    from kg_certificate.bseries.gauss_legendre import certify_gl_nodes_weights
    _GLN, _GLW = certify_gl_nodes_weights(4, prec=PREC)   # 4-pt GL on [-1,1]

def _panel(idx):
    """Contribution of panel idx to all 18 Q (returned serialized)."""
    F = _B3.F
    Delta = arb(2) * arb.pi() / arb(MPAN)
    a0 = arb(idx) * Delta                       # panel [a0, a0+Delta]
    half = Delta / arb(2); mid = a0 + half
    out = {}
    for (pa, ex) in [(pa, ex) for pa in PAS for ex in (0, 1)]:
        out[(pa, ex)] = arb(0)
    for ni in range(4):
        theta = mid + half * _GLN[ni]
        w = _GLW[ni]
        tc = acb(theta.cos(), theta.sin())
        # adaptive K: the k-series (ratio ~ B/A) converges slowly only near theta=0, pi
        thf = float(theta.str(12, radius=False)); twopi = 2 * math.pi
        dist = min(thf % twopi, abs((thf % twopi) - math.pi), twopi - (thf % twopi))
        Kuse = 160 if dist < 0.45 else K
        for pa in PAS:
            csq = (F.c_of(pa, tc))
            csq = (csq * csq.conjugate()).real        # |c_pa|^2 (arb)
            for ex in (0, 1):
                N = _B3.point_N(pa, ex, theta, K=Kuse)
                out[(pa, ex)] = out[(pa, ex)] + w * csq * N
    # multiply panel factor (Delta/2) and serialize
    fac = half
    ser = {}
    for key, v in out.items():
        x = fac * v
        m, rm, e = x.mid_rad_10exp(); ser[key] = (str(m), str(rm), int(e))
    return ser

def main():
    fctx.prec = PREC
    t0 = time.time()
    Q = {(pa, ex): arb(0) for pa in PAS for ex in (0, 1)}
    def deser(t):
        m, rm, e = t; ee = arb(10) ** int(e); return arb(arb(m) * ee, arb(rm) * ee)
    done = 0
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as ex:
        for ser in ex.map(_panel, range(MPAN), chunksize=1):
            for key, t in ser.items():
                Q[key] = Q[key] + deser(t)
            done += 1
            if done % 32 == 0: print(f"  panels {done}/{MPAN} [{time.time()-t0:.0f}s]", flush=True)
    twopi = arb(2) * arb.pi()
    Q = {k: v / twopi for k, v in Q.items()}
    print("\n(p,a)  sqrt(Q_Phi)        sqrt(Q_xy)")
    sP = arb(0); sD = arb(0)
    for pa in PAS:
        qp = arb(Q[(pa, 0)].upper()).sqrt(); qd = arb(Q[(pa, 1)].upper()).sqrt()
        sP = sP + qp; sD = sD + qd
        print(f"  {pa}: {qp.str(8):>14} {qd.str(8):>14}")
    Smink = sP * sP + arb(4) * sD * sD
    print(f"\nS_bar_Mink (GL-avg point values, NO D8 remainder yet) = {Smink.upper().str(8)}")
    print(f"  < 2000 ? {Smink.upper() < arb(2000)}   [{time.time()-t0:.0f}s]")
    print(f"  => B_3 <= {((arb.pi()/arb(6).sqrt())*Smink.sqrt()).upper().str(8)}")

if __name__ == "__main__":
    main()
