"""FULLY ZERO-TRUST certified B_3 and K_G: NOTHING trusted under the bound.
 - N(theta): rigorous acb.integral enclosure (rig_moment).
 - theta-quadrature remainder: composite 4-pt GL, panelwise D_{8,j} bounded
   CANCELLATION-FREE by  V_a(theta) <= |d|^-1 (sum_mu |p_{a,mu}| sqrt(Lx Ly))^2
   (AM-GM 2BUV<=(A-|B|)(U^2+V^2), mu=A-|B|>=1/2 verified; L_X(0.49) precomputed),
   D_{8,j}=sum_a C(8,a) sqrt(V_a V_{8-a}),  remainder = C4 (2pi)^8 / M^9 sum_j D_{8,j}.
No trusted (x,y) GL anywhere.  Usage: python certify_b3_nofloat.py [M] [Kbulk] [prec] [workers]
"""
import sys, time, math, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from concurrent.futures import ProcessPoolExecutor
from flint import arb, acb, ctx as fctx
from gkcore.b3moment import B3Moment
from gkcore.rig_moment import RigMoments
from gkcore.gderiv import GDeriv

MPAN = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
KBULK = int(sys.argv[2]) if len(sys.argv) > 2 else 60
PREC = int(sys.argv[3]) if len(sys.argv) > 3 else 200
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 80

PAS = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)]
TERMS = [(pa, ex) for pa in PAS for ex in (0, 1)]
_B3 = _RM = _GD = _GLN = _GLW = _GMAXSH = None; _LT = {}

def _init():
    global _B3, _RM, _GD, _GLN, _GLW, _GMAXSH, _LT
    fctx.prec = PREC
    _B3 = B3Moment(L=6, n_gl=18, n_pan=8, prec=PREC)
    _RM = RigMoments(_B3, L="10", prec=PREC)
    _GD = GDeriv(_B3)
    _GMAXSH = _RM.global_maxsh(TERMS)
    from kg_certificate.bseries.gauss_legendre import certify_gl_nodes_weights
    _GLN, _GLW = certify_gl_nodes_weights(4, prec=PREC)
    _LT = {(pa, ex): _GD.lhalf_table(pa, ex, 8) for (pa, ex) in TERMS}

def _panel(idx):
    F = _B3.F
    Delta = arb(2) * arb.pi() / arb(MPAN)
    a0 = arb(idx) * Delta; half = Delta / arb(2); mid = a0 + half
    out = {(pa, ex): arb(0) for pa in PAS for ex in (0, 1)}
    d8 = {}
    # panelwise D8 (one interval-theta eval per term)
    for (pa, ex) in TERMS:
        d8[(pa, ex)] = _GD.panel_D8(pa, ex, mid, half, _LT[(pa, ex)])
    # rigorous N at the 4 GL nodes
    for ni in range(4):
        theta = mid + half * _GLN[ni]; w = _GLW[ni]
        tc = acb(theta.cos(), theta.sin())
        thf = float(theta.str(12, radius=False)); twopi = 2 * math.pi
        dist = min(thf % twopi, abs((thf % twopi) - math.pi), twopi - (thf % twopi))
        K = 200 if dist < 0.55 else KBULK
        ctx = _RM.theta_ctx(theta, K, _GMAXSH)
        for pa in PAS:
            csq = (F.c_of(pa, tc)); csq = (csq * csq.conjugate()).real
            for ex in (0, 1):
                N = _RM.assemble_N(ctx, pa, ex)
                out[(pa, ex)] = out[(pa, ex)] + w * csq * N
    ser = {}
    for key, v in out.items():
        x = half * v; m, rm, e = x.mid_rad_10exp()
        ser[key] = (str(m), str(rm), int(e), d8[key].str(30, radius=False))
    return ser

def _check_mu(prec):
    """Rigorously verify mu(theta)=A-|B| >= 0.49 on all of [0,2pi] (panel intervals)."""
    fctx.prec = prec
    B3 = B3Moment(L=6, n_gl=18, n_pan=8, prec=prec); F = B3.F
    NP = 4000; bad = 0
    for i in range(NP):
        c = arb(2) * arb.pi() * (arb(i) + arb(1) / arb(2)) / arb(NP)
        rad = (arb(2) * arb.pi() / arb(NP) / arb(2))
        thI = arb(c.mid() if hasattr(c, "mid") else c)
        thI = arb(c, rad)
        tc = acb(thI.cos(), thI.sin()); r = F.rho_of(tc); d = acb(1) - r * r
        A = (acb(1) / d).real; B = (r / d).real
        mu = A - (B * B).sqrt() if False else A - abs(B)
        if not (mu.lower() >= arb("0.49")):
            bad += 1
    return bad

def main():
    fctx.prec = PREC
    t0 = time.time()
    print(f"FULLY ZERO-TRUST: rigorous N + panelwise cancellation-free D8, M={MPAN}, prec={PREC}", flush=True)
    bad = _check_mu(200)
    print(f"  mu(theta)=A-|B| >= 0.49 on all 4000 panels?  bad={bad}  (must be 0)", flush=True)
    if bad: print("  ABORT: mu hypothesis unverified"); return
    C4 = (arb(math.factorial(4)) ** 4) / (arb(9) * arb(math.factorial(8)) ** 3)
    remfac = (arb(2) * arb.pi()) ** 8 * C4 / (arb(MPAN) ** 9)   # remainder_i = remfac * sum_j D8_j
    Q = {(pa, ex): arb(0) for pa in PAS for ex in (0, 1)}
    sumD8 = {(pa, ex): arb(0) for pa in PAS for ex in (0, 1)}
    def deser(t):
        m, rm, e, d8 = t; ee = arb(10) ** int(e)
        return arb(arb(m) * ee, arb(rm) * ee), arb(d8)
    done = 0
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as ex:
        for ser in ex.map(_panel, range(MPAN), chunksize=4):
            for key, t in ser.items():
                qv, d8 = deser(t); Q[key] = Q[key] + qv; sumD8[key] = sumD8[key] + d8
            done += 1
            if done % 256 == 0 or done == MPAN:
                print(f"  panel {done}/{MPAN} [{time.time()-t0:.0f}s]", flush=True)
    twopi = arb(2) * arb.pi()
    Q = {k: v / twopi for k, v in Q.items()}
    print("\n(p,a)  sqrt(Q_Phi^up)   sqrt(Q_xy^up)  (rigorous N + cancellation-free D8)", flush=True)
    sP = arb(0); sD = arb(0); maxrem = arb(0)
    for pa in PAS:
        rem0 = remfac * sumD8[(pa, 0)]; rem1 = remfac * sumD8[(pa, 1)]
        maxrem = max(maxrem, arb(rem0.upper()), arb(rem1.upper()))
        qpu = arb(Q[(pa, 0)].upper()) + rem0; qdu = arb(Q[(pa, 1)].upper()) + rem1
        sp = qpu.sqrt(); sd = qdu.sqrt(); sP = sP + sp; sD = sD + sd
        print(f"  {pa}: {sp.str(8):>13} {sd.str(8):>13}", flush=True)
    Smink = sP * sP + arb(4) * sD * sD
    B3 = (arb.pi() / arb(6).sqrt()) * Smink.sqrt(); B3u = B3.upper()
    print(f"\nmax per-term D8 remainder = {maxrem.str(6)}")
    print(f"S_bar_Mink (rigorous upper) = {Smink.upper().str(12)}")
    print(f"B_3 <= {B3u.str(12)}   [{time.time()-t0:.0f}s]", flush=True)

    print("\n==== K_G from rigorous B_3 (Wiener + Sobolev) ====", flush=True)
    fctx.prec = 256
    from gkcore.params import make_params
    from gkcore.grid import load_grid
    from gkcore.bseries2d import assemble_b_2d
    from gkcore.sobolev_tail import cs_tail_bounds
    from gkcore.wiener import certify_simple, max_gamma_simple, kg_krivine
    P = make_params(); Mh = 251
    grid, _ = load_grid(ROOT.parents[0] / "theorem-cubic-quintic" / "grid_M251.json")
    b = assemble_b_2d(grid, Mh, Mh, Mh, P); b1 = b[1]
    def head(lo, hi, w1=False):
        s = arb(0)
        for m in range(lo, hi + 1, 2):
            t = abs(b[m]); s = s + (arb(m) * t if w1 else t)
        return s
    T0, T1 = cs_tail_bounds(arb(B3u), Mh, s=3)
    eta0 = head(3, Mh) + T0; eta1 = head(3, Mh, True) + T1
    g = max_gamma_simple(b1, eta0, eta1, ndigits=9); kriv = kg_krivine()
    if g is None: print("  CONTRACTION FAILS"); return
    cert = certify_simple(b1, eta0, eta1, g)
    print(f"  gamma = {g.str(14)}   passes = {cert.passes}")
    print(f"  Krivine K_G = {kriv.str(14)}")
    print(f"  NO-TRUST K_G <= {cert.kg_upper.upper().str(16)}")
    print(f"  improvement >= {cert.improvement.lower().str(8)}", flush=True)
    out = {"scheme": "gaussianized_3_5_reservoir", "rigor": "no-trust (rigorous N + cancellation-free D8)",
           "M_panels": MPAN, "prec": PREC, "mu_min_hypothesis": "A-|B|>=0.49 verified",
           "S_bar_Mink_upper": Smink.upper().str(20), "B3_upper": B3u.str(20),
           "max_D8_remainder": maxrem.str(8), "gamma": g.str(20), "passes": bool(cert.passes),
           "KG_upper": cert.kg_upper.upper().str(30), "KG_krivine": kriv.str(30),
           "improvement_lower": cert.improvement.lower().str(30)}
    (ROOT / "certified" / "certificate_nofloat.json").write_text(json.dumps(out, indent=2))
    print("\n  wrote certified/certificate_nofloat.json", flush=True)

if __name__ == "__main__":
    main()
