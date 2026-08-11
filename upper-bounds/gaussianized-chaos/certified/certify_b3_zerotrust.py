"""ZERO-TRUST certified B_3 and K_G: N(theta) via acb.integral (rigorous, no trusted GL),
composite 4-pt GL theta-average, plus the D8 quadrature remainder.

Every N(theta) is a certified Arb enclosure (base moments I_{eps,q}(A) by acb.integral,
normal-form x^3=sqrt6 h+3x reduction, k-series + Cauchy-Schwarz Chernoff tail).  The
theta-integral error is bounded by the D8 remainder (results/d8_uniform.json).

Usage: python certify_b3_zerotrust.py [M_panels] [Kbase] [prec] [workers]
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

MPAN = int(sys.argv[1]) if len(sys.argv) > 1 else 64
KBASE = int(sys.argv[2]) if len(sys.argv) > 2 else 120
PREC = int(sys.argv[3]) if len(sys.argv) > 3 else 200
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 80

PAS = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)]
TERMS = [(pa, ex) for pa in PAS for ex in (0, 1)]
_B3 = None; _RM = None; _GLN = None; _GLW = None; _GMAXSH = None

def _init():
    global _B3, _RM, _GLN, _GLW, _GMAXSH
    fctx.prec = PREC
    _B3 = B3Moment(L=6, n_gl=18, n_pan=8, prec=PREC)
    _RM = RigMoments(_B3, L="10", prec=PREC)
    _GMAXSH = _RM.global_maxsh(TERMS)
    from kg_certificate.bseries.gauss_legendre import certify_gl_nodes_weights
    _GLN, _GLW = certify_gl_nodes_weights(4, prec=PREC)

def _panel(idx):
    F = _B3.F
    Delta = arb(2) * arb.pi() / arb(MPAN)
    a0 = arb(idx) * Delta; half = Delta / arb(2); mid = a0 + half
    out = {(pa, ex): arb(0) for pa in PAS for ex in (0, 1)}
    for ni in range(4):
        theta = mid + half * _GLN[ni]; w = _GLW[ni]
        tc = acb(theta.cos(), theta.sin())
        thf = float(theta.str(12, radius=False)); twopi = 2 * math.pi
        dist = min(thf % twopi, abs((thf % twopi) - math.pi), twopi - (thf % twopi))
        K = 200 if dist < 0.5 else KBASE
        ctx = _RM.theta_ctx(theta, K, _GMAXSH)         # shared base moments
        for pa in PAS:
            csq = (F.c_of(pa, tc)); csq = (csq * csq.conjugate()).real
            for ex in (0, 1):
                N = _RM.assemble_N(ctx, pa, ex)
                out[(pa, ex)] = out[(pa, ex)] + w * csq * N
    ser = {}
    for key, v in out.items():
        x = half * v; m, rm, e = x.mid_rad_10exp(); ser[key] = (str(m), str(rm), int(e))
    return ser

def main():
    fctx.prec = PREC
    t0 = time.time()
    C4 = (arb(math.factorial(4)) ** 4) / (arb(9) * arb(math.factorial(8)) ** 3)
    remc = (arb(2) * arb.pi()) ** 8 * C4 / (arb(MPAN) ** 8)
    d8path = ROOT / "results" / "d8_uniform.json"
    D8 = {}
    if d8path.exists():
        for k, v in json.loads(d8path.read_text())["D8"].items():
            ps, exs = k.rsplit(",", 1)
            pa = tuple(int(z) for z in ps.strip("()").split(", "))
            D8[(pa, int(exs))] = arb(v)
    print(f"ZERO-TRUST: rigorous N via acb.integral, M={MPAN} panels, prec={PREC}", flush=True)
    Q = {(pa, ex): arb(0) for pa in PAS for ex in (0, 1)}
    def deser(t):
        m, rm, e = t; ee = arb(10) ** int(e); return arb(arb(m) * ee, arb(rm) * ee)
    done = 0
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as ex:
        for ser in ex.map(_panel, range(MPAN), chunksize=1):
            for key, t in ser.items(): Q[key] = Q[key] + deser(t)
            done += 1
            print(f"  panel {done}/{MPAN} [{time.time()-t0:.0f}s]", flush=True)
    twopi = arb(2) * arb.pi()
    Q = {k: v / twopi for k, v in Q.items()}
    print("\n(p,a)  sqrt(Q_Phi^up)   sqrt(Q_xy^up)  (rigorous N + D8 remainder)", flush=True)
    sP = arb(0); sD = arb(0); maxrad = arb(0)
    for pa in PAS:
        qpu = arb(Q[(pa, 0)].upper()); qdu = arb(Q[(pa, 1)].upper())
        maxrad = max(maxrad, arb(Q[(pa,0)].rad()), arb(Q[(pa,1)].rad()))
        if D8:
            qpu = qpu + remc * D8[(pa, 0)]; qdu = qdu + remc * D8[(pa, 1)]
        sp = qpu.sqrt(); sd = qdu.sqrt(); sP = sP + sp; sD = sD + sd
        print(f"  {pa}: {sp.str(8):>13} {sd.str(8):>13}", flush=True)
    Smink = sP * sP + arb(4) * sD * sD
    B3 = (arb.pi() / arb(6).sqrt()) * Smink.sqrt(); B3u = B3.upper()
    print(f"\nmax Q rigorous radius (acb.integral N) = {maxrad.str(6)}")
    print(f"S_bar_Mink (rigorous upper) = {Smink.upper().str(12)}")
    print(f"B_3 <= {B3u.str(12)}   [{time.time()-t0:.0f}s]", flush=True)

    print("\n==== K_G from rigorous B_3 (Wiener + Sobolev tail) ====", flush=True)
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
    if g is None:
        print("  CONTRACTION FAILS"); return
    cert = certify_simple(b1, eta0, eta1, g)
    print(f"  gamma = {g.str(14)}   passes = {cert.passes}")
    print(f"  Krivine K_G = {kriv.str(14)}")
    print(f"  ZERO-TRUST K_G <= {cert.kg_upper.upper().str(16)}")
    print(f"  improvement >= {cert.improvement.lower().str(8)}", flush=True)
    out = {
        "scheme": "gaussianized_3_5_reservoir", "rigor": "zero-trust N via acb.integral",
        "M_panels": MPAN, "prec": PREC,
        "S_bar_Mink_upper": Smink.upper().str(20), "B3_upper": B3u.str(20),
        "max_N_quad_radius": maxrad.str(8),
        "gamma": g.str(20), "passes": bool(cert.passes),
        "KG_upper": cert.kg_upper.upper().str(30), "KG_krivine": kriv.str(30),
        "improvement_lower": cert.improvement.lower().str(30),
    }
    (ROOT / "certified" / "certificate_zerotrust.json").write_text(json.dumps(out, indent=2))
    print(f"\n  wrote certified/certificate_zerotrust.json", flush=True)

if __name__ == "__main__":
    main()
