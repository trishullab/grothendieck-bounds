"""FINAL certified S_bar_Mink and B_3, INCLUDING the composite-GL quadrature remainder.

Q_{pa,ex} = (1/2pi) int_0^{2pi} |c_pa|^2 N dtheta
          ~ composite 4-pt GL over M panels  +/-  delta Q,
delta Q = (2pi)^8 C4 D8 / M^8,   C4 = (4!)^4 / (9 (8!)^3),
D8 = sup_theta |d_theta^8(|c_pa|^2 N)|  (from results/d8_uniform.json, Cauchy-Schwarz).

S_bar = (sum sqrt(Q^upper_{pa,0}))^2 + 4 (sum sqrt(Q^upper_{pa,1}))^2,
B_3 <= (pi/sqrt6) sqrt(S_bar),  K_G <= pi/(2 gamma) once B_3 admissible.

Usage: python certify_b3_final.py [M_panels] [K] [prec] [workers]
"""
import sys, time, math, json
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
    _GLN, _GLW = certify_gl_nodes_weights(4, prec=PREC)

def _panel(idx):
    F = _B3.F
    Delta = arb(2) * arb.pi() / arb(MPAN)
    a0 = arb(idx) * Delta
    half = Delta / arb(2); mid = a0 + half
    out = {(pa, ex): arb(0) for pa in PAS for ex in (0, 1)}
    for ni in range(4):
        theta = mid + half * _GLN[ni]; w = _GLW[ni]
        tc = acb(theta.cos(), theta.sin())
        thf = float(theta.str(12, radius=False)); twopi = 2 * math.pi
        dist = min(thf % twopi, abs((thf % twopi) - math.pi), twopi - (thf % twopi))
        Kuse = 160 if dist < 0.45 else K
        for pa in PAS:
            csq = F.c_of(pa, tc); csq = (csq * csq.conjugate()).real
            for ex in (0, 1):
                N = _B3.point_N(pa, ex, theta, K=Kuse)
                out[(pa, ex)] = out[(pa, ex)] + w * csq * N
    half = Delta / arb(2)
    ser = {}
    for key, v in out.items():
        x = half * v; m, rm, e = x.mid_rad_10exp(); ser[key] = (str(m), str(rm), int(e))
    return ser

def main():
    fctx.prec = PREC
    t0 = time.time()
    # D8 remainder constant  (2pi)^8 C4 / M^8
    C4 = (arb(math.factorial(4)) ** 4) / (arb(9) * arb(math.factorial(8)) ** 3)
    remc = (arb(2) * arb.pi()) ** 8 * C4 / (arb(MPAN) ** 8)
    d8path = ROOT / "results" / "d8_uniform.json"
    D8 = {}
    if d8path.exists():
        dd = json.loads(d8path.read_text())["D8"]
        for k, v in dd.items():
            ps, exs = k.rsplit(",", 1)
            pa = tuple(int(z) for z in ps.strip("()").split(", "))
            D8[(pa, int(exs))] = arb(v)
        print(f"loaded D8 for {len(D8)} terms; remainder const (2pi)^8 C4/M^8 = {remc.str(6)}")
    else:
        print("WARNING: no results/d8_uniform.json — remainder NOT included (run d8_uniform.py)")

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

    print("\n(p,a)  sqrt(Q_Phi^up)    sqrt(Q_xy^up)   (Q^up includes D8 remainder)")
    sP = arb(0); sD = arb(0); maxrem = arb(0)
    for pa in PAS:
        qpu = arb(Q[(pa, 0)].upper()); qdu = arb(Q[(pa, 1)].upper())
        if D8:
            r0 = remc * D8[(pa, 0)]; r1 = remc * D8[(pa, 1)]
            qpu = qpu + r0; qdu = qdu + r1
            maxrem = max(maxrem, arb(r0.upper()), arb(r1.upper()))
        sp = qpu.sqrt(); sd = qdu.sqrt()
        sP = sP + sp; sD = sD + sd
        print(f"  {pa}: {sp.str(8):>14} {sd.str(8):>14}")
    Smink = sP * sP + arb(4) * sD * sD
    B3 = (arb.pi() / arb(6).sqrt()) * Smink.sqrt()
    B3u = B3.upper()
    print(f"\nmax per-term D8 remainder added to a Q = {maxrem.str(6)}")
    print(f"S_bar_Mink (rigorous upper, incl. remainder) = {Smink.upper().str(10)}")
    print(f"B_3 <= {B3u.str(10)}   [{time.time()-t0:.0f}s]", flush=True)

    # ---- Wiener chain: certified B_3 -> K_G ----
    print("\n==== K_G from certified B_3 (Wiener contraction + Sobolev tail) ====", flush=True)
    fctx.prec = 256
    from gkcore.params import make_params
    from gkcore.grid import load_grid
    from gkcore.bseries2d import assemble_b_2d
    from gkcore.sobolev_tail import cs_tail_bounds
    from gkcore.wiener import certify_simple, max_gamma_simple, rho_star, kg_krivine
    P = make_params(); Mh = 251
    grid, _ = load_grid(ROOT.parents[0] / "theorem-cubic-quintic" / "grid_M251.json")
    b = assemble_b_2d(grid, Mh, Mh, Mh, P)
    b1 = b[1]
    def head(lo, hi, w1=False):
        s = arb(0)
        for m in range(lo, hi + 1, 2):
            t = abs(b[m]); s = s + (arb(m) * t if w1 else t)
        return s
    Bs = arb(B3u)                       # certified upper bound on B_3
    T0, T1 = cs_tail_bounds(Bs, Mh, s=3)
    eta0 = head(3, Mh) + T0
    eta1 = head(3, Mh, True) + T1
    g = max_gamma_simple(b1, eta0, eta1, ndigits=9)
    kriv = kg_krivine()
    if g is None:
        print(f"  CONTRACTION FAILS at B_3={B3u.str(8)} (eta1 or ball condition)."); return
    cert = certify_simple(b1, eta0, eta1, g)
    print(f"  b_1 = {b1.lower().str(14)}   eta0 <= {eta0.upper().str(12)}   eta1 <= {eta1.upper().str(12)}")
    print(f"  gamma = {g.str(14)}   passes = {cert.passes}")
    print(f"  Krivine K_G = {kriv.str(14)}")
    print(f"  CERTIFIED K_G <= {cert.kg_upper.upper().str(16)}")
    print(f"  improvement over Krivine >= {cert.improvement.lower().str(8)}", flush=True)
    out = {
        "scheme": "gaussianized_3_5_reservoir",
        "method": "2D reduction + Wiener contraction + scalar-Sobolev B_3 tail + composite-GL D8 remainder",
        "M_panels": MPAN, "prec_GL": PREC, "prec_wiener": 256,
        "S_bar_Mink_upper": Smink.upper().str(20),
        "B3_upper": B3u.str(20),
        "D8_remainder_max_per_term": maxrem.str(12),
        "b1_lower": b1.lower().str(30),
        "eta0_upper": eta0.upper().str(30), "eta1_upper": eta1.upper().str(30),
        "gamma": g.str(20), "passes": bool(cert.passes),
        "KG_upper": cert.kg_upper.upper().str(30),
        "KG_krivine": kriv.str(30),
        "improvement_lower": cert.improvement.lower().str(30),
    }
    (ROOT / "certified" / "certificate_final.json").write_text(json.dumps(out, indent=2))
    print(f"\n  wrote certified/certificate_final.json", flush=True)

if __name__ == "__main__":
    main()
