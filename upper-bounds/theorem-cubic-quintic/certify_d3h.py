"""Certified ||D^3 H||_{L2(T)} for the cubic-quintic scheme (the heavy step).

Route (combined kernel — the per-term Minkowski split has an analytic floor ~54.5):

  ||D^3 H||^2 = (1/2pi) int |D^3 H(e^{i th})|^2 dth
             <= (pi^2/6) * (1/2pi) int S(th) dth          [trace inequality, pointwise]
              = (pi^2/6) * (1/pi) int_0^pi S(th) dth      [S(-th) = S(th): real coeffs]

with S(th) = ||Phi_3||^2_{L2(gamma_2)} + 4 ||d_x d_y Phi_3||^2 the combined-kernel
trace functional (see the paper's note; D^3 H(t) = T_{-t}[Phi_3(t)]).

The theta-average is a composite 4-point Gauss-Legendre sum of POINT values of S
(rigorous: gkcore.crossmoment.CrossS.S_at — acb.integral base moments, k-series,
Chernoff tail, full-measure) plus the classical Gauss remainder per panel

    err_panel = C4 * Delta^9 * sup_panel |S^(8)|,   C4 = (4!)^4 / (9 (8!)^3),

with sup |S^(8)| bounded cancellation-free by CrossS.panel_S8 (theta-jets on the
panel interval + L(0.49) tables; valid since mu(theta) = A - |B| >= 0.49, which is
certified first over the whole circle together with |1 - rho^2| >= 0.3724).

Usage:  $FLINT certify_d3h.py [M=1024] [KBULK=110] [KEDGE=200] [PREC=256] [WORKERS=52]

Writes d3h_certificate.json.  Expected wall-clock: ~15 minutes on ~50 cores
(M=1024 panels on [0, pi] => 4096 rigorous S evaluations + 1024 panel-S8 bounds).
Expected result:  average ~ 126.5  =>  ||D^3 H|| <= ~14.5   (numeric B_3 ~ 0.88;
the paper's certificate needs only ||D^3 H|| < 36).

PANEL-COUNT GOTCHA: the cancellation-free panel S8 bound grows SUPER-exponentially
with the panel width (the interval theta-jets lose cross-term cancellation): at
half-width pi/2048 it is ~8e17 (remainder ~1e-11 total), at pi/512 it is ~7e31
(remainder ~5e6 — useless).  Do not lower M below ~1024; raising it only helps.
"""
import sys, time, json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))     # upper-bounds/ (gkcore, kg_certificate)
from concurrent.futures import ProcessPoolExecutor
from flint import arb, acb, ctx as fctx

M = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
KBULK = int(sys.argv[2]) if len(sys.argv) > 2 else 110
KEDGE = int(sys.argv[3]) if len(sys.argv) > 3 else 200
PREC = int(sys.argv[4]) if len(sys.argv) > 4 else 256
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 52
EDGE_DIST = 0.55          # |theta - {0, pi}| below this uses K = KEDGE

_X = None
_GLN = _GLW = None


def _init():
    global _X, _GLN, _GLW
    fctx.prec = PREC
    from gkcore.crossmoment import CrossS
    from kg_certificate.bseries.gauss_legendre import certify_gl_nodes_weights
    _X = CrossS(prec=PREC)
    _X.lhalf_tables()                      # build L(0.49) tables once per worker
    _GLN, _GLW = certify_gl_nodes_weights(4, prec=PREC)


def _ser(x):
    m, rm, e = x.mid_rad_10exp()
    return (str(m), str(rm), int(e))


def _deser(t):
    m, rm, e = t
    ee = arb(10) ** int(e)
    return arb(arb(m) * ee, arb(rm) * ee)


def _panel(idx):
    """One panel of [0, pi]: (sum_i w_i S(node_i), panel_S8) serialized."""
    fctx.prec = PREC
    Delta = arb.pi() / arb(M)
    a0 = arb(idx) * Delta
    half = Delta / arb(2)
    mid = a0 + half
    acc = arb(0)
    for ni in range(4):
        th = mid + half * _GLN[ni]
        w = _GLW[ni] * half                 # scale reference [-1,1] weight to the panel
        thf = float(th.str(12, radius=False))
        dist = min(abs(thf), abs(math.pi - thf))
        K = KEDGE if dist < EDGE_DIST else KBULK
        S = _X.S_at(th, K=K)
        acc = acc + w * S
    S8 = _X.panel_S8(mid, arb(half.upper()))   # arb in, outward: covers the whole panel
    return (_ser(acc), _ser(arb(S8)))


def main():
    fctx.prec = PREC
    t0 = time.time()
    print(f"[D3H] combined-kernel certified average: M={M} panels on [0,pi], "
          f"K={KBULK}/{KEDGE}(edge<{EDGE_DIST}), prec={PREC}, workers={WORKERS}", flush=True)

    # Phase 0: circle hypotheses  mu >= 0.49, |1-rho^2| >= 0.3724
    from gkcore.crossmoment import CrossS
    X0 = CrossS(prec=PREC)
    bad = X0.mu_check(npanels=4000)
    print(f"[D3H] hypothesis check on [0,pi] (4000 arcs): mu(theta)>=0.49 and "
          f"|1-rho^2|>=0.3724  ->  bad={bad} (must be 0)  [{time.time()-t0:.0f}s]", flush=True)
    if bad:
        print("[D3H] ABORT: circle hypothesis failed"); sys.exit(2)

    # Phase 1: panels in parallel
    C4 = arb(math.factorial(4)) ** 4 / (arb(9) * arb(math.factorial(8)) ** 3)
    Delta = arb.pi() / arb(M)
    gl_total = arb(0)
    rem_total = arb(0)
    S8_max = arb(0)
    done = 0
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as ex:
        for (sacc, s8) in ex.map(_panel, range(M), chunksize=1):
            gl_total = gl_total + _deser(sacc)
            s8v = _deser(s8)
            rem_total = rem_total + C4 * (Delta ** 9) * s8v
            if s8v.upper() > S8_max:
                S8_max = arb(s8v.upper())
            done += 1
            if done % 16 == 0 or done == M:
                el = time.time() - t1
                eta = el / done * (M - done)
                print(f"[D3H]   panel {done}/{M}  [{el:.0f}s, ETA {eta:.0f}s]", flush=True)

    avg = (gl_total + rem_total) / arb.pi()
    avg_up = arb(avg.upper())
    B3 = (arb.pi() / arb(6).sqrt()) * avg_up.sqrt()
    B3_up = arb(B3.upper())
    print(f"\n[D3H] (1/pi) int_0^pi S  (GL part)      = {gl_total.str(12)} / pi", flush=True)
    print(f"[D3H] total GL remainder (C4 D^9 S8)     = {rem_total.upper().str(6)}   "
          f"(max panel S8 = {S8_max.str(6)})", flush=True)
    print(f"[D3H] certified average of S             = {avg.str(12)}  (upper {avg_up.str(10)})", flush=True)
    print(f"[D3H] ||D^3 H|| <= (pi/sqrt6) sqrt(avg)  = {B3.str(12)}", flush=True)
    print(f"[D3H] CERTIFIED  ||D^3 H|| <= {B3_up.str(15)}   [{time.time()-t0:.0f}s total]", flush=True)

    out = {
        "quantity": "||D^3 H||_{L2(T)} for the cubic-quintic scheme",
        "route": "combined-kernel trace average: B3^2 <= (pi^2/6) * (1/pi) int_0^pi S(theta) dtheta",
        "S_definition": "S = ||Phi_3||^2_{L2(gamma2)} + 4 ||dx dy Phi_3||^2, Phi_3 = sum_pa c_pa(t) G_pa",
        "M_panels_on_0_pi": M, "gl_points_per_panel": 4,
        "K_bulk": KBULK, "K_edge": KEDGE, "edge_dist": EDGE_DIST, "prec_bits": PREC,
        "mu_hypothesis": "mu(theta)=A-|B|>=0.49 and |1-rho^2|>=0.3724 verified on 4000 arcs of [0,pi]",
        "symmetry": "S(-theta)=S(theta) since all construction coefficients are real",
        "avg_S_upper": avg_up.str(25),
        "gl_sum": gl_total.str(25),
        "remainder_total_upper": str(rem_total.upper().str(15)),
        "max_panel_S8": S8_max.str(10),
        "B3_upper": B3_up.str(25),
        "seconds": round(time.time() - t0, 1),
    }
    (HERE / "d3h_certificate.json").write_text(json.dumps(out, indent=2))
    print(f"[D3H] wrote d3h_certificate.json", flush=True)


if __name__ == "__main__":
    main()
