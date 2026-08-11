"""Certify the cubic-quintic upper bound  K_G <= pi/(2 gamma),  gamma = 0.881545409.

Single criterion (paper, Proposition `inverse certificate from near-linearity`):

    gamma + Delta_H < b_1,     Delta_H = sum_{m>=3 odd} |b_m|,

which yields  M(gamma) <= (gamma + Delta_H)/b_1 < 1  for the inverse majorant, and
hence the bound via the finite-dimensional transfer + Krivine preprocessing.
(The older Wiener-contraction second condition eta_1 < b_1 is not needed.)

Certified inputs (all Arb, nothing floating-point in the trusted path):
  - head b_m, 3 <= m <= 251:  assembled from the certified A-grid atom
    grid_M251.json (exact-decimal scheme parameters; enclosures certified by
    gkcore.grid / gkcore.ab; regenerate with rebuild_grid.py);
  - b_1 lower bound: same assembly;
  - coefficient tail  sum_{m>251 odd} |b_m| <= B3 * (sum_{m>251 odd} m^-6)^{1/2}
    (paper Lemma `third-order tail`), with  B3 = ||D^3 H||_{L2(T)}  read from
    d3h_certificate.json (produced by certify_d3h.py — the heavy step).

Writes certificate.json (scheme, parameters, per-coefficient enclosures, gates,
bound).  check.py re-verifies the chain from certificate.json alone.

Usage:  $FLINT certify.py          (fast: ~1 minute)
"""
import sys, time, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from flint import arb, ctx

from gkcore.params import make_params, ETA, S3, S5
from gkcore.grid import load_grid
from gkcore.bseries2d import assemble_b_2d
from gkcore.sobolev_tail import odd_power_sum_tail
from gkcore.wiener import rho_star, kg_krivine

GAMMA = "0.881545409"          # paper Theorem `cubic-quintic upper bound`
MHEAD = 251                    # odd head cutoff N

def ser(x: arb):
    m, rm, e = x.mid_rad_10exp()
    return {"m": str(m), "r": str(rm), "e": int(e)}

def main():
    ctx.prec = 256
    t0 = time.time()
    print(f"[CQ] cubic-quintic certificate: gamma={GAMMA}, head N={MHEAD}", flush=True)

    d3h = json.loads((HERE / "d3h_certificate.json").read_text())
    B3 = arb(d3h["B3_upper"])
    B3u = arb(B3.upper())
    print(f"[CQ] ||D^3 H|| <= {B3u.str(12)}   (from d3h_certificate.json, "
          f"M={d3h['M_panels_on_0_pi']} panels, prec={d3h['prec_bits']})", flush=True)

    P = make_params()
    grid, meta = load_grid(HERE / "grid_M251.json")
    print(f"[CQ] loaded A-grid: {len(grid)} entries "
          f"(eta={meta['eta']}, s3={meta['s3']}, s5={meta['s5']})", flush=True)
    assert (meta["eta"], meta["s3"], meta["s5"]) == (ETA, S3, S5), "grid/params mismatch"
    b = assemble_b_2d(grid, MHEAD, MHEAD, MHEAD, P)
    print(f"[CQ] assembled head b_m (m <= {MHEAD})  [{time.time()-t0:.0f}s]", flush=True)

    b1 = b[1]
    head = arb(0)
    for m in range(3, MHEAD + 1, 2):
        head = head + abs(b[m])
    tail_factor = odd_power_sum_tail(MHEAD, 6).sqrt()
    T0 = B3u * tail_factor
    DeltaH = head + T0

    g = arb(GAMMA)
    lhs = g + DeltaH
    margin = b1 - lhs                              # must be certifiably > 0
    ok = bool(margin > 0)                          # arb one-sided comparison
    Mgamma = arb((lhs / b1).upper())               # M(gamma) <= (gamma+Delta_H)/b1
    kg = arb.pi() / (arb(2) * g)
    kg_up = arb(kg.upper())
    rs = rho_star(); kriv = kg_krivine()
    imp = kriv - kg
    g_gt_rs = bool(g > rs)

    print(f"\n[CQ] b_1                >= {arb(b1.lower()).str(15)}", flush=True)
    print(f"[CQ] head sum (3..{MHEAD})  <= {arb(head.upper()).str(10)}", flush=True)
    print(f"[CQ] tail (Lemma, m>{MHEAD}) <= {arb(T0.upper()).str(10)}", flush=True)
    print(f"[CQ] Delta_H            <= {arb(DeltaH.upper()).str(10)}", flush=True)
    print(f"[CQ] gamma + Delta_H     = {lhs.str(15)}", flush=True)
    print(f"[CQ] margin b1-(g+DH)    = {margin.str(8)}   > 0: {ok}", flush=True)
    print(f"[CQ] M(gamma)           <= {Mgamma.str(10)}   < 1: {bool(Mgamma < 1)}", flush=True)
    print(f"[CQ] gamma > rho_*       : {g_gt_rs}   (rho_* = {rs.str(12)})", flush=True)

    # report-only: the largest 9-digit gamma these inputs would certify
    gmax_f = arb(( (b1 - DeltaH) ).lower())
    import math
    gmax9 = math.floor(float(gmax_f.str(20, radius=False)) * 1e9 - 1) / 1e9
    print(f"[CQ] (report) max 9-digit gamma certifiable = {gmax9:.9f} "
          f"-> K_G <= {math.pi/(2*gmax9):.10f}", flush=True)

    if not (ok and g_gt_rs):
        print("[CQ] CERTIFICATE FAILED", flush=True)
        sys.exit(1)

    print(f"\n[CQ] K_G <= pi/(2 gamma) <= {kg_up.str(17)}", flush=True)
    print(f"[CQ] Krivine             = {kriv.str(17)}", flush=True)
    print(f"[CQ] improvement        >= {arb(imp.lower()).str(8)}", flush=True)
    print(f"[CQ] CUBIC-QUINTIC CERTIFIED: K_G <= {kg_up.str(17)}", flush=True)

    out = {
        "scheme": "cubic-quintic limiting Krivine scheme (D={3,5})",
        "parameters": {"eta": ETA, "s3": S3, "s5": S5,
                       "note": "exact decimals; f=sgn(w+theta He3(x)), g=sgn(w-theta He3(x)), "
                               "theta=eta/sqrt(V), rho(t)=(t-s3^2 t^3+s5^2 t^5)/V, V=1+s3^2+s5^2"},
        "criterion": "gamma + Delta_H < b_1  (single inequality; Prop. near-linearity)",
        "gamma": GAMMA,
        "head_cutoff_N": MHEAD,
        "prec_bits": 256,
        "b1": ser(b1),
        "b_head": {str(m): ser(b[m]) for m in range(3, MHEAD + 1, 2)},
        "head_abs_sum_upper": str(arb(head.upper()).str(25)),
        "B3_upper": str(B3u.str(25)),
        "tail_upper": str(arb(T0.upper()).str(25)),
        "DeltaH_upper": str(arb(DeltaH.upper()).str(25)),
        "margin_lower": str(arb(margin.lower()).str(25)),
        "M_gamma_upper": str(Mgamma.str(25)),
        "gamma_gt_rho_star": g_gt_rs,
        "passes": ok,
        "KG_upper": str(kg_up.str(30)),
        "KG_krivine": str(kriv.str(30)),
        "improvement_lower": str(arb(imp.lower()).str(25)),
        "d3h_provenance": {k: d3h[k] for k in
                           ("M_panels_on_0_pi", "K_bulk", "K_edge", "prec_bits", "avg_S_upper")},
        "seconds": round(time.time() - t0, 1),
    }
    (HERE / "certificate.json").write_text(json.dumps(out, indent=2))
    print(f"[CQ] wrote certificate.json  [{time.time()-t0:.0f}s]", flush=True)

if __name__ == "__main__":
    main()
