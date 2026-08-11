"""Uniform composite-GL remainder coefficient  D8_{pa,extra} = sup_theta |g^{(8)}(theta)|,
g = |c_pa|^2 N, using the ACTUAL 8th derivative (cancellation-preserving) via g_jet:
    g^{(n)}(theta) = n! * sum_{a=0}^n <d_theta^a Gtilde, d_theta^{n-a} Gtilde>   (signed sum).
This is many orders below the Cauchy-Schwarz bound sqrt(V_0 V_8); the V_n route loses
the phase cancellation in the cross inner products and is hopeless (~1e42).

sup_theta is bounded from a uniform circle grid (delta = 2pi/Gtheta) by the Lipschitz
envelope on the ACTUAL derivatives (moderate rate ~ a few near the peaks at theta=0,pi):
   sup|g^{(8)}| <= max_i|g^{(8)}(t_i)| + (delta/2) sup|g^{(9)}|,
   sup|g^{(9)}| <= max_i|g^{(9)}(t_i)| + (delta/2) sup|g^{(10)}|,
   sup|g^{(10)}| <= max_i|g^{(10)}(t_i)| * 4   (generous cap; feeds only a tiny correction).

Writes results/d8_uniform.json.  Usage: python d8_uniform.py [Gtheta] [prec] [workers]
"""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # gaussianized-chaos/ (data)
TOP = ROOT.parents[0]                                # upper-bounds/ (gkcore, kg_certificate)
sys.path.insert(0, str(TOP))
from math import factorial
from concurrent.futures import ProcessPoolExecutor
from flint import arb, ctx as fctx
from gkcore.gderiv import GDeriv

GTHETA = int(sys.argv[1]) if len(sys.argv) > 1 else 64
PREC = int(sys.argv[2]) if len(sys.argv) > 2 else 130
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 88
NJET = 10   # need g^{(8)}, g^{(9)}, g^{(10)}

PAS = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)]
TERMS = [(pa, ex) for pa in PAS for ex in (0, 1)]
_GD = None

def _init():
    global _GD
    fctx.prec = PREC
    _GD = GDeriv(L=6, n_gl=18, n_pan=8, prec=PREC)

def _task(arg):
    """|g^{(8)}|,|g^{(9)}|,|g^{(10)}| (upper bounds) at one (pa,extra,theta_i)."""
    (pa, ex, i) = arg
    theta = arb(2) * arb.pi() * arb(i) / arb(GTHETA)
    hd = _GD.high_derivs(pa, ex, theta, (8, 9, 10), Kbase=40)
    d8 = (arb(factorial(8)) * abs(hd[8])).upper()
    d9 = (arb(factorial(9)) * abs(hd[9])).upper()
    d10 = (arb(factorial(10)) * abs(hd[10])).upper()
    return (pa, ex, i, d8.str(30, radius=False), d9.str(30, radius=False),
            d10.str(30, radius=False))

def main():
    fctx.prec = PREC
    t0 = time.time()
    tasks = [(pa, ex, i) for (pa, ex) in TERMS for i in range(GTHETA)]
    samp = {(pa, ex): {8: [arb(0)] * GTHETA, 9: [arb(0)] * GTHETA, 10: [arb(0)] * GTHETA}
            for (pa, ex) in TERMS}
    done = 0; tot = len(tasks)
    print(f"D8 grid: {tot} tasks (Gtheta={GTHETA}, {len(TERMS)} terms), workers={WORKERS}", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as ex:
        for (pa, exq, i, s8, s9, s10) in ex.map(_task, tasks, chunksize=1):
            samp[(pa, exq)][8][i] = arb(s8)
            samp[(pa, exq)][9][i] = arb(s9)
            samp[(pa, exq)][10][i] = arb(s10)
            done += 1
            if done % 16 == 0 or done == tot:
                print(f"  {done}/{tot}  [{time.time()-t0:.0f}s]", flush=True)
    delta = arb(2) * arb.pi() / arb(GTHETA)
    out = {}
    print("\n(p,a),ex   D8 = sup|g^(8)|        max|g^(8)|   max|g^(9)|   max|g^(10)|", flush=True)
    for (pa, exq) in TERMS:
        mx = {n: arb(0) for n in (8, 9, 10)}
        for n in (8, 9, 10):
            for i in range(GTHETA):
                v = samp[(pa, exq)][n][i]
                if v > mx[n]: mx[n] = v
        sup10 = mx[10] * arb(4)
        sup9 = mx[9] + (delta / arb(2)) * sup10
        sup8 = mx[8] + (delta / arb(2)) * sup9
        D8u = sup8.upper()
        out[f"{pa},{exq}"] = D8u.str(30, radius=False)
        print(f"  {pa},{exq}:  {D8u.str(8):>14}   {mx[8].str(6)} {mx[9].str(6)} {mx[10].str(6)}",
              flush=True)
    res = ROOT / "results" / "d8_uniform.json"
    res.write_text(json.dumps({"Gtheta": GTHETA, "prec": PREC, "method": "actual g^(8) via g_jet",
                               "D8": out}, indent=2))
    print(f"\n  wrote {res}  [{time.time()-t0:.0f}s]", flush=True)

if __name__ == "__main__":
    main()
