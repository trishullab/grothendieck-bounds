"""Independent re-check of the cubic-quintic certificate from certificate.json ALONE.

Trusts nothing about how certificate.json was produced except the stored coefficient
enclosures (the trust boundary, as in the reference repository):
  (I1) the per-coefficient enclosures b_m (3 <= m <= 251 odd) and b_1 are correct;
  (I2) B3_upper is a correct upper bound on ||D^3 H||_{L2(T)}.
Everything downstream is re-derived here with independent arithmetic:
  - head sum re-accumulated from the stored per-m enclosures (outward);
  - coefficient tail re-bounded with the CRUDE integral estimate
        sum_{m>N odd} m^-6 <= 1/(10 N^5)
    (independent of gkcore.sobolev_tail's sharper finite-sum enclosure);
  - the single criterion gamma + Delta_H < b_1, M(gamma) < 1, gamma > rho_*,
    and K_G <= pi/(2 gamma) are re-verified in Arb.

Usage:  $FLINT check.py          (seconds)
"""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from flint import arb, ctx


def deser(d):
    e = arb(10) ** int(d["e"])
    return arb(arb(d["m"]) * e, arb(d["r"]) * e)


def main():
    ctx.prec = 256
    cert = json.loads((HERE / "certificate.json").read_text())
    N = int(cert["head_cutoff_N"])
    g = arb(cert["gamma"])
    b1 = deser(cert["b1"])
    fails = []

    # head sum from stored per-m enclosures
    head = arb(0)
    ms = sorted(int(m) for m in cert["b_head"])
    assert ms == list(range(3, N + 1, 2)), "head coefficient set incomplete"
    for m in ms:
        head = head + abs(deser(cert["b_head"][str(m)]))
    head = arb(head.upper())

    # tail via the crude integral bound (independent arithmetic)
    B3 = arb(cert["B3_upper"])
    tail = arb((B3 * (arb(1) / (arb(10) * arb(N) ** 5)).sqrt()).upper())

    DeltaH = head + tail
    margin = b1 - g - DeltaH
    if not (margin > 0):
        fails.append(f"criterion gamma+Delta_H<b1 NOT certified (margin {margin.str(6)})")
    Mg = (g + DeltaH) / b1
    if not (arb(Mg.upper()) < 1):
        fails.append("M(gamma) < 1 not certified")
    rho_star = (arb(1) + arb(2).sqrt()).log()
    if not (g > rho_star):
        fails.append("gamma > rho_* not certified")
    kg = arb.pi() / (arb(2) * g)
    claimed = arb(cert["KG_upper"])
    if not (arb(kg.upper()) <= arb(claimed.upper())):
        fails.append("claimed KG_upper is smaller than pi/(2 gamma)")
    if not bool(cert["passes"]):
        fails.append("certificate.json does not claim passes=true")

    print(f"[CHECK] head({3}..{N})   <= {head.str(10)}   (stored: {cert['head_abs_sum_upper']})")
    print(f"[CHECK] tail crude       <= {tail.str(10)}   (stored sharper: {cert['tail_upper']})")
    print(f"[CHECK] Delta_H          <= {DeltaH.upper().str(10)}")
    print(f"[CHECK] margin           >= {arb(margin.lower()).str(8)}")
    print(f"[CHECK] M(gamma)         <= {arb(Mg.upper()).str(10)}")
    print(f"[CHECK] K_G              <= {arb(kg.upper()).str(17)}")
    if fails:
        for f in fails:
            print(f"[CHECK] FAIL: {f}")
        sys.exit(1)
    print("[CHECK] INDEPENDENT RE-CHECK PASSED: K_G <= " + cert["KG_upper"])


if __name__ == "__main__":
    main()
