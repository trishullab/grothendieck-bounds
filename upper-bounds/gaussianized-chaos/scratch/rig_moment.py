"""Rigorous (Arb) N(r) for one term via 1D-moment factorization + certified GL nodes.
Goal: confirm the result is TIGHT (small interval width) and matches ~141.
"""
import sys, math, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parents[0]))
from collections import defaultdict
from flint import arb, acb, ctx
from gkcore.phi3 import Phi3
from kg_certificate.bseries.gauss_legendre import certify_gl_nodes_weights, certified_scale_gl_to_interval
ctx.prec = 140
F = Phi3()
alpha = acb(F.alpha); sqrt6 = arb(6).sqrt()
pa = (0, 3); extra = 1; p, a = pa; aa = a + extra
DTH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
th = arb("0.489") + arb(0, DTH / 2); tc = acb(th.cos(), th.sin())
print(f"theta arc half-width = {DTH/2}")
r = F.rho_of(tc); d = acb(1) - r * r
A = (acb(1) / d).real            # Re(1/d)
B = (r / d).real                 # Re(r/d)
KMAX = 36

# --- W-mode decomposition: cmap[(xmode=(i,up), ymode=(j,vp))] = coeff(r,d) ---
cmap = defaultdict(lambda: acb(0))
ij_list = ([(i, j) for i in range(1, aa+1) for j in range(1, aa+1)] if p == 0
           else [(i, j) for i in range(aa+1) for j in range(aa+1)])
for (i, j) in ij_list:
    pidx = (0, i-1, j-1) if p == 0 else (p-1, i, j)
    if F.B.get((aa, i)) is None or F.B.get((aa, j)) is None: continue
    for (rp, up, vp, dp), co in F.pref[pidx].items():
        cmap[((i, up), (j, vp))] += acb(co) * (r ** rp) * (d ** dp)
xmodes = sorted({xm for (xm, ym) in cmap})
print(f"#W-mode pairs={len(cmap)}  #xmodes={len(xmodes)}")

# --- certified GL nodes on [-L,L] ---
L, NG, NP = 5, 18, 8
refn, refw = certify_gl_nodes_weights(NG, prec=140)
La = arb(L); pw = (arb(2)*La)/arb(NP)
nodes = []; wts = []
for pp in range(NP):
    al = -La + arb(pp)*pw; bl = al + pw
    sn, sw = certified_scale_gl_to_interval(refn, refw, al, bl)
    nodes += sn; wts += sw
isp = arb(1)/(arb(2)*arb.pi()).sqrt()
# per-node precompute: x(acb), h, phigamma, X_p for all xmodes
def Hn(z): return (z**3 - acb(3)*z)/acb(sqrt6)
NODES = [acb(z) for z in nodes]
Hnode = [Hn(z) for z in NODES]
PG = [(-z*z/arb(2)).exp()*isp for z in nodes]
def Xeval(xm, idx):
    i, s = xm
    Bv = F._bell_eval(aa, i, NODES[idx])
    return Bv * (alpha * Hnode[idx]) ** s
Xv = {xm: [Xeval(xm, k) for k in range(len(nodes))] for xm in xmodes}
# exp(-A alpha^2 h^2) at nodes
aA = A * (alpha.real)**2
EX = [(-aA * (Hnode[k].real)**2).exp() for k in range(len(nodes))]  # h real at real node

# --- Mx(p,p',k) = sum_i w_i phigamma_i X_p X_p' h^k EX  (k=0..KMAX) ---
t0 = time.time()
n = len(nodes)
# precompute base_i = w_i phigamma_i EX_i, and h^k per node
base = [wts[i] * PG[i] * EX[i] for i in range(n)]
hpow = [[arb(1)] for _ in range(n)]
for i in range(n):
    for k in range(1, KMAX+1):
        hpow[i].append(hpow[i][-1] * Hnode[i].real)
Mx = {}
for xa in xmodes:
    for xb in xmodes:
        col = [Xv[xa][i] * Xv[xb][i] for i in range(n)]   # acb
        for k in range(KMAX+1):
            s = acb(0)
            for i in range(n):
                s = s + acb(base[i] * hpow[i][k]) * col[i]
            Mx[(xa, xb, k)] = s
# --- assemble N ---
twoBa2 = acb(2) * B * (alpha.real)**2
fact = [arb(1)]
for k in range(1, KMAX+1): fact.append(fact[-1]*arb(k))
N = acb(0)
for (xm, ym), c1 in cmap.items():
    for (xm2, ym2), c2 in cmap.items():
        cc = c1 * c2.conjugate()
        sk = acb(0)
        for k in range(KMAX+1):
            sk = sk + (twoBa2**k / acb(fact[k])) * Mx[(xm, xm2, k)] * Mx[(ym, ym2, k)]
        N = N + cc * sk
absd = (d * d.conjugate()).real.sqrt()      # |d|
Nr = N.real / absd
print(f"N (rigorous, GL+moment, KMAX={KMAX}) = {Nr.str(8)}   [{time.time()-t0:.1f}s]")
print(f"  width = {(arb(Nr.upper())-arb(Nr.lower())).str(4)}   (ref ~141)")
