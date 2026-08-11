# Theorem (cubic–quintic upper bound)

$$
K_G \;\le\; \frac{\pi}{2\gamma} \;\le\; 1.7818666069360661,
\qquad \gamma = 0.881545409 \;>\; \rho_* = \log(1+\sqrt2),
$$

an improvement over Krivine's bound of at least $3.4737\times10^{-4}$.

## The scheme

The two-dimensional limiting Krivine scheme $\mathcal S=(f,g,\rho_1,\rho_2)$ with

$$
f(w,x)=\operatorname{sgn}\!\big(w+\vartheta\,\mathrm{He}_3(x)\big),\qquad
g(w,x)=\operatorname{sgn}\!\big(w-\vartheta\,\mathrm{He}_3(x)\big),
$$

$$
\rho_1(t)=\rho(t)=\frac{t-s_3^2t^3+s_5^2t^5}{V},\qquad \rho_2(t)=t,
\qquad V=1+s_3^2+s_5^2,\quad \vartheta=\frac{\eta}{\sqrt V},
$$

| parameter | exact value |
|---|---|
| $\eta$ | `0.136419125` |
| $s_3$ | `0.34101124` |
| $s_5$ | `0.05276111` |

(exact decimals — the certificate is rigorous for these exact rationals; see
`scheme.json`, the machine-readable source of truth for the scheme).  Its
correlation function is
$H(t)=\tfrac\pi2\,\mathbb E[fg]=\tfrac\pi2\sum_{a,b}A_{a,b}^2\,\rho(t)^a(-t)^b$
with $A_{a,b}=\mathbb E_X[H_b(X)\,q_a(\vartheta\,\mathrm{He}_3(X))]$.

## The certificate (single criterion)

Write $H(t)=b_1t+\sum_{m\ge3\ \mathrm{odd}}b_mt^m$ and
$\Delta_H=\sum_{m\ge3\ \mathrm{odd}}|b_m|$.  By the paper's Proposition
(*inverse certificate from near-linearity*), the single inequality

$$
\gamma+\Delta_H \;<\; b_1
$$

implies $\mathcal M(\gamma)\le(\gamma+\Delta_H)/b_1<1$ for the inverse majorant,
and hence $K_G\le\pi/(2\gamma)$ via the finite-dimensional transfer theorem and
Krivine preprocessing.  $\Delta_H$ is certified as

- **head** $\sum_{3\le m\le251}|b_m|$: from the certified $A$-grid atom
  `grid_M251.json` (regenerable by `rebuild_grid.py`);
- **tail** $\sum_{m>251}|b_m|\le\lVert D^3H\rVert_{L^2(\mathbb T)}\cdot
  \big(\sum_{m>251\ \mathrm{odd}}m^{-6}\big)^{1/2}$ (paper Lemma, third-order
  coefficient tail), with $\lVert D^3H\rVert$ certified by `certify_d3h.py`.

**The $\lVert D^3H\rVert$ certificate** uses the combined kernel: with
$D^3H(t)=T_{-t}[\Phi_3(t)]$ and the pointwise trace inequality
$|D^3H(e^{i\theta})|^2\le\tfrac{\pi^2}6\,S(\theta)$,
$S=\lVert\Phi_3\rVert^2_{L^2(\gamma_2)}+4\lVert\partial_x\partial_y\Phi_3\rVert^2$,

$$
\lVert D^3H\rVert^2_{L^2(\mathbb T)}\;\le\;\frac{\pi^2}{6}\cdot\frac1\pi\int_0^\pi S(\theta)\,d\theta
$$

($S(-\theta)=S(\theta)$ because every construction coefficient is real).  The
average is a composite 4-point Gauss–Legendre sum of rigorous **point** values of
$S$ — `gkcore.crossmoment.CrossS`: exact-acb kernel, `acb.integral` base moments
with explicit exterior-tail balls, k-series with Chernoff tail — plus the
classical Gauss remainder $C_4\Delta^9\sup|S^{(8)}|$ per panel, with $\sup|S^{(8)}|$
bounded cancellation-free via $\theta$-jets and $L(0.49)$ tables (valid since
$\mu(\theta)=A-|B|\ge0.49$, certified over the whole circle).  Forming the sum
$\Phi_3=\sum_{p,a}c_{p,a}(t)G_{p,a}$ *before* the norm is essential: per-term
Minkowski splits have an analytic floor $\lVert D^3H\rVert\lesssim54.5$, while the
combined kernel certifies $\lVert D^3H\rVert\le14.4$ (numerically
$\lVert D^3H\rVert\approx0.88$ — the paper's criterion only needs $<36$).

## Reproduce

```bash
./run.sh                       # everything: ~17 minutes on ~50 cores; exit 0 <=> certified
SKIP_D3H=1 ./run.sh            # reuse d3h_certificate.json (fast stages only, ~1 min)
```

or stage by stage:

```bash
$FLINT certify_d3h.py 1024 110 200 256 52  # ||D^3 H|| certificate  (~15 min, 52 workers)
$FLINT certify.py                          # criterion -> certificate.json  (~1 min)
$FLINT check.py                            # independent re-check   (seconds)
$FLINT rebuild_grid.py                     # optional: regenerate grid_M251.json (~5 min)
```

Every stage prints progress and logs to `logs/`; all certificates are
deterministic.

## Files

| file | role |
|---|---|
| `scheme.json` | machine-readable scheme + parameters (source of truth) |
| `grid_M251.json` | certified $A_{a,b}$-grid atom (the head's coefficient data) |
| `certify_d3h.py` | heavy stage: certified $\lVert D^3H\rVert_{L^2(\mathbb T)}$ → `d3h_certificate.json` |
| `certify.py` | the single-criterion certificate → `certificate.json` |
| `check.py` | independent re-check from `certificate.json` alone |
| `rebuild_grid.py` | regenerate/verify the $A$-grid atom |
| `run.sh` | one-command driver (logs, verdict greps, exit status) |

## Trust boundary

`check.py` reduces trust to two inputs: (I1) the stored coefficient enclosures
$b_1$, $b_m$ ($3\le m\le251$) are correct Arb balls, and (I2) `B3_upper` bounds
$\lVert D^3H\rVert_{L^2(\mathbb T)}$.  Both are produced by `certify.py` /
`certify_d3h.py` from the exact decimal parameters with no floating-point casts
in any trusted path; `check.py` re-derives the criterion with independent
arithmetic (crude integral tail bound instead of the sharper finite sum).
