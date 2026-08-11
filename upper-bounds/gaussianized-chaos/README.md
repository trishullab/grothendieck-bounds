# Gaussianized 3/5 Krivine certificate (development archive)

> **Superseded for the certified path:** the paper-facing certificate of this
> scheme (the *cubic–quintic* scheme) now lives in
> [`../theorem-cubic-quintic/`](../theorem-cubic-quintic/), using the single
> near-linearity criterion and a combined-kernel $\lVert D^3H\rVert$ certificate
> (the per-term Minkowski split used below has an analytic floor $B_3\sim54.5$;
> the combined kernel certifies $\le14.4$).  This folder is kept as the
> development history: the earlier certificate chains, the Minkowski-split rigorous
> drivers, scratch work, and original run logs.  The shared engine moved to
> `../gkcore/` and `../kg_certificate/`.

Certified Arb (python-flint) verification of the asymptotic Gaussianized third/
fifth-chaos Krivine scheme for the Grothendieck constant:

```
K_G  <=  pi/(2 gamma)  =  1.78186660693607...     gamma = 0.881545409
     <   pi/(2 rho_*)  =  1.78221397819137...     rho_* = log(1+sqrt2)
improvement over Krivine  >=  3.4737e-4.
```

**NO TRUST: fully rigorous in Arb, nothing trusted under the bound.** Every `N(theta)`
is a *certified* enclosure via `acb.integral` (base moments `I_{eps,q}(A)` of the
super-Gaussian integrand on the real axis — Arb's adaptive integrator; the off-axis
blow-up is far-field and never reached), normal-form `x^3=sqrt6 h+3x` reduction, and a
k-series + Chernoff tail. `B_3 <= 54.4641` is *proved*: `B_3 <= (pi/sqrt6) sqrt(S_bar)`,
`S_bar <= 1803.317` = composite 4-point Gauss-Legendre theta-average of those certified
`N` values **plus** a rigorous, cancellation-free theta-quadrature remainder.  The
remainder bounds `D_{8,j}=sup_theta|g^{(8)}|` panelwise by `V_a(theta) <= |d|^-1
(sum_mu |p_{a,mu}| sqrt(L_X L_Y))^2` (AM-GM `2BUV<=(A-|B|)(U^2+V^2)`, `mu=A-|B|>=1/2`
verified; `L_X(0.49)` precomputed, `|p_{a,mu}|` from interval-theta jets) -- no trusted
(x,y) GL anywhere, immune to the 0,pi cancellation.  Certificate:
`certified/certificate_nofloat.json` (`certify_b3_nofloat.py`, M=2048, mu>=0.49 verified).

(History: an earlier prec-110 run used the trusted 144-node GL `point_N`, whose
near-theta=0/pi intervals are wide [~50]; `.upper()` inflated it to a *valid but loose*
`B_3 <= 57.386`, `K_G <= 1.78186846`. The rigorous `acb.integral` N is correct and
tighter. A still-earlier `K_G <= 1.7818472936` was *conditional* on `B_3 <= 24`.)

Source note: `assets/pdf_text/gaussianized_chaos_krivine_note.tex` in the research
repository (`trishullab/grothendieck`).

## The exact 2D reduction

Combining the linear Gaussian coordinate `Z + s3 G3 + s5 G5` into a single Gaussian
`W` (variance `V = 1+s3^2+s5^2`) collapses the limiting rounding function to a
function of **two** independent Gaussians, `f = sgn(W + alphaW H_3(X))`,
`alphaW = eta/sqrt(V)`.  The arcsine-normalised correlation is then

```
H(t) = (pi/2) sum_{a,b>=0} A_{a,b}^2 rho(t)^a (-t)^b,
A_{a,b} = E_X[ H_b(X) q_a(alphaW H_3(X)) ],   rho(t) = (t - s3^2 t^3 + s5^2 t^5)/V,
```

with `q_a(u) = E_R[sgn(u+R) H_a(R)]` (closed form), `A_{a,b}=0` unless `a+b` odd,
and `sum A_{a,b}^2 = 1`.  Verified against the 4D `C_{a,b,k}` formula to 18 digits
and against the paper's coefficient table.

## The certificate (two stages)

**Wiener contraction (paper Thm 6.2).** Write `H(t)=b1 t + E(t)`,
`eta0 = sum_{m>=3}|b_m|`, `eta1 = sum_{m>=3} m|b_m|`. If `gamma+eta0 < b1` and
`eta1 < b1` then `sum_n |a_n| gamma^n < 1`, hence `K_G <= pi/(2 gamma)`.

**Scalar-Sobolev tail (the key idea).** The coefficient tail must be bounded on the
*already-cancelled* scalar series — a naive positive Hermite tail overshoots by ~7
orders. Let `B_3^2 = sum_{m odd} m^6 |b_m|^2 = (1/2pi) int |D^3 H(e^{i th})|^2 dth`
(`D = t d/dt`). Cauchy-Schwarz gives, for an odd cutoff `N`,

```
sum_{m>N} |b_m|   <= B_3 ( sum_{m>N, odd} m^-6 )^{1/2},
sum_{m>N} m|b_m|  <= B_3 ( sum_{m>N, odd} m^-4 )^{1/2}.
```

## Status (at the time of archiving)

- **Reduction to one scalar inequality — DONE, fully rigorous in Arb.** The head `b_m`
  (m<=251) is certified; `eta0`, `eta1` head sums match the paper exactly; the
  Sobolev-CS tail and Wiener contraction are certified Arb inequalities. With the
  hypothesis `B_3 <= 24` the chain gives `K_G <= 1.7818472936`. `certify.py` writes
  `certificate.json`; `check.py` re-derives it independently. (`B_4 <= 20` via the
  m^8 norm gives the slightly sharper `K_G <= 1.78183217`; both are in `certify.py`.)

- **`B_3 <= 24` reduced to a finite, cancellation-preserving inequality.** Rigorously,
  `B_3 <= (pi/sqrt6) sqrt( sup_{|t|=1} S(t) )`, where (`lambda = -t`,
  `Phi_0 = K_{rho(t)}(alpha h(x), alpha h(y))`, `Phi_{k+1} = D_t Phi_k + lambda d_x d_y Phi_k`)

  ```
  D^3 H(t) = T_{-t}[Phi_3(t)],   S(t) = ||Phi_3(t)||^2_{L2(g2)} + 4||d_x d_y Phi_3(t)||^2.
  ```

  The **combined kernel** `Phi_3 = (D_t + lambda d_x d_y)^3 Psi_{rho(t)}` is essential:
  bounding the chain-rule terms `C_{p,q}` separately loses the reservoir/X cancellation
  and overshoots into the hundreds. `Phi_3` is a sum of 9 terms `c_{p,a}(t) G_{p,a}`,
  `(p,a) in {(1,0),(2,0),(3,0),(0,1),(0,2),(0,3),(1,1),(1,2),(2,1)}`, all explicit
  bivariate-Gaussian-density derivatives composed with `alpha h(x)`. On `|t|=1`,
  `|1-rho^2| >= 0.3724` and `lambda_min >= 1/2`, so the integrand decays super-Gaussian.

  **`sup_{|t|=1} S(t) = 313.978 < 350` is numerically confirmed** (11% margin) via the
  combined kernel (`scratch/price_phi3.py`), giving `B_3 <= 22.726 < 24`. The Arb
  evaluation machinery for `S(t)` (acb-lambdified `Phi_3`, exact constants) is in
  `scratch/rigorous_b3.py`. The rigorous interval proof of `sup_t S(t) < 350` was
  never run in this folder; the combined-kernel idea instead became the certified
  `||D^3 H||` pipeline in [`../theorem-cubic-quintic/`](../theorem-cubic-quintic/),
  which closes this scheme fully rigorously.

## Reproduce

Everything runs from **this** directory. Set `FLINT` to a Python >= 3.11 with
[`python-flint`](https://pypi.org/project/python-flint/) (FLINT 3.x / Arb); the
numpy reference checkers in `user_provided/` and `reservoir_sobolev_B3_checker.py`
additionally want numpy + scipy.

```bash
python3.11 -m venv venv && venv/bin/pip install python-flint
export FLINT=$PWD/venv/bin/python
```

The headline (nothing-trusted) certificate, `K_G <= 1.78186660693607`
(arguments are `M_panels Kbulk prec workers`; ~59 min on 96 cores):

```bash
$FLINT certified/certify_b3_nofloat.py 2048 110 200 96   # -> certified/certificate_nofloat.json
```

> **`Kbulk` gotcha.** The script hardcodes `K = 200` within distance `0.55` of
> `theta = 0, pi` (where `q -> 1` makes the Chernoff k-series tail slow) and uses
> `Kbulk` elsewhere. `Kbulk = 110` is the validated value. Too small a `Kbulk`
> inflates `N` near `0, pi` and the certificate fails — `Kbulk = 40` gives
> `S_bar = 7.4e7`. Note also that `acb.integral` radii diverge for `q > ~230` at
> `prec = 200`, so keep `prec >= 256` if you raise `K` past 200.

The archived `B_3 <= 24` chain (superseded by `../theorem-cubic-quintic/`) and its
independent re-derivation (fast; reads the cached A-grid, no new quadrature):

```bash
$FLINT certified/build_head.py 251 256 110   # build + cache the A-grid (~5 min)
$FLINT certified/certify.py                  # -> certified/certificate.json
$FLINT certified/check.py                    # independent re-derivation of the same chain
$FLINT scratch/price_phi3.py                 # numeric sup S = 314 < 350  (=> B_3 <= 22.7)
```

`run_final.sh` drives the earlier composite-GL D8 pipeline
(`d8_uniform.py` + `certify_b3_final.py` -> `certificate_final.json`).

## Certificates in this directory

| file | driver | rigor | `K_G <=` |
|---|---|---|---|
| `certified/certificate_nofloat.json` | `certify_b3_nofloat.py 2048 40 200 88` | **no-trust**: rigorous `acb.integral` `N` + cancellation-free panelwise `D_8` | `1.78186660693606609...` (`B_3 <= 54.4641`) |
| `certified/certificate_zerotrust.json` | `certify_b3_zerotrust.py` | zero-trust `N` via `acb.integral`, `M=64` | `1.78186660693606609...` (`B_3 <= 54.4639`) |
| `certified/certificate_final.json` | `run_final.sh` (`certify_b3_final.py`) | valid but loose: trusted 144-node GL `point_N`, inflated by `.upper()` | `1.78186846046892052...` (`B_3 <= 57.3864`) |
| `certified/certificate.json` | `certify.py` | historical: assumed `B_3 <= 24` (numerically 22.726); superseded by `../theorem-cubic-quintic/` | `1.78184729363613069...` |

Krivine's constant is `pi/(2 rho_*) = 1.78221397819136911...`; the certified
improvement of the no-trust bound is `>= 3.47371255e-4`.

## Layout

| path | role |
|---|---|
| `gkcore/` | Arb engine: `params`, `hermite`/`ab` (A_{a,b}), `bseries2d` (b_m), `sobolev_tail`, `wiener`, `grid` (parallel A-grid), `dak`/`cabk` (4D cross-check), `b3moment`/`rig_moment`/`gderiv`/`d8`/`phi3` (the rigorous `B_3` machinery) |
| `certified/` | drivers + certificate JSONs: `build_head.py`, `certify.py`, `check.py`, `certify_b3_{nofloat,zerotrust,final,moment,tail}.py`, `d8_uniform.py`, `scheme.json` |
| `vendor/kg_certificate/` | vendored audited core (orthonormal Hermite, `q_k` closed form, Gaussian pdf/erf, certified Gauss-Legendre) — see *Provenance* |
| `results/` | cached certified A-grids `grid_M201.json`, `grid_M251.json`, and `d8_uniform.json` |
| `logs/` | logs of the completed runs that produced the certificate JSONs |
| `scratch/` | exploratory scripts (kept for context; **not** part of the certified path) |
| `user_provided/` | numpy reference checker (reproduces the paper) |
| `NOTES.md` | derivations (2D reduction, rotation, tail strategy) |

## Provenance

These files were moved verbatim from `gaussianized_krivine/` in the research repository
(`trishullab/grothendieck`). No formula, constant, precision, or quadrature parameter was
changed. The only edits were portability fixes: the `sys.path` inserts now point at
`vendor/` instead of a sibling `grothendieck-rounding/` checkout, `run_final.sh` no longer
hardcodes an absolute path, and this README's *Reproduce* and *Layout* sections were
rewritten for the new location.

`vendor/kg_certificate/` is an unmodified copy of `kg_certificate/` from
`trishullab/grothendieck-rounding-repo` at commit `d446d7c`, vendored so that this
directory is self-contained. It is a dependency of `gkcore`, not part of this
construction.
