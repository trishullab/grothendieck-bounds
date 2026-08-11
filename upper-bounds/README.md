# Upper bounds on $K_G$

Self-contained, machine-checked certificates for explicit rounding schemes that
beat Krivine's bound on the real Grothendieck constant

$$
K_G \;<\; \frac{\pi}{2\rho_*} \;=\; 1.78221397819137\ldots,
\qquad \rho_* = \log(1+\sqrt2).
$$

Every inequality is verified in **Arb** ball arithmetic (`python-flint`): each
computed quantity is an interval $[\text{mid}\pm\text{rad}]$ with a rigorous
outward-rounded radius, an inequality counts as **certified** only when the whole
interval lies on the claimed side, and there are no floating-point casts in any
trusted path.  Each theorem lives in its own folder and is reproduced by one
command.

## Theorems

| folder | scheme | $K_G \le$ | improvement over Krivine |
|---|---|---|---|
| [`theorem-cubic-quintic/`](theorem-cubic-quintic/) | cubic–quintic limiting scheme: $f,g=\operatorname{sgn}(w\pm\vartheta\,\mathrm{He}_3(x))$ with correlation maps $\rho(t)=(t-s_3^2t^3+s_5^2t^5)/V$ and $t$ | `1.7818666069360661` | $\ge 3.4737\times10^{-4}$ |
| shallow $\mathrm{He}_{3,5,7,9}$ threshold scheme | half-Gaussian-amplitude bivariate Taylor–Peano wrapper certificate | `1.7813319810625639` | (to be populated) |

## Reproduce a theorem

```bash
cd theorem-cubic-quintic
./run.sh            # full chain (heavy ||D^3 H|| stage + criterion + independent check)
```

Each folder's `README.md` states its runtimes and per-stage commands; `run.sh`
logs every stage under `logs/`, greps the certified verdict lines, and exits 0
iff everything is certified.

## The mechanism (one paragraph)

For a limiting scheme with correlation function
$H(t)=b_1t+\sum_{m\ge3\ \mathrm{odd}}b_mt^m$ and inverse majorant
$\mathcal M(r)=\sum_n|a_n|r^n$ (where $H^{-1}(z)=\sum a_nz^n$), the certificate
is the **single inequality** $\gamma+\Delta_H<b_1$ with
$\Delta_H=\sum_{m\ge3}|b_m|$: it implies
$\mathcal M(\gamma)\le(\gamma+\Delta_H)/b_1<1$, hence $K_G\le\pi/(2\gamma)$ via
the finite-dimensional transfer theorem and Krivine preprocessing.  $\Delta_H$
splits into a certified coefficient head (from the scheme's certified $A$-grid)
plus the third-order tail lemma
$\sum_{m>N}|b_m|\le\lVert D^3H\rVert_{L^2(\mathbb T)}(\sum_{m>N,\ \mathrm{odd}}m^{-6})^{1/2}$,
whose input $\lVert D^3H\rVert$ is certified by a combined-kernel trace average
(`gkcore.crossmoment`).

## Layout

| path | role |
|---|---|
| `theorem-*/` | one self-contained certified theorem each (`scheme.json`, grid atom, `certify*.py`, `check.py`, `run.sh`, `README.md`, certificate JSONs, `logs/`) |
| `gkcore/` | the scheme engine: exact-acb kernel (`phi3`), certified base moments (`rig_moment`), combined-kernel norms (`crossmoment`), $b$-series assembly (`bseries2d`), tail lemma (`sobolev_tail`) |
| `kg_certificate/` | audited certified-arithmetic core (orthonormal Hermite, certified Gauss–Legendre, Arb helpers) — vendored unmodified from `trishullab/grothendieck-rounding-repo` @ `d446d7c` |
| `gaussianized-chaos/` | development archive of the cubic–quintic certification (earlier Minkowski-split routes, scratch, run logs); **superseded by `theorem-cubic-quintic/` for the certified path** |

## Adding a higher-degree theorem

The general scheme family takes $D\subseteq\{3,5,7,\ldots\}$ with weights
$(s_d)_{d\in D}$, $\sigma_d=(-1)^{(d-1)/2}$, and
$\rho_D(t)=(t+\sum_D\sigma_ds_d^2t^d)/V_D$; the partitions keep the single
$\mathrm{He}_3$ threshold.  To certify e.g. $D=\{3,5,7\}$: create
`theorem-cubic-quintic-septic/` with its `scheme.json`, generalize
`gkcore/params.py` (weights) and the $\rho$ dictionary in `gkcore/phi3.py` (one
line: `{1:..., 3:..., 5:..., 7:...}` — the coefficient recursion, moment
reduction, and combined-kernel machinery are already degree-agnostic), rebuild
the grid atom, and re-run the same three-stage chain.  The single-criterion
structure and the $\lVert D^3H\rVert$ pipeline carry over unchanged.

## Trust boundary

Each theorem's `check.py` re-derives the criterion from the enclosures stored in
`certificate.json` alone, with independent (cruder) tail arithmetic: the trust
boundary is exactly (I1) the stored coefficient enclosures and (I2) the stored
$\lVert D^3H\rVert$ bound, both produced from the exact decimal scheme
parameters by the drivers in the same folder.
