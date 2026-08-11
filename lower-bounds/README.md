# Reproducibility package: the fiber-inequality certificate

This directory reproduces the one computational input of the lower-bound proof
$K_G \ge 6\pi/11$: the **fiber inequality** $(\mathrm{FQ}_1)$,

$$
V(u) \;\le\; 3\nu\,\beta(u)-\beta(u)^2
\qquad\text{for every ternary } u:\mathbb R\to\{-1,0,1\},
$$

where $\nu=\sqrt{2/\pi}$, $V(u)=\sum_{j=0}^{3}\big(\mathbb E[u(Z)\psi_j(Z)]\big)^2$ (orthonormal
Hermite coefficients of degree $\le3$), and $\beta(u)=\mathbb E\big[|Z|\,u(Z)^2\big]$. The
reduction of $(\mathrm{FQ}_1)$ to the finite checks performed here is proved in the paper's
appendix; every other step of the proof is analytic.

All checks use **Arb** ball arithmetic (`python-flint` 0.8.0): each computed quantity is an
interval $[\text{mid}\pm\text{rad}]$ with a rigorous outward-rounded radius, and an inequality
counts as **certified** only when the whole interval lies on the claimed side of $0$. All
certificates are deterministic.

## Certificate structure

The budget axis $\beta\in[0,\nu]$ is covered by two certified regimes that overlap
(paper appendix, Lemmas B.1–B.2 and Proposition B.3):

1. **High budget** $\beta\ge\beta_0=0.353345035094$: direction-free; reduces to
   $g(r)=3\nu\beta(r)-\beta(r)^2-(2\Phi(r)-1)\ge0$ for $r\ge r_1=1.081596$, certified by a
   point check plus analytic monotonicity (`highbeta_monotone.py`), with the boundary and
   splice enclosures certified by `highbeta_refine.py`
   ($\beta_0<\beta_*(c_M)=0.353346937306$, margin $+1.90\times10^{-6}$).
2. **Low budget** $\beta\le\beta_*(c_M)$: via the dual bound
   $J(c,p)=\int(|p|-c|s|)_+\,d\gamma\le d(c)=\tfrac{3\nu}{2}(\sqrt{1+c^2}-c)$ for all unit
   cubics $p$ and all $c\ge c_M=0.993405$ — certified on $c\in[c_M,12]$ by an even/odd
   Christoffel-envelope branch-and-bound (`envelope_core.py` + `envelope_band.py`, eight
   parallel sub-bands, union with no hole), and on $c\ge12$ by a moving-cutoff majorant in
   $\lambda=1/c$ with two overlapping charts (`highc_majorant.py` + `highc_certificate.py`).
   The majorant's built-in $0.03\lambda^2$ reserve pays for the remote active components (a
   cubic eventually re-crosses the threshold far out): `highc_remote_tail.py` certifies the
   localization $cs<1.5$ or $s>1.55\sqrt c$ and the far-tail allowance
   $J_{\mathrm{rem}}\le0.03/c^3$ for all $c\ge12$.

## Layout

```
lower-bounds/
├── README.md                 ← this file
├── run_all.sh                ← one-command driver; runs + verifies everything, logs to certificates/
├── scripts/
│   ├── highbeta_monotone.py  ← (i)   high-budget regime: g >= 0 on [r_1, inf)
│   ├── highbeta_refine.py    ← (ii)  splice constants: beta_0 < beta_*(c_M)
│   ├── envelope_core.py      ← (iii) medium-c dual envelope: interval mathematics
│   ├── envelope_band.py      ← (iii) medium-c band driver (c-range parametrized)
│   ├── highc_majorant.py     ← (iv)  high-c moving-cutoff majorant: interval mathematics
│   ├── highc_certificate.py  ← (iv)  high-c LOCAL + AWAY branch-and-bound driver
│   └── highc_remote_tail.py  ← (iv)  high-c localization + far-tail allowance (the reserve)
└── certificates/             ← logs of a completed run
```

## Environment

Python ≥ 3.11 with [`python-flint`](https://pypi.org/project/python-flint/) 0.8.0
(= FLINT 3.x, which includes the Arb ball-arithmetic layer):

```bash
python3.11 -m venv venv
venv/bin/pip install python-flint==0.8.0
export FLINT=$PWD/venv/bin/python
```

## Running

```bash
FLINT=/path/to/venv/bin/python ./run_all.sh
```

Runs everything (~1.5 minutes; the eight bands in parallel), verifies the certified verdict
line of each log, and exits 0 iff all checks pass. Each script's docstring states its exact
standalone command and expected margin.

## Expected results

| region | script | certifies | worst certified margin |
|---|---|---|---|
| (i) high budget | `highbeta_monotone.py` | $g(r_1)>0$, $B(r_1)>0$, $B\uparrow$ $\Rightarrow g\ge0$ on $[r_1,\infty)$ | $g(r_1)=+3.65\times10^{-4}$ |
| (ii) splice | `highbeta_refine.py` | $\beta_0<\beta_*(c_M)$ | $+1.90\times10^{-6}$ |
| (iii) medium band | `envelope_band.py` ×8 | $J(c,p)\le d(c)$, all unit $p\in S^3$, $c\in[0.993405,12]$ | $+2.26\times10^{-5}$ (union) |
| (iv) high-$c$ LOCAL | `highc_certificate.py` | $R_{\mathrm{loc}}>0$, $\lVert y\rVert\le2$, $\lambda\in(0,1/12]$ | $+4.21\times10^{-3}$ |
| (iv) high-$c$ AWAY | `highc_certificate.py --away` | $R_{\mathrm{away}}>0$, $z\in[3.88,4.2]$ + domination $z\ge4.2$ | $+3.54\times10^{-2}$ |
| (iv) high-$c$ far tail | `highc_remote_tail.py` | active sets $cs<1.5$ or $s>1.55\sqrt c$; $J_{\mathrm{rem}}\le0.03/c^3$ | $+6.66\times10^{-3}$ (reserve slack) |

The certified margins are small only because the certified *relaxations* (support bound, dual
envelope, majorant) are nearly tight; $(\mathrm{FQ}_1)$ itself is far from failure. The
constant fiber $u\equiv1$ gives $V=1$, $\beta=\nu$, hence
$\rho=(3\nu\beta-V)/\beta^2=3-\pi/2\approx1.4292$, which is the infimum of $\rho$ over the
extremal family, while $(\mathrm{FQ}_1)$ asserts only $\rho\ge1$. The medium-band margin is
$c$-band-width sensitive: reproduce it with the sub-banding used by `run_all.sh` (a single
monolithic run over $[c_M,12]$ needs many more boxes per band).

## Provenance

The interval mathematics in these scripts is byte-for-byte the certificate that was developed
and adversarially re-validated in the originating automated-research run (archived with its
original session-numbered filenames and logs in `Output/2026-06-28-Kg-lower-bound-6pi11/arb/`
of the research repository). For this package the files were renamed and their docstrings
rewritten; no formula, constant, precision, or branch-and-bound parameter was changed. The
logs in `certificates/` are a fresh from-scratch run in this directory.
