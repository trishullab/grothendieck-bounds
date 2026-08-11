# grothendieck-bounds

Computer-assisted certificates for bounds on the Grothendieck constant $K_G$.
Every certified inequality is verified in Arb ball arithmetic (outward-rounded
interval arithmetic via `python-flint`): a claim counts as certified only when
the entire computed interval lies on the claimed side of $0$.

| directory | bound | contents |
|---|---|---|
| [`lower-bounds/`](lower-bounds/) | $K_G \ge 6\pi/11$ | certificate of the fiber inequality $(\mathrm{FQ}_1)$ — the one computational input of the lower-bound proof; one-command driver `run_all.sh` |
| [`upper-bounds/`](upper-bounds/) | $K_G \le 1.7813319810625639$ | one self-contained certified theorem per folder: [`theorem-cubic-quintic/`](upper-bounds/theorem-cubic-quintic/) certifies $K_G \le 1.7818666069360661$ (single near-linearity criterion, combined-kernel $\lVert D^3H\rVert$); the shallow $\mathrm{He}_{3,5,7,9}$ threshold construction is to be populated |

Each subdirectory is self-contained, with its own README, scripts, and
certificate logs.
