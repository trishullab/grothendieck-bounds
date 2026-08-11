"""Regenerate the certified A-grid atom grid_M251.json from the scheme parameters.

The grid holds Arb enclosures of A_{a,b} = E_X[H_b(X) q_a(alpha_W He_3(X))] for
a, b <= 251 (the 2D-reduction coefficients); every entry is certified quadrature
(gkcore.ab.A_ab) from the exact decimal parameters.  certify.py only READS the
cached atom; run this to rebuild it from scratch and verify it matches.

Usage:  $FLINT rebuild_grid.py [M=251] [prec=256] [workers=52]   (~5 minutes)
"""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from flint import ctx

from gkcore.params import ETA, S3, S5
from gkcore.grid import compute_grid, save_grid, load_grid

M = int(sys.argv[1]) if len(sys.argv) > 1 else 251
prec = int(sys.argv[2]) if len(sys.argv) > 2 else 256
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 52
ctx.prec = prec

t0 = time.time()
grid = compute_grid(M, M, L=18, prec=prec, workers=workers)
print(f"[GRID] computed {len(grid)} certified A-entries in {time.time()-t0:.0f}s", flush=True)

cache = HERE / f"grid_M{M}.json"
if cache.exists():
    old, _ = load_grid(cache)
    mismatch = sum(1 for k in grid
                   if k in old and not (grid[k] - old[k]).contains(0) and str(grid[k]) != str(old[k]))
    print(f"[GRID] existing atom present: {len(old)} entries; "
          f"non-overlapping recomputed entries: {mismatch} (0 expected)", flush=True)
    cache = HERE / f"grid_M{M}.rebuilt.json"

save_grid(grid, cache, meta={"M": M, "prec": prec, "L": 18,
                             "eta": ETA, "s3": S3, "s5": S5})
print(f"[GRID] saved {cache.name}", flush=True)
