"""Parallel computation + exact serialization of the certified A_{a,b} grid.

Workers rebuild Params from the exact decimal strings (cheap) and compute A_{a,b}
with ``ab.A_ab``; results are serialized exactly via ``mid_rad_10exp`` so no
precision is lost crossing the process boundary or the JSON cache.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from flint import arb, ctx as flint_ctx

from .params import ETA, S3, S5, make_params
from .ab import A_ab


def _ser(x: arb) -> dict:
    mant, rmant, exp = x.mid_rad_10exp()
    return {"m": str(mant), "r": str(rmant), "e": int(exp)}


def _deser(d: dict) -> arb:
    e = arb(10) ** int(d["e"])
    return arb(arb(d["m"]) * e, arb(d["r"]) * e)


def _worker(args):
    a, b, eta, s3, s5, L, prec = args
    flint_ctx.prec = prec
    P = make_params(eta, s3, s5)
    val = A_ab(a, b, P, L=L, prec=prec)
    return a, b, _ser(val)


def compute_grid(A_max: int, B_max: int, L: int = 18, prec: int = 256,
                 workers: int | None = None, eta=ETA, s3=S3, s5=S5,
                 progress: bool = True) -> dict:
    """Compute {(a,b): arb} for a in [0,A_max], b in [0,B_max], a+b odd, in parallel."""
    tasks = [
        (a, b, eta, s3, s5, L, prec)
        for a in range(A_max + 1)
        for b in range(B_max + 1)
        if (a + b) % 2 == 1
    ]
    if workers is None:
        workers = max(1, (os.cpu_count() or 8) - 2)
    out: dict = {}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for a, b, ser in ex.map(_worker, tasks, chunksize=4):
            out[(a, b)] = _deser(ser)
            done += 1
            if progress and done % 500 == 0:
                print(f"  A-grid: {done}/{len(tasks)}", flush=True)
    if progress:
        print(f"  A-grid: done ({len(tasks)})", flush=True)
    return out


def save_grid(grid: dict, path: str | Path, meta: dict | None = None) -> None:
    data = {
        "meta": meta or {},
        "entries": [{"a": a, "b": b, **_ser(v)} for (a, b), v in sorted(grid.items())],
    }
    Path(path).write_text(json.dumps(data))


def load_grid(path: str | Path) -> tuple[dict, dict]:
    data = json.loads(Path(path).read_text())
    grid = {(e["a"], e["b"]): _deser(e) for e in data["entries"]}
    return grid, data.get("meta", {})
