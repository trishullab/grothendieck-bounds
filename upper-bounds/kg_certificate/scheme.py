"""
Load a scheme spec (``schemes/*.json``) and build its certified series.

A scheme spec (``_schema == "kg_scheme_v1"``) names a convex mixture of a
hyperplane atom and one or more Hermite-threshold atoms, the universal Rouché
constants, the certification parameters, and a reference to a cached, certified
b-series of the atom profile(s). This module turns that into the Arb objects the
certifiers consume:

  * ``load_scheme`` -- parse + verify the cached b-series hash.
  * ``build_mixture_series`` -- the arcsine-units b-series of the mixed profile
    ``H_lambda`` and its compositional inverse ``a``-series (``H_lambda^{-1}``).
  * ``atom_arcsin_series`` -- the per-atom arcsine-units b-series (for the
    Rouché conditions 1 & 2, which need the non-hyperplane atoms only).

No floats leak in: numeric inputs are routed through ``to_arb`` (strings/repr).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from flint import arb

from .arb_utils import arb_list_from_json, to_arb
from .bseries import (
    arcsin_b_series,
    b_codebase_to_b_arcsin,
    coeffs_as_arb_list,
    linear_combination,
    list_to_arb_series,
    revert_series,
)


@dataclass(frozen=True)
class Scheme:
    """A parsed scheme spec with its cached, verified b-series loaded."""
    name: str
    spec: dict
    hyperplane_weight: float
    atom_weights: List[float]
    atom_b_arcsin: List[List[arb]]   # one arcsine-units b-series per atom
    N: int
    prec: int
    r0: str
    B: str
    M: str
    R: str


def load_scheme(spec_path, repo_root=None) -> Scheme:
    """Parse a ``kg_scheme_v1`` spec and load its cached b-series.

    Verifies the cached b-series file's sha256 against the spec; raises on
    mismatch so a tampered or stale cache cannot silently change the result.
    """
    spec_path = Path(spec_path)
    repo = Path(repo_root) if repo_root is not None else spec_path.resolve().parents[1]
    spec = json.load(open(spec_path))
    if spec.get("_schema") != "kg_scheme_v1":
        raise ValueError(f"unexpected schema: {spec.get('_schema')!r}")

    mix = spec["mixture"]
    N = int(spec["certification"]["N"])

    # currently one Hermite atom + hyperplane; the b-series file is that atom's.
    b_ref = spec["b_series"]
    b_path = repo / b_ref["path"]
    b_bytes = b_path.read_bytes()
    sha = hashlib.sha256(b_bytes).hexdigest()
    if sha != b_ref["sha256"]:
        raise ValueError(
            f"b-series sha256 mismatch for {b_path}:\n"
            f"  spec  = {b_ref['sha256']}\n  file  = {sha}"
        )
    b_data = json.loads(b_bytes)
    b_codebase = arb_list_from_json(b_data["coefficients"])[: N + 1]
    if b_ref.get("units", "codebase") == "codebase":
        b_arcsin = b_codebase_to_b_arcsin(b_codebase)
    else:
        b_arcsin = b_codebase

    return Scheme(
        name=spec["name"],
        spec=spec,
        hyperplane_weight=mix["hyperplane_weight"],
        atom_weights=[mix["atom_weight"]],
        atom_b_arcsin=[b_arcsin],
        N=N,
        prec=int(spec["certification"]["prec_bits"]),
        r0=spec["rouche_constants"]["r0"],
        B=spec["rouche_constants"]["B"],
        M=spec["rouche_constants"]["M"],
        R=spec["rouche_constants"]["R"],
    )


def atom_weights_arb(scheme: Scheme) -> List[arb]:
    """Atom mixture weights as Arb balls (non-hyperplane atoms)."""
    return [to_arb(repr(float(w))) for w in scheme.atom_weights]


def build_mixture_series(scheme: Scheme) -> tuple[List[arb], List[arb]]:
    """Return ``(b_mix, a_mix)`` in arcsine units, both as Arb-coefficient lists.

    ``b_mix`` are the Taylor coefficients of ``H_lambda``; ``a_mix`` those of its
    compositional inverse ``H_lambda^{-1}`` (via ``arb_series.reversion``).
    """
    N = scheme.N
    b_hp = arcsin_b_series(K_max=N, prec=scheme.prec)
    weights = [to_arb(repr(float(scheme.hyperplane_weight)))] + atom_weights_arb(scheme)
    # ``arb_series(b)`` keeps only ``ctx.cap`` (default 10) coefficients; route the
    # atom b-series through the cap-guarded packer so all N + 1 terms survive.
    series_list = [b_hp] + [list_to_arb_series(b, N) for b in scheme.atom_b_arcsin]
    b_mix = linear_combination(weights=weights, series_list=series_list, N=N)
    a_mix = revert_series(b_mix, N=N)
    return coeffs_as_arb_list(b_mix, N), coeffs_as_arb_list(a_mix, N)
