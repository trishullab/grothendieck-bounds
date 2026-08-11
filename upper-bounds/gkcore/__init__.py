"""Certified Arb engine for the Gaussianized 3/5 Krivine scheme.

Everything is python-flint (Arb/Acb) ball arithmetic: every returned quantity is
a rigorous enclosure of the true value. No float casts in the trusted path.

Reuses the audited core in ``vendor/kg_certificate`` for orthonormal Hermite
polynomials, the q_k closed form, Gaussian pdf/erf, and certified
Gauss-Legendre quadrature.
"""
import sys as _sys
from pathlib import Path as _Path

# Put the vendored ``kg_certificate`` on the path so its imports work from any
# submodule.
_KG = _Path(__file__).resolve().parents[1] / "vendor"
if str(_KG) not in _sys.path:
    _sys.path.insert(0, str(_KG))

