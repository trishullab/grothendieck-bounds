"""
``kg_certificate`` -- the Arb-certified Rouché pipeline behind the
Grothendieck-constant bound of the paper (Theorem 1.2 / Theorem 7.1).

Given a scheme spec (a convex mixture of hyperplane and Hermite-threshold
partitions) and a certified b-series of the atom profile, the package:

  1. Builds the mixed profile H_lambda and inverts it to the a-series
     ``H_lambda^{-1}(zeta) = sum a_n zeta^n``        (``scheme``, ``bseries``).
  2. Certifies Theorem 6.2 conditions 1 & 2 from the perturbation series
     ``d_n`` of ``F(w)-w = H_lambda(sin w)-w``, deriving the Rouché disk
     ``sigma = R`` and ``M_Hinv = sinh(M)``          (``rouche_disk``).
  3. Certifies conditions 3 & 4 -- the inverse-majorant head and Cauchy tail --
     and reports ``K_G <= pi/(2 gamma)``  (``head_majorant``, ``tail_bound``,
     ``certificate``).

Every quantity is an Arb interval; ``arb_utils`` enforces the float-free policy.
See ``docs/METHOD.md`` for the paper-section map and ``docs/TAIL_BOUND.md`` for
the tail-bound derivation. Each ``theorem-*/`` folder's ``certify.py`` drives the
certificate and ``check.py`` re-verifies it from the stored coefficient enclosures.
"""

from .arb_utils import (
    arb_list_from_json,
    arb_list_to_json,
    certified_gt,
    certified_lt,
    certified_nonnegative,
    certified_positive,
    set_prec,
    to_arb,
)
from .certificate import (
    KGCertificate,
    MajorantAtGamma,
    certify_KG_bound,
    format_certificate,
    kg_baseline,
    rho_star,
)
from .head_majorant import head_majorant_sum
from .rouche_disk import (
    PAPER_B,
    PAPER_R0,
    RoucheDiskCertificate,
    certify_rouche_disk,
    format_rouche_disk,
    perturbation_series,
)
from .scheme import (
    Scheme,
    atom_weights_arb,
    build_mixture_series,
    load_scheme,
)
from .tail_bound import (
    PAPER_F_INV_BOUND,
    PAPER_M_F_MINUS_W,
    PAPER_R_F,
    PAPER_SIGMA,
    TailBound,
    cauchy_geometric_tail,
    inverse_majorant_tail,
    rouche_d_tail,
)

__all__ = [
    "KGCertificate",
    "MajorantAtGamma",
    "PAPER_B",
    "PAPER_F_INV_BOUND",
    "PAPER_M_F_MINUS_W",
    "PAPER_R0",
    "PAPER_R_F",
    "PAPER_SIGMA",
    "RoucheDiskCertificate",
    "Scheme",
    "TailBound",
    "arb_list_from_json",
    "arb_list_to_json",
    "atom_weights_arb",
    "build_mixture_series",
    "cauchy_geometric_tail",
    "certified_gt",
    "certified_lt",
    "certified_nonnegative",
    "certified_positive",
    "certify_KG_bound",
    "certify_rouche_disk",
    "format_certificate",
    "format_rouche_disk",
    "head_majorant_sum",
    "inverse_majorant_tail",
    "kg_baseline",
    "load_scheme",
    "perturbation_series",
    "rho_star",
    "rouche_d_tail",
    "set_prec",
    "to_arb",
]
