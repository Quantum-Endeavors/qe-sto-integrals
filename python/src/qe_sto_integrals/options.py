"""The automatic engine options: what ``ft_eri`` and ``sto-build-core-matrices`` run
with for a given plan. docs/options.md explains each rule and the measurement behind it.

- ``ft_eri`` plan options: ``lmax`` 34, or 38 when an f (l >= 3) shell has zeta < 1.0; ``k_max``
  40, ``k_scale`` 8, ``k_nodes`` 96, ``projection_n_u`` 48, ``radial_panels`` 96, ``radial_order``
  16, ``tail_exponent`` 45, ``becke_iterations`` 4.
- momentum tail: ``taylor_model`` when every shell has l <= 3 and zeta <= 0.62 k_max (24.8),
  else ``rational_filon`` with 12 nodes; ``none`` when all functions sit on one atom (every ERI is
  then one-centre, hence exact, and the Taylor-model tail refuses a single atom).
- exact (AA|BC) three-centre pass: on when some zeta > 25 or the molecule has an f (l >= 3) shell,
  and it has more than one atom.
- one- and two-centre ERIs: exact.
- core matrices: ``radial_panels`` 64, ``radial_order`` 22, ``angular_n_u`` 48, ``angular_n_phi``
  96, ``tail_exponent`` 30, ``becke_iterations`` 3.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CORE_DEFAULTS",
    "ERI_DEFAULTS",
    "auto_options",
    "ft_eri_flags",
    "legendre_file_name",
]

ERI_DEFAULTS: dict[str, Any] = {
    "lmax": 34,
    "k_max": 40.0,
    "k_scale": 8.0,
    "k_nodes": 96,
    "projection_n_u": 48,
    "radial_panels": 96,
    "radial_order": 16,
    "tail_exponent": 45.0,
    "becke_iterations": 4,
}
LMAX_DIFFUSE_F = 38
DIFFUSE_F_ZETA = 1.0
THREE_CENTRE_ZETA = 25.0
TAYLOR_MODEL_MAX_L = 3
TAYLOR_MODEL_ZETA_PER_K = 0.62
TAIL_NODES = 12

CORE_DEFAULTS: dict[str, Any] = {
    #: 16 equal panels left V_ne off by up to 0.3 Eh for a tight 1s next to diffuse functions
    #: (K, Ca; less for Na, Mg, S); 64 brings it below 1e-7 Eh, and the engine refines the innermost panel (accuracy.md).
    "radial_panels": 64,
    "radial_order": 22,
    "angular_n_u": 48,
    "angular_n_phi": 96,
    "tail_exponent": 30.0,
    "becke_iterations": 3,
}


def auto_options(document: dict[str, Any]) -> dict[str, Any]:
    """The options for a plan document (``planner.Plan.document()``)."""
    orbitals = document["orbitals"]
    zetas = [float(o["zeta"]) for o in orbitals]
    max_zeta = max(zetas, default=0.0)
    eri = dict(ERI_DEFAULTS)
    if any(int(o["l"]) >= 3 and float(o["zeta"]) < DIFFUSE_F_ZETA for o in orbitals):
        eri["lmax"] = max(eri["lmax"], LMAX_DIFFUSE_F)
    taylor_limit = TAYLOR_MODEL_ZETA_PER_K * eri["k_max"]
    taylor = all(int(o["l"]) <= TAYLOR_MODEL_MAX_L and float(o["zeta"]) <= taylor_limit for o in orbitals)
    n_atoms = len({o["center_id"] for o in orbitals})
    if n_atoms < 2:
        tail = "none"  # the one-centre pass overwrites every ERI; ft_eri's Taylor tail needs two atoms
    else:
        tail = "taylor_model" if taylor else "rational_filon"
    return {
        "eri": eri,
        "tail": tail,
        "tail_nodes": TAIL_NODES if tail == "rational_filon" else 0,
        "one_centre": "exact",
        "two_centre": "exact",
        # a single atom has no (AA|BC) entries (and the pass would get no atom triples)
        "three_centre": "exact" if n_atoms >= 2 and (max_zeta > THREE_CENTRE_ZETA
                                                     or any(int(o["l"]) >= 3 for o in orbitals)) else "off",
        "max_zeta": max_zeta,
        "core": dict(CORE_DEFAULTS),
    }


def legendre_file_name(lmax: int) -> str:
    return f"legendre_coefficients_L{lmax}.h5"


def ft_eri_flags(options: dict[str, Any], tail_tables: str | None) -> list[str]:
    """The ``ft_eri`` command-line flags for ``options`` (the plan options travel in the plan)."""
    flags = [
        "--one-centre", options["one_centre"],
        "--two-centre", options["two_centre"],
        "--three-centre", options["three_centre"],
    ]
    if options["tail"] == "taylor_model":
        if not tail_tables:
            raise ValueError("the Taylor-model tail needs the tail tables (tail_tables_v1.bin)")
        flags += ["--tail-model", tail_tables]
    elif options["tail"] == "rational_filon":
        flags += ["--tail-nodes", str(options["tail_nodes"])]
    elif options["tail"] != "none":
        raise ValueError(f"unknown tail {options['tail']!r}")
    return flags
