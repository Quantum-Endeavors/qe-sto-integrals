"""The automatic engine options: what ``ft_eri`` and ``sto-build-core-matrices`` run
with for a given plan. docs/options.md explains each rule and the measurement behind it.

- ``ft_eri`` plan options: ``lmax`` 34, or 38 when an f (l >= 3) shell has zeta < 1.0; ``k_max``
  40, ``k_scale`` 8, ``k_nodes`` 96, ``projection_n_u`` 48, ``radial_panels`` 96, ``radial_order``
  16, ``tail_exponent`` 45, ``becke_iterations`` 4.
- three or more atoms with some zeta > 50 or n > 5 (heavy atoms, ``run --x2c`` only): ``k_max`` 192, ``k_nodes``
  461 and ``radial_panels`` 1500, for the tight cores in the 3- and 4-centre ERIs.
- momentum tail: ``taylor_model`` when every shell has l <= 3 and zeta <= 0.62 k_max (24.8),
  else ``rational_filon`` with 12 nodes; ``none`` when all functions sit on one atom (every ERI is
  then one-centre, hence exact, and the Taylor-model tail refuses a single atom).
- contraction tolerance: 1e-14 per ERI, for both operators; what it leaves out is at rounding level.
- exact (AA|BC) three-centre pass: on when some zeta > 25 or the molecule has an f (l >= 3) shell,
  and it has more than one atom.
- one- and two-centre ERIs: exact.
- long-range integrals (erf(omega r)/r, on request, 0.1 <= omega <= 0.5): ``lmax`` 26, ``k_max``
  12 omega, ``k_scale`` 5 omega, ``k_nodes`` 48, the other options as above; no tail and no exact
  pass (those are for 1/r). With some zeta > 50 or n > 5, whatever the number of atoms,
  ``radial_panels`` 1500.
- geometry-step accuracy (on request, for the steps of a geometry optimization only): a contraction
  tolerance of 1e-8; see ``geometry_step_options``.
- core matrices: ``radial_order`` 14, ``panel_width`` 0.9, ``angular_points`` 3470,
  ``tail_exponent`` 30, ``point_tolerance`` 1e-15; with scalar X2C (on request) ``radial_order`` 18
  and ``x2c`` true; see ``x2c_options``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CORE_DEFAULTS",
    "ERI_DEFAULTS",
    "auto_options",
    "check_omega",
    "ft_eri_flags",
    "geometry_step_options",
    "legendre_file_name",
    "long_range_options",
    "x2c_options",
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
#: Tight cores need a finer radial grid and a wider momentum band. Smaller zeta and n keep the options above.
TIGHT_CORE_ERI_OPTIONS: dict[str, Any] = {"k_max": 192.0, "k_nodes": 461, "radial_panels": 1500}
TIGHT_CORE_ZETA = 50.0
TIGHT_CORE_N = 5
LMAX_DIFFUSE_F = 38
DIFFUSE_F_ZETA = 1.0
THREE_CENTRE_ZETA = 25.0
TAYLOR_MODEL_MAX_L = 3
TAYLOR_MODEL_ZETA_PER_K = 0.62
TAIL_NODES = 12

#: Allowance per ERI for what the contraction leaves out: below the rounding of the full sum itself.
CONTRACTION_TOLERANCE = 1e-14
#: The allowance in the steps of a geometry optimization (``geometry_step_options``).
GEOMETRY_STEP_TOLERANCE = 1e-8

#: The long-range operator erf(omega r)/r carries exp(-k^2/(4 omega^2)) in momentum space, so its
#: band ends at 12 omega (1e-16) and fewer nodes and degrees resolve it.
LONG_RANGE_ERI_DEFAULTS: dict[str, Any] = {**ERI_DEFAULTS, "lmax": 26, "k_nodes": 48}
LONG_RANGE_K_MAX_PER_OMEGA = 12.0
LONG_RANGE_K_SCALE_PER_OMEGA = 5.0
#: The range these options were checked in against gto-eri (accuracy.md).
LONG_RANGE_OMEGA = (0.1, 0.5)

CORE_DEFAULTS: dict[str, Any] = {
    #: Radial panels follow each atom: narrow at the nucleus for its tightest function, at most
    #: ``panel_width`` bohr (and a quarter of the distance to the nearest atom) inside the molecule.
    "radial_order": 14,
    "panel_width": 0.9,
    #: Lebedev rule, exact to degree 101.
    "angular_points": 3470,
    "tail_exponent": 30.0,
    #: Grid points that change no matrix entry by more than this are skipped.
    "point_tolerance": 1e-15,
}
#: Radial nodes per panel with X2C, which is for heavy atoms: 14 leave up to 1e-8 Eh in V there, 18 less than 1e-9.
X2C_RADIAL_ORDER = 18


def _tight_cores(orbitals: list[dict[str, Any]]) -> bool:
    return any(float(o["zeta"]) > TIGHT_CORE_ZETA or int(o["n"]) > TIGHT_CORE_N for o in orbitals)


def auto_options(document: dict[str, Any]) -> dict[str, Any]:
    """The options for a plan document (``planner.Plan.document()``)."""
    orbitals = document["orbitals"]
    zetas = [float(o["zeta"]) for o in orbitals]
    max_zeta = max(zetas, default=0.0)
    eri = dict(ERI_DEFAULTS)
    if any(int(o["l"]) >= 3 and float(o["zeta"]) < DIFFUSE_F_ZETA for o in orbitals):
        eri["lmax"] = max(eri["lmax"], LMAX_DIFFUSE_F)
    n_atoms = len({o["center_id"] for o in orbitals})
    # one or two atoms have no ERI that is left to the contraction
    tight = n_atoms > 2 and _tight_cores(orbitals)
    if tight:
        eri.update(TIGHT_CORE_ERI_OPTIONS)
    taylor_limit = TAYLOR_MODEL_ZETA_PER_K * eri["k_max"]
    # the Taylor-model tail is not checked at the wider band
    taylor = not tight and all(int(o["l"]) <= TAYLOR_MODEL_MAX_L and float(o["zeta"]) <= taylor_limit for o in orbitals)
    if n_atoms < 2:
        tail = "none"  # the one-centre pass overwrites every ERI; ft_eri's Taylor tail needs two atoms
    else:
        tail = "taylor_model" if taylor else "rational_filon"
    return {
        "eri": eri,
        "tail": tail,
        "tail_nodes": TAIL_NODES if tail == "rational_filon" else 0,
        "contraction_tolerance": CONTRACTION_TOLERANCE,
        "one_centre": "exact",
        "two_centre": "exact",
        # a single atom has no (AA|BC) entries (and the pass would get no atom triples)
        "three_centre": "exact" if n_atoms >= 2 and (max_zeta > THREE_CENTRE_ZETA
                                                     or any(int(o["l"]) >= 3 for o in orbitals)) else "off",
        "max_zeta": max_zeta,
        "core": dict(CORE_DEFAULTS),
    }


def check_omega(omega: float) -> None:
    low, high = LONG_RANGE_OMEGA
    if not low <= omega <= high:
        raise ValueError(f"omega must be between {low} and {high} bohr^-1, got {omega}")


def long_range_options(omega: float, document: dict[str, Any]) -> dict[str, Any]:
    """The options of the erf(omega r)/r integrals: the same shape as ``auto_options``' ERI part."""
    check_omega(omega)
    # no exact pass replaces the two-centre ERIs here, so one tight core in two atoms is enough
    radial = {"radial_panels": TIGHT_CORE_ERI_OPTIONS["radial_panels"]} if _tight_cores(document["orbitals"]) else {}
    return {
        "eri": {**LONG_RANGE_ERI_DEFAULTS, **radial, "k_max": LONG_RANGE_K_MAX_PER_OMEGA * omega,
                "k_scale": LONG_RANGE_K_SCALE_PER_OMEGA * omega, "omega": omega},
        "tail": "none",
        "tail_nodes": 0,
        "contraction_tolerance": CONTRACTION_TOLERANCE,
        "one_centre": "off",
        "two_centre": "off",
        "three_centre": "off",
    }


def geometry_step_options(options: dict[str, Any]) -> dict[str, Any]:
    """``options`` with faster, less accurate ERIs, for the steps of a geometry optimization.

    Never a default: the energy at the final geometry needs the full options. Only the contraction
    tolerance changes, so what grows is the error of the 3- and 4-centre ERIs (docs/accuracy.md). A
    smaller ``lmax`` and fewer radial panels on top saved almost nothing: the tolerance already
    leaves out the high degrees."""
    step = {**options, "contraction_tolerance": GEOMETRY_STEP_TOLERANCE}
    if "long_range" in options:
        step["long_range"] = geometry_step_options(options["long_range"])
    return step


def x2c_options(options: dict[str, Any]) -> dict[str, Any]:
    """``options`` with W = <grad mu|V|grad nu> added to the core matrices, on a finer radial grid."""
    return {**options, "core": {**options["core"], "radial_order": X2C_RADIAL_ORDER, "x2c": True}}


def legendre_file_name(lmax: int) -> str:
    return f"legendre_coefficients_L{lmax}.h5"


def ft_eri_flags(options: dict[str, Any], tail_tables: str | None) -> list[str]:
    """The ``ft_eri`` command-line flags for ``options`` (the plan options travel in the plan)."""
    flags = [
        "--one-centre", options["one_centre"],
        "--two-centre", options["two_centre"],
        "--three-centre", options["three_centre"],
    ]
    if options.get("contraction_tolerance"):
        flags += ["--contraction-tolerance", repr(options["contraction_tolerance"])]
    if options["tail"] == "taylor_model":
        if not tail_tables:
            raise ValueError("the Taylor-model tail needs the tail tables (tail_tables_v1.bin)")
        flags += ["--tail-model", tail_tables]
    elif options["tail"] == "rational_filon":
        flags += ["--tail-nodes", str(options["tail_nodes"])]
    elif options["tail"] != "none":
        raise ValueError(f"unknown tail {options['tail']!r}")
    return flags
