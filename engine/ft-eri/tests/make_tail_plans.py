#!/usr/bin/env python3
"""Stress plans for the infinite tail (two 1s STOs on two centres) with exact
analytic references (tests/tailref/anchors.py).

  make_tail_plans.py <output-dir>

Writes <name>.json plans (production options unless noted) and
tail_anchor_references.json: per plan the exact full ERIs of every packed
entry that has an anchor, plus the exact finite-band value where known, so
the tail's own contribution can be isolated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tailref import anchors  # noqa: E402

K = 40.0
OPTIONS = {"lmax": 22, "k_max": K, "k_scale": 8.0, "k_nodes": 96, "projection_n_u": 48, "radial_panels": 24,
           "radial_order": 16, "tail_exponent": 30.0, "becke_iterations": 3}

CASES = [
    # name, zeta_A, zeta_B, distance, radial_panels override
    ("tail_z35_z1_d1", 35.0, 1.0, 1.0, 48),
    ("tail_z35_z5_d1", 35.0, 5.0, 1.0, 48),
    ("tail_z35_z35_d0p1", 35.0, 35.0, 0.1, 24),
    ("tail_z35_z35_d0p4", 35.0, 35.0, 0.4, 24),
    ("tail_z35_z35_d2", 35.0, 35.0, 2.0, 96),
    ("tail_z35_z1_d10", 35.0, 1.0, 10.0, 192),
    ("tail_z7p66_z1p24_d1p8", 7.66, 1.24, 1.8, 24),
    ("tail_z15_z15_d0p05", 15.0, 15.0, 0.05, 24),
    ("tail_z30_z2_d3", 30.0, 2.0, 3.0, 96),
]


def plan(name: str, za: float, zb: float, d: float, panels: int) -> dict:
    options = dict(OPTIONS)
    options["radial_panels"] = panels
    return {
        "centers": [{"center_id": 0, "element": 1, "coordinates": [0.0, 0.0, 0.0]},
                    {"center_id": 1, "element": 1, "coordinates": [0.3 * d, -0.4 * d, 0.8660254037844386 * d]}],
        "orbitals": [{"orbital_index": 0, "center_id": 0, "n": 1, "l": 0, "m": 0, "alpha": za},
                     {"orbital_index": 1, "center_id": 1, "n": 1, "l": 0, "m": 0, "alpha": zb}],
        "options": options,
        "provenance": {"kind": "generated", "note": f"infinite-tail stress plan {name}: 1s(zeta={za}) at A, 1s(zeta={zb}) at B, |AB| = {d} bohr (non-axial direction)"},
    }


def references(za: float, zb: float, d: float) -> dict:
    out = {}
    # pair ids: (0,0) -> AA, (0,1) -> AB, (1,1) -> BB (mu <= nu ordering of the layout)
    out["AA|AA"] = {"full": anchors.self_1s(za), "band": anchors.self_1s(za) - anchors.self_tail(za, K), "tail": anchors.self_tail(za, K)}
    out["BB|BB"] = {"full": anchors.self_1s(zb), "band": anchors.self_1s(zb) - anchors.self_tail(zb, K), "tail": anchors.self_tail(zb, K)}
    full = anchors.coulomb_1s1s(za, zb, d); band = anchors.coulomb_band(za, zb, d, K)
    out["AA|BB"] = {"full": full, "band": band, "tail": full - band}
    full = anchors.hybrid_1s(za, zb, d); band = anchors.hybrid_band(za, zb, d, K)
    out["AA|AB"] = {"full": full, "band": band, "tail": full - band}
    full = anchors.hybrid_1s(zb, za, d); band = anchors.hybrid_band(zb, za, d, K)
    out["BB|AB"] = {"full": full, "band": band, "tail": full - band}
    if za == zb:
        out["AB|AB"] = {"full": anchors.exchange_1s_equal(za, d)}
    return out


def main() -> int:
    out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
    refs = {}
    for name, za, zb, d, panels in CASES:
        (out_dir / f"{name}.json").write_text(json.dumps(plan(name, za, zb, d, panels), indent=1))
        refs[name] = {"zeta_A": za, "zeta_B": zb, "distance": d, "K": K, "entries": references(za, zb, d)}
        print(name, {k: v["full"] for k, v in refs[name]["entries"].items()}, flush=True)
    (out_dir / "tail_anchor_references.json").write_text(json.dumps(refs, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
