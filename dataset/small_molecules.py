#!/usr/bin/env python3
"""Small molecules with the elements QM7 lacks (He, Li, Be, B, F, Ne, Na-Ca), for dataset v3.

    small_molecules.py -o small_molecules.json

QM7 has only H, C, N, O and S. These geometries put the other elements of the supported envelope
(Z = 1-20) at realistic distances from their neighbours. They are built from rounded experimental
(or, for HArF and the alkali-halide dimers, computed) bond lengths and angles in angstrom; they are
not optimized structures and need not be: a reference integral depends only on the centres and the
shells, so what matters is that distances are typical of real bonds.

Output: a JSON list of {"name", "Z", "xyz"} with xyz in bohr, the format make_clusters.py --extra
reads.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
Z = {"H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10, "Na": 11,
     "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20}


def linear(*parts):
    """linear("A", d1, "B", d2, "C", ...): atoms on z, d_i the gap after atom i."""
    atoms, z = [], 0.0
    for i in range(0, len(parts), 2):
        atoms.append((parts[i], (0.0, 0.0, z)))
        if i + 1 < len(parts):
            z += parts[i + 1]
    return atoms


def bent(centre, ligand, d, angle_deg, ligand2=None, d2=None):
    a = math.radians(angle_deg) / 2
    d2 = d if d2 is None else d2
    return [(centre, (0.0, 0.0, 0.0)), (ligand, (d * math.sin(a), 0.0, d * math.cos(a))),
            (ligand2 or ligand, (-d2 * math.sin(a), 0.0, d2 * math.cos(a)))]


def pyramidal(centre, ligand, d, angle_deg):
    """AX3 with C3v symmetry and X-A-X angle angle_deg (120 = planar)."""
    t = math.radians(angle_deg)
    # ligands at polar angle th from the axis: cos(t) = 1 - 1.5 sin^2(th)
    s2 = (1 - math.cos(t)) / 1.5
    th = math.asin(math.sqrt(min(1.0, s2)))
    out = [(centre, (0.0, 0.0, 0.0))]
    for k in range(3):
        p = 2 * math.pi * k / 3
        out.append((ligand, (d * math.sin(th) * math.cos(p), d * math.sin(th) * math.sin(p), -d * math.cos(th))))
    return out


TETRA = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / math.sqrt(3)


def tetrahedral(centre, ligands, d):
    if isinstance(ligands, str):
        ligands = [ligands] * 4
    ds = d if isinstance(d, (list, tuple)) else [d] * 4
    return [(centre, (0.0, 0.0, 0.0))] + [(x, tuple(di * v)) for x, di, v in zip(ligands, ds, TETRA)]


def octahedral(centre, ligand, d):
    out = [(centre, (0.0, 0.0, 0.0))]
    for axis in range(3):
        for s in (1, -1):
            v = [0.0, 0.0, 0.0]
            v[axis] = s * d
            out.append((ligand, tuple(v)))
    return out


def rhombic_dimer(m, x, d, angle_x_m_x):
    """M2X2 rhombus: M-X = d, X-M-X angle given; M on x, X on y."""
    a = math.radians(angle_x_m_x) / 2
    return [(m, (d * math.cos(a), 0.0, 0.0)), (m, (-d * math.cos(a), 0.0, 0.0)),
            (x, (0.0, d * math.sin(a), 0.0)), (x, (0.0, -d * math.sin(a), 0.0))]


def methyl_x(x, d_cx, d_ch=1.09, hch=110.0):
    """CH3X: C at origin, X on +z, three H below."""
    t = math.radians(hch)
    s2 = (1 - math.cos(t)) / 1.5
    th = math.pi - math.asin(math.sqrt(s2))  # H on the side away from X
    out = [("C", (0.0, 0.0, 0.0)), (x, (0.0, 0.0, d_cx))]
    for k in range(3):
        p = 2 * math.pi * k / 3
        out.append(("H", (d_ch * math.sin(th) * math.cos(p), d_ch * math.sin(th) * math.sin(p), d_ch * math.cos(th))))
    return out


def regular_tetrahedron(x, edge):
    return [(x, tuple(v * edge / math.sqrt(8 / 3))) for v in TETRA]


def trigonal_bipyramid(centre, ligand, d_ax, d_eq):
    out = [(centre, (0.0, 0.0, 0.0)), (ligand, (0.0, 0.0, d_ax)), (ligand, (0.0, 0.0, -d_ax))]
    for k in range(3):
        p = 2 * math.pi * k / 3
        out.append((ligand, (d_eq * math.cos(p), d_eq * math.sin(p), 0.0)))
    return out


MOLECULES = {
    # Li, Be, B, F
    "Li2O": linear("Li", 1.61, "O", 1.61, "Li"),
    "LiOH": linear("Li", 1.58, "O", 0.96, "H"),
    "Li2F2": rhombic_dimer("Li", "F", 1.75, 104.0),
    "BeH2": linear("H", 1.33, "Be", 1.33, "H"),
    "BeF2": linear("F", 1.38, "Be", 1.38, "F"),
    "BeCl2": linear("Cl", 1.80, "Be", 1.80, "Cl"),
    "BF3": pyramidal("B", "F", 1.31, 120.0),
    "BCl3": pyramidal("B", "Cl", 1.74, 120.0),
    "BH3NH3": pyramidal("B", "H", 1.22, 113.0) + [("N", (0.0, 0.0, 1.66))],
    "CH3F": methyl_x("F", 1.38),
    "CF4": tetrahedral("C", "F", 1.32),
    "NF3": pyramidal("N", "F", 1.37, 102.2),
    "OF2": bent("O", "F", 1.41, 103.1),
    "FHF- (bifluoride)": linear("F", 1.14, "H", 1.14, "F"),
    # noble gases (bound or computed complexes)
    "HArF": linear("H", 1.33, "Ar", 1.97, "F"),
    "HeH3+ (linear)": linear("H", 0.93, "He", 0.93, "H"),
    "NeH2O (vdW, approx.)": [("Ne", (0.0, 0.0, 3.25))] + bent("O", "H", 0.96, 104.5),
    "ArHCl (vdW, approx.)": linear("Ar", 2.65, "H", 1.27, "Cl"),
    # Na, Mg, Al, Si, P, S, Cl, K, Ca
    "NaOH": linear("Na", 1.95, "O", 0.96, "H"),
    "Na2Cl2": rhombic_dimer("Na", "Cl", 2.53, 102.0),
    "Na2O": linear("Na", 1.97, "O", 1.97, "Na"),
    "MgF2": linear("F", 1.77, "Mg", 1.77, "F"),
    "MgCl2": linear("Cl", 2.18, "Mg", 2.18, "Cl"),
    "Mg(CH3)2 (heavy atoms)": linear("C", 2.13, "Mg", 2.13, "C"),
    "AlH3": pyramidal("Al", "H", 1.58, 120.0),
    "AlCl3": pyramidal("Al", "Cl", 2.06, 120.0),
    "AlF3": pyramidal("Al", "F", 1.63, 120.0),
    "SiH4": tetrahedral("Si", "H", 1.48),
    "SiF4": tetrahedral("Si", "F", 1.55),
    "SiCl4": tetrahedral("Si", "Cl", 2.02),
    "SiH3Cl": tetrahedral("Si", ["Cl", "H", "H", "H"], [2.05, 1.48, 1.48, 1.48]),
    "PH3": pyramidal("P", "H", 1.42, 93.5),
    "PF3": pyramidal("P", "F", 1.57, 97.8),
    "PCl3": pyramidal("P", "Cl", 2.04, 100.3),
    "PF5": trigonal_bipyramid("P", "F", 1.58, 1.53),
    "P4": regular_tetrahedron("P", 2.21),
    "H2S": bent("S", "H", 1.336, 92.1),
    "SO2": bent("S", "O", 1.431, 119.5),
    "SF6": octahedral("S", "F", 1.564),
    "CS2": linear("S", 1.553, "C", 1.553, "S"),
    "SCl2": bent("S", "Cl", 2.01, 102.8),
    "CH3Cl": methyl_x("Cl", 1.785),
    "CCl4": tetrahedral("C", "Cl", 1.766),
    "Cl2O": bent("O", "Cl", 1.70, 110.9),
    "ClF3": [("Cl", (0.0, 0.0, 0.0)), ("F", (1.598, 0.0, 0.0)),
             ("F", (1.698 * math.cos(math.radians(87.5)), 1.698 * math.sin(math.radians(87.5)), 0.0)),
             ("F", (1.698 * math.cos(math.radians(87.5)), -1.698 * math.sin(math.radians(87.5)), 0.0))],
    "KOH": linear("K", 2.21, "O", 0.96, "H"),
    "K2Cl2": rhombic_dimer("K", "Cl", 2.83, 95.0),
    "KF-HF (approx.)": linear("K", 2.17, "F", 1.60, "H"),
    "CaF2": bent("Ca", "F", 2.10, 155.0),
    "CaCl2": linear("Cl", 2.48, "Ca", 2.48, "Cl"),
    "Ca(OH)2": linear("H", 0.95, "O", 2.02, "Ca", 2.02, "O", 0.95, "H"),
    "CaO-H2O (approx.)": [("Ca", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.82)), ("O", (0.0, 0.0, -2.40)),
                          ("H", (0.76, 0.0, -2.98)), ("H", (-0.76, 0.0, -2.98))],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()
    out = []
    for name, atoms in MOLECULES.items():
        xyz = np.array([p for _, p in atoms], dtype=float) * BOHR_PER_ANGSTROM
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2) + np.eye(len(xyz)) * 1e9
        assert d.min() > 1.0, (name, d.min())
        out.append({"name": name, "Z": [Z[s] for s, _ in atoms], "xyz": xyz.round(6).tolist()})
    args.output.write_text(json.dumps(out, indent=1))
    present = sorted({z for m in out for z in m["Z"]})
    missing = sorted(set(range(1, 21)) - set(present))
    print(f"{len(out)} molecules -> {args.output}; elements {present}; missing {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
