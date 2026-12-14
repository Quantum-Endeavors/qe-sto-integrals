"""Inputs for the runtime figure: n-alkanes, benzene, water, ethylene oxide and caffeine, all in the ADF DZP
basis (exponents copied from examples/caffeine_dzp.json; O and H as in inputs/eo_dzp_eq.json).

Alkanes are idealized all-trans zig-zag chains (C-C 1.53 A, C-H 1.09 A, tetrahedral angles); benzene is a
regular hexagon (C-C 1.39 A, C-H 1.09 A). The geometries only set the workload size for the timing figure.

    python make_figure_inputs.py inputs/figure
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAFFEINE = json.load(open(HERE.parent / "examples" / "caffeine_dzp.json"))
BASIS = CAFFEINE["basis"]
TET = math.radians(109.4712)


def atoms_json(atoms):
    return {"units": "angstrom",
            "atoms": [{"element": e, "x": round(float(x), 6), "y": round(float(y), 6), "z": round(float(z), 6)}
                      for e, (x, y, z) in atoms]}


def alkane(n, cc=1.53, ch=1.09):
    half = TET / 2
    carbons = [np.array([i * cc * math.sin(half), (i % 2) * cc * math.cos(half), 0.0]) for i in range(n)]
    atoms = [("C", c) for c in carbons]
    z = np.array([0.0, 0.0, 1.0])
    for i, c in enumerate(carbons):
        nbrs = [carbons[j] - c for j in (i - 1, i + 1) if 0 <= j < n]
        if n == 1:  # methane
            dirs = [np.array(d) / math.sqrt(3) for d in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
        else:
            if len(nbrs) == 1:  # terminal carbon: a phantom in-plane neighbour continues the zig-zag
                b = nbrs[0] / np.linalg.norm(nbrs[0])
                phantom = np.array([-b[0], b[1], 0.0])  # mirror across the y axis keeps the tetrahedral angle
                h_in = phantom / np.linalg.norm(phantom)
                nbrs = nbrs + [phantom * cc]
            else:
                h_in = None
            u = [v / np.linalg.norm(v) for v in nbrs]
            bis = -(u[0] + u[1])
            bis /= np.linalg.norm(bis)
            a = math.acos(-1 / 3) / 2  # half the H-C-H angle
            dirs = [bis * math.cos(a) + z * math.sin(a), bis * math.cos(a) - z * math.sin(a)]
            if h_in is not None:
                dirs.append(h_in)
        atoms += [("H", c + ch * d) for d in dirs]
    return atoms


def benzene(cc=1.39, ch=1.09):
    atoms = []
    for k in range(6):
        t = k * math.pi / 3
        u = np.array([math.cos(t), math.sin(t), 0.0])
        atoms.append(("C", cc * u))
        atoms.append(("H", (cc + ch) * u))
    return atoms


def check(atoms):
    xyz = np.array([p for _, p in atoms])
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) + 10 * np.eye(len(xyz))
    assert d.min() > 1.0, f"atoms too close: {d.min():.3f} A"


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mols = {f"alkane_C{n}H{2 * n + 2}": alkane(n) for n in (1, 2, 4, 6, 8)}
    mols["benzene"] = benzene()
    for name, atoms in mols.items():
        check(atoms)
        json.dump({"geometry": atoms_json(atoms), "basis": BASIS}, open(out / f"{name}_dzp.json", "w"), indent=1)
    for name, src in (("water_dzp", HERE.parent / "examples" / "water_dzp.json"),
                      ("ethylene_oxide_dzp", HERE / "inputs" / "eo_dzp_eq.json"),
                      ("caffeine_dzp", HERE.parent / "examples" / "caffeine_dzp.json")):
        (out / f"{name}.json").write_text(src.read_text())
    for p in sorted(out.glob("*.json")):
        d = json.load(open(p))
        nbf = sum(sum(2 * s["l"] + 1 for s in d["basis"]["shells"][a["element"]]) for a in d["geometry"]["atoms"])
        print(f"{p.stem:28s} atoms {len(d['geometry']['atoms']):3d}  functions {nbf:4d}  unique ERIs {nbf*(nbf+1)//2*(nbf*(nbf+1)//2+1)//2:,}")


if __name__ == "__main__":
    main(sys.argv[1])
