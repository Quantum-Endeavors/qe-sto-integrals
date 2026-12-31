#!/usr/bin/env python3
"""Kohn-Sham calculations of heavy atoms with the scalar relativistic Hamiltonian, on a GPU, with the installed programs.

    python check_heavy_atoms.py integrals|forces|grids MOLECULE ... [--functional NAME ...]

integrals   `run --x2c --long-range 0.3`, then `validate` compares sampled blocks of both sets of ERIs with gto-eri-gpu.
forces      the force on the last hydrogen, along its bond, against differences of the self-consistent total energy.
grids       total energy and forces on `medium`, `heavy` and `fine` against `ultrafine`, and the time of each.

The basis sets are invented and not for production. Needs pyscf and h5py.
"""

import argparse
import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))
from optimize_geometry import Engine  # noqa: E402

FUNCTIONALS = ("pbe", "r2scan", "pbe0", "b3lyp", "wb97m-v")
LIGHT = {"H": [(1, 0, 0.8), (1, 0, 1.4), (2, 1, 1.1)],
         "C": [(1, 0, 5.4), (1, 0, 8.3), (2, 0, 1.2), (2, 0, 2.1), (2, 1, 1.0), (2, 1, 2.5), (3, 2, 1.9)]}


def heavy(z, tight):
    """Two functions for most shells, scaled from element 86, and a tight 1s."""
    shells = [(1, 0, 86), (2, 0, 72), (2, 0, 41), (2, 1, 300), (2, 1, 41), (3, 0, 26), (3, 1, 24), (3, 2, 37), (3, 2, 18), (4, 0, 13),
              (4, 1, 11.5), (4, 2, 10), (4, 3, 14), (4, 3, 6), (5, 0, 6.2), (5, 1, 5.3), (5, 2, 3.5), (6, 0, 2.6), (6, 1, 2.0), (6, 1, 1.2)]
    return [(1, 0, tight), *((n, l, round(zeta * z / 86, 4)) for n, l, zeta in shells)]


TETRAHEDRON = [tuple(3.32 / 3**0.5 * c for c in v) for v in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
# a regular hexagon of carbon, 1.39 A, with iodine 2.10 A and hydrogen 1.09 A outside it
RING = [(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)) for k in range(6)]
IODOBENZENE = [("I", (6.595, 0, 0)), *(("C", (2.627 * x, 2.627 * y, 0)) for x, y in RING),
               *(("H", (4.687 * x, 4.687 * y, 0)) for x, y in RING[1:])]
# atoms in bohr, the heavy atom's shells, unpaired electrons
MOLECULES = {
    "HI": ([("I", (0, 0, 0)), ("H", (0.4, 0.5, 2.97))], heavy(53, 381.0), 0),
    "TeH": ([("Te", (0, 0, 0)), ("H", (0.4, 0.5, 3.07))], heavy(52, 420.0), 1),
    "TeH2": ([("Te", (0, 0, 0)), ("H", (0, 2.213, 2.213)), ("H", (0, -2.3, 2.1))], heavy(52, 420.0), 0),
    "PbH4": ([("Pb", (0, 0, 0)), *(("H", r) for r in TETRAHEDRON)], heavy(82, 10000.0), 0),
    "Te2H2": ([("Te", (0, 0, 0)), ("Te", (0, 0, 5.12)), ("H", (3.13, 0, 0.1)), ("H", (0, 3.13, 5.02))], heavy(52, 420.0), 0),
    "C6H5I": (IODOBENZENE, heavy(53, 381.0), 0),
}


def document(name):
    atoms, shells, _ = MOLECULES[name]
    basis = {symbol: LIGHT.get(symbol, shells) for symbol, _ in atoms}
    return {"geometry": {"units": "bohr", "atoms": [{"element": s, "x": r[0], "y": r[1], "z": r[2]} for s, r in atoms]},
            "basis": {"shells": {s: [{"n": n, "l": l, "zeta": z} for n, l, z in b] for s, b in basis.items()}}}


def check_integrals(name, scratch):
    source, result = scratch / f"{name}.json", scratch / f"{name}.h5"
    source.write_text(json.dumps(document(name)))
    for command in (["run", source, "-o", result, "--x2c", "--long-range", "0.3"],
                    ["validate", result, "--blocks", "60", "--min-centres", "2"]):
        done = subprocess.run(["qe-sto-integrals", *map(str, command)], capture_output=True, text=True)
        try:
            reply = json.loads(done.stdout)
        except ValueError:
            reply = {"error": done.stderr[-400:]}
        keep = ("ok", "n_basis_functions", "timing", "max_abs_diff", "entries", "error")
        line = {k: reply[k] for k in keep if k in reply}
        if "long_range" in reply:
            line["long_range"] = {k: reply["long_range"].get(k) for k in ("max_abs_diff", "entries")}
        print("==", name, command[0], json.dumps(line)[:450], flush=True)


def solve(engine, r):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        energy, forces = engine.energy_and_forces(r, accuracy="full")
    return energy, forces, json.loads(printed.getvalue())


def coordinates(name):
    return np.array([r for _, r in MOLECULES[name][0]], dtype=float)


def check_forces(name, functional, scratch):
    engine, r, h = Engine(document(name), functional, "medium", MOLECULES[name][2], True, scratch), coordinates(name), 0.03
    axis = (r[-1] - r[0]) / np.linalg.norm(r[-1] - r[0])
    _, forces, reply = solve(engine, r)
    energies = []
    for step in (h, -h, 2 * h, -2 * h):
        moved = r.copy()
        moved[-1] += step * axis
        energies.append(solve(engine, moved)[0])
    engine.close()
    slope = (8 * (energies[0] - energies[1]) - (energies[2] - energies[3])) / (12 * h)
    print(f"== {name} {functional} force {forces[-1] @ axis:.7f} against energy differences {forces[-1] @ axis + slope:.1e}, "
          f"net {reply['net_force']:.1e}, exchange {reply['exchange_grid_error']}, matrices {reply['matrices']}, {reply['seconds']}", flush=True)


def check_grids(name, functional, scratch):
    reference = None
    for grid in ("ultrafine", "fine", "heavy", "medium"):
        engine = Engine(document(name), functional, grid, MOLECULES[name][2], True, scratch)
        energy, forces, reply = solve(engine, coordinates(name))
        engine.close()
        if reference is None:
            reference = energy, forces
        print(f"== {name} {functional} {grid} - ultrafine: energy {energy - reference[0]:.1e}, "
              f"forces {abs(forces - reference[1]).max():.1e}; {reply['matrices']} matrices, {reply['seconds']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("integrals", "forces", "grids"))
    ap.add_argument("molecules", nargs="+", choices=MOLECULES)
    ap.add_argument("--functional", action="append", choices=FUNCTIONALS)
    args = ap.parse_args()
    for name in args.molecules:
        for functional in args.functional or (FUNCTIONALS if args.what != "integrals" else (None,)):
            start = time.monotonic()
            with tempfile.TemporaryDirectory() as tmp:
                if args.what == "integrals":
                    check_integrals(name, Path(tmp))
                else:
                    {"forces": check_forces, "grids": check_grids}[args.what](name, functional, Path(tmp))
            print(f"   {time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
