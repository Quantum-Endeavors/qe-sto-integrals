#!/usr/bin/env python3
"""Time and accuracy of the forces on a GPU, at self-consistency.

    python measure_forces.py PROGRAM RESULT.h5 [--functional NAME ...] [--grids small,medium,fine] [--density DIR]

RESULT.h5 comes from `qe-sto-integrals run --long-range 0.3`. For every functional the program prints the time per
matrix and for the forces, the difference to the forces on the last of the grids for the same density and, for
functionals without exact exchange, to those without four-index integrals. --density keeps the densities.

Needs pyscf, h5py and numpy.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np
from measure_serve import FUNCTIONALS, Server
from pyscf import dft, gto, lib


def solve(server, name, result, functional, grid, scratch):
    """Writes the self-consistent density; returns seconds per matrix and their number."""
    density, out = str(scratch / f"{functional}.h5"), str(scratch / "out.h5")
    with h5py.File(result) as f:
        S, H, Z = f["S"][...], f["H"][...], f["geometry/Z"][...]
    server("starting_density", molecule=name, output=density)
    with h5py.File(density) as f:
        start = f["density"][...]
    mol = gto.M(verbose=0)
    mol.nelectron, mol.incore_anyway = int(Z.sum()), True
    mf = dft.RKS(mol)
    mf.energy_nuc, mf.get_hcore, mf.get_ovlp = (lambda *_: 0.0), (lambda *_: H), (lambda *_: S)
    mf.conv_tol, mf.conv_tol_grad = 1e-9, 1e-6
    seconds = []

    def write(dm):
        with h5py.File(density, "w") as f:
            f["density"] = dm

    def get_veff(_mol=None, dm=None, *_args, **_kwargs):
        write(mf.make_rdm1() if dm is None else np.asarray(dm))
        reply = server("build", molecule=name, functional=functional, grid=grid, density=density, output=out)
        seconds.append(reply["request_seconds"])
        with h5py.File(out) as f:
            return lib.tag_array(f["veff"][...], ecoul=reply["energy_coulomb"], exc=reply["energy_xc"], vj=None, vk=None)

    mf.get_veff = get_veff
    mf.kernel(dm0=start)
    if not mf.converged:
        raise SystemExit(f"{functional} did not converge")
    write(mf.make_rdm1())
    return density, float(np.mean(seconds[1:])), len(seconds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("result", type=Path)
    ap.add_argument("--functional", action="append", choices=FUNCTIONALS)
    ap.add_argument("--grids", default="small,medium,fine")
    ap.add_argument("--density", type=Path)
    args = ap.parse_args()
    grids = args.grids.split(",")
    with tempfile.TemporaryDirectory(dir=args.result.resolve().parent) as tmp:
        tmp = Path(tmp)
        without = tmp / "without.h5"
        with h5py.File(args.result) as a, h5py.File(without, "w") as b:
            for key in a:
                if not key.startswith("eri"):
                    a.copy(key, b)
        server = Server(args.program)
        server("open", molecule="with", result=str(args.result))
        server("open", molecule="without", result=str(without))
        for functional in args.functional or FUNCTIONALS:
            density, per_matrix, matrices = solve(server, "with", args.result, functional, "medium", tmp)
            line = {"molecule": args.result.stem, "functional": functional, "matrices": matrices, "seconds_per_matrix": round(per_matrix, 3)}
            forces = {}
            for grid in reversed(grids):
                server("build", molecule="with", functional=functional, grid=grid, density=density, output=str(tmp / "out.h5"))
                reply = server("forces", molecule="with", functional=functional, grid=grid, density=density)
                forces[grid] = np.array(reply["forces"])
                line[grid] = {"force_seconds": round(reply["force_seconds"], 2), "net_force": float(f"{reply['net_force']:.1e}"),
                              "difference": float(f"{abs(forces[grid] - forces[grids[-1]]).max():.1e}")}
                if "exchange_grid_error" in reply:
                    line[grid]["exchange_grid_error"] = float(f"{reply['exchange_grid_error']:.1e}")
            if functional in ("pbe", "r2scan"):
                other = server("build", molecule="without", functional=functional, grid="medium", density=density, output=str(tmp / "out.h5"))
                other = server("build", molecule="without", functional=functional, grid="medium", density=density, output=str(tmp / "out.h5"))
                reply = server("forces", molecule="without", functional=functional, grid="medium", density=density)
                line["without_eris"] = {"seconds_per_matrix": round(other["request_seconds"], 3), "force_seconds": round(reply["force_seconds"], 2),
                                        "difference": float(f"{abs(np.array(reply['forces']) - forces['medium']).max():.1e}")}
            print(json.dumps(line), flush=True)
            if args.density:
                shutil.copy(density, args.density / f"{args.result.stem}_{functional}.h5")
        server.close()


if __name__ == "__main__":
    main()
