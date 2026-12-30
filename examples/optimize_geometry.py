#!/usr/bin/env python3
"""Geometry optimization with density-functional theory: PySCF and geomeTRIC lead, the GPU computes.

    python optimize_geometry.py input.json --functional r2scan -o optimized.json
    python optimize_geometry.py radical.json --unpaired-electrons 1 -o optimized.json
    python optimize_geometry.py heavy.json --x2c -o optimized.json

input.json is what `qe-sto-integrals run` reads; optimized.json is the same with the optimized geometry, ready for
a run with four-index integrals. At every geometry the engine computes the integrals, the Kohn-Sham matrices and the
forces; PySCF only mixes and diagonalizes. pbe and r2scan need no four-index integrals, which saves most of the time.
The other functionals take the faster, less accurate integrals (--accuracy geometry-step) on the way, and the full ones
for the energy and forces reported at the optimized geometry.

Needs pyscf, geometric, h5py and scipy.
"""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.linalg
from pyscf import dft, gto, lib
from pyscf.geomopt import as_pyscf_method, geometric_solver

LONG_RANGE = {"wb97m-v": 0.3}
WITHOUT_ERIS = ("pbe", "r2scan")


class Engine:
    """Energy and forces of one molecule at any geometry."""

    def __init__(self, document, functional, grid, unpaired, x2c, scratch):
        self.x2c = x2c  # the scalar relativistic Hamiltonian; elements beyond calcium need it
        self.unpaired = unpaired  # alpha minus beta electrons; above 0 the density and the matrix are pairs, alpha and beta
        self.document, self.functional, self.grid, self.scratch = document, functional, grid, scratch
        self.program = subprocess.Popen(["sto-dft-matrices", "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.orbitals = None  # the occupied ones of the last geometry, a list with one entry or with alpha and beta
        self.last = None  # energy and forces
        self.steps = 0

    def request(self, command, **fields):
        self.program.stdin.write(json.dumps({"command": command, "molecule": "mol", **fields}) + "\n")
        self.program.stdin.flush()
        reply = json.loads(self.program.stdout.readline())
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply

    def close(self):
        self.program.stdin.close()
        self.program.wait()

    def with_geometry(self, coordinates):
        atoms = [{**a, "x": x, "y": y, "z": z}
                 for a, (x, y, z) in zip(self.document["geometry"]["atoms"], coordinates.tolist(), strict=True)]
        return {**self.document, "geometry": {**self.document["geometry"], "units": "bohr", "atoms": atoms}}

    def energy_and_forces(self, coordinates, accuracy="geometry-step"):
        paths = {name: str(self.scratch / name) for name in ("input.json", "result.h5", "density.h5", "potential.h5")}
        start = time.monotonic()
        Path(paths["input.json"]).write_text(json.dumps(self.with_geometry(coordinates)))
        integrals = ["--no-eri"] if self.functional in WITHOUT_ERIS else []
        if self.functional in LONG_RANGE:
            integrals = ["--long-range", str(LONG_RANGE[self.functional])]
        if self.functional not in WITHOUT_ERIS:
            integrals += ["--accuracy", accuracy]
        if self.x2c:
            integrals.append("--x2c")
        run = subprocess.run(["qe-sto-integrals", "run", paths["input.json"], "-o", paths["result.h5"], *integrals],
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"the integrals failed:\n{run.stderr[-2000:]}")
        integral_seconds = time.monotonic() - start

        with h5py.File(paths["result.h5"]) as f:
            S, H, Z = f["S"][...], f["H_x2c" if self.x2c else "H"][...], f["geometry/Z"][...]
        self.request("open", result=paths["result.h5"])
        electrons = int(Z.sum())
        if self.orbitals is None:
            self.request("starting_density", output=paths["density.h5"])
            with h5py.File(paths["density.h5"]) as f:
                density = f["density"][...]
            if self.unpaired:  # shared out between alpha and beta electrons
                alpha = (electrons + self.unpaired) / (2 * electrons)
                density = np.array([alpha * density, (1 - alpha) * density])
        else:  # the last orbitals, orthonormal again
            orthonormal = [C @ scipy.linalg.inv(scipy.linalg.sqrtm(C.T @ S @ C)).real for C in self.orbitals]
            density = np.array([C @ C.T for C in orthonormal]) if self.unpaired else 2 * orthonormal[0] @ orthonormal[0].T

        mol = gto.M(verbose=0)  # no atoms
        mol.nelectron, mol.spin, mol.incore_anyway = electrons, self.unpaired, True
        nuclei = sum(Z[i] * Z[j] / np.linalg.norm(coordinates[i] - coordinates[j]) for i in range(len(Z)) for j in range(i))
        mf = dft.UKS(mol) if self.unpaired else dft.RKS(mol)
        mf.energy_nuc = lambda *_: nuclei
        mf.get_hcore, mf.get_ovlp, mf.conv_tol, mf.conv_tol_grad = (lambda *_: H), (lambda *_: S), 1e-9, 1e-5
        matrices = 0

        def write(dm):
            with h5py.File(paths["density.h5"], "w") as f:
                f["density"] = dm

        def get_veff(_mol=None, dm=None, *_args, **_kwargs):
            nonlocal matrices
            matrices += 1
            write(mf.make_rdm1() if dm is None else np.asarray(dm))
            reply = self.request("build", functional=self.functional, grid=self.grid, density=paths["density.h5"], output=paths["potential.h5"])
            with h5py.File(paths["potential.h5"]) as f:
                return lib.tag_array(f["veff"][...], ecoul=reply["energy_coulomb"], exc=reply["energy_xc"], vj=None, vk=None)

        mf.get_veff = get_veff
        energy = mf.kernel(dm0=density)
        if not mf.converged:
            raise RuntimeError("the self-consistency cycle did not converge")
        spins = zip(mf.mo_coeff, mf.mo_occ, strict=True) if self.unpaired else [(mf.mo_coeff, mf.mo_occ)]
        self.orbitals = [C[:, occupations > 0] for C, occupations in spins]
        write(mf.make_rdm1())
        scf_seconds = time.monotonic() - start - integral_seconds
        reply = self.request("forces", functional=self.functional, grid=self.grid, density=paths["density.h5"])
        self.request("close")
        forces = np.array(reply["forces"])
        self.steps += 1
        print(json.dumps({"step": self.steps, "energy": energy, "largest_force": round(float(abs(forces).max()), 6),
                          "net_force": reply["net_force"], "exchange_grid_error": reply.get("exchange_grid_error"),
                          "matrices": matrices, "seconds": {"integrals": round(integral_seconds, 2), "scf": round(scf_seconds, 2),
                                                            "forces": round(reply["force_seconds"], 2)}}), flush=True)
        self.last = energy, forces
        return self.last


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("--functional", default="r2scan", choices=("pbe", "r2scan", "pbe0", "b3lyp", "wb97m-v"))
    ap.add_argument("--grid", default="medium")
    ap.add_argument("--unpaired-electrons", type=int, default=0, help="1 for a radical, 2 for a triplet, ... (unrestricted Kohn-Sham)")
    ap.add_argument("--x2c", action="store_true", help="scalar relativistic; needed beyond calcium. Never mix its energies with the others")
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()
    document = json.loads(args.input.read_text())
    atoms = document["geometry"]["atoms"]
    unit = 1.0 if document["geometry"].get("units", "bohr") == "bohr" else 1.0 / lib.param.BOHR
    coordinates = np.array([[a["x"], a["y"], a["z"]] for a in atoms]) * unit
    with tempfile.TemporaryDirectory(dir=args.output.resolve().parent) as scratch:
        engine = Engine(document, args.functional, args.grid, args.unpaired_electrons, args.x2c, Path(scratch))
        # PySCF's molecule only carries the atoms to geomeTRIC
        start = gto.M(atom=[(a["element"], r) for a, r in zip(atoms, coordinates, strict=True)], unit="bohr", basis="sto-3g",
                      spin=args.unpaired_electrons, verbose=0)

        def energy_and_gradient(mol):
            energy, forces = engine.energy_and_forces(mol.atom_coords())
            return energy, -forces

        converged, optimized = geometric_solver.kernel(as_pyscf_method(start, energy_and_gradient), maxsteps=args.max_steps)
        args.output.write_text(json.dumps(engine.with_geometry(optimized.atom_coords()), indent=1))
        steps = engine.steps
        if args.functional not in WITHOUT_ERIS:
            engine.energy_and_forces(optimized.atom_coords(), accuracy="full")
        energy, forces = engine.last
        engine.close()
    print(json.dumps({"converged": bool(converged), "steps": steps, "energy": energy,
                      "largest_force": round(float(abs(forces).max()), 6), "output": str(args.output)}))
    return 0 if converged else 1


if __name__ == "__main__":
    raise SystemExit(main())
