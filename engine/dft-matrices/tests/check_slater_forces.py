#!/usr/bin/env python3
"""Forces at self-consistency over Slater functions, and a geometry optimization with them.

    python check_slater_forces.py PROGRAM [--molecule NAME] [--backend host] [--grid medium] [--functional NAME ...] [--optimize]

PROGRAM is sto-dft-matrices. The molecule is one of check_slater_scf.py, distorted: water, or the radical NH2; its integrals come from the same
expansion in Gaussians, so no GPU is needed. PySCF runs the self-consistency cycles without atoms or grid.

1. The forces against differences of the total energy, whose Coulomb and exchange parts come from the four-index
   integrals: nothing the two have in common is approximate, except the functional's grid.
2. For functionals without exact exchange: the same forces without four-index integrals.
3. With --optimize, instead of these: geomeTRIC's geometry from these forces against the one from PySCF's own energies and gradients in the
   expanded basis. Without four-index integrals where the functional allows it.

Needs pyscf, geometric, scipy and h5py.
"""

import argparse
import contextlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
from check_slater_scf import FUNCTIONALS, OMEGA, expand, kohn_sham, split_spins, write_result
from pyscf import gto, lib
from pyscf.geomopt import as_pyscf_method, geometric_solver

# symbols, bohr, and the number of unpaired electrons
MOLECULES = {
    "water": (("O", "H", "H"), np.array([[0.05, 0.0, 0.18], [0.1, 1.55, -0.95], [-0.1, -1.35, -0.75]]), 0),
    "nh2": (("N", "H", "H"), np.array([[0.05, 0.0, 0.22], [0.1, 1.64, -1.0], [-0.1, -1.44, -0.8]]), 1),
}
HYBRIDS = ("pbe0", "b3lyp", "wb97m-v")


class Program:
    def __init__(self, path, backend, grid, scratch, symbols, unpaired):
        self.process = subprocess.Popen([path, "--serve", "--backend", backend], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True)
        self.grid, self.scratch, self.builds, self.molecules = grid, scratch, 0, {}
        self.symbols, self.unpaired = symbols, unpaired

    def request(self, **fields):
        self.process.stdin.write(json.dumps(fields) + "\n")
        self.process.stdin.flush()
        reply = json.loads(self.process.stdout.readline())
        if not reply["ok"]:
            raise SystemExit(reply["error"])
        return reply

    def result(self, coordinates, integrals):
        """The molecule and its result file. The functionals share the integrals of a geometry."""
        key = (np.asarray(coordinates).tobytes(), integrals)
        if key not in self.molecules:
            with contextlib.redirect_stdout(io.StringIO()):
                mol, functions, order = expand(list(zip(self.symbols, coordinates, strict=True)), 26, self.unpaired)
            path = str(self.scratch / f"result{len(self.molecules)}.h5")
            write_result(path, mol, functions, order, integrals)
            self.molecules[key] = mol, path
        return self.molecules[key]

    def solve(self, coordinates, functional, with_eri):
        """Total energy, forces and the reply to the force request, at self-consistency."""
        long_range = (("eri_lr", OMEGA),) if functional == "wb97m-v" else ()
        mol, result = self.result(coordinates, ((("eri", 0.0),) if with_eri else ()) + long_range)
        density, out = str(self.scratch / "density.h5"), str(self.scratch / "out.h5")
        self.request(command="open", molecule="m", result=result)
        self.request(command="starting_density", molecule="m", output=out)
        with h5py.File(out) as f, h5py.File(result) as r:
            start, S, H = split_spins(f["density"][...], mol.nelectron, self.unpaired), r["S"][...], r["H"][...]
        empty = gto.M(verbose=0)
        empty.incore_anyway = True
        mf = kohn_sham(empty, functional, self.unpaired, mol.nelectron)
        mf.energy_nuc = lambda *_: mol.energy_nuc()
        mf.get_hcore, mf.get_ovlp, mf.conv_tol, mf.conv_tol_grad = (lambda *_: H), (lambda *_: S), 1e-11, 1e-6

        def write(dm):
            with h5py.File(density, "w") as f:
                f["density"] = dm

        def get_veff(_mol=None, dm=None, *_args, **_kwargs):
            write(mf.make_rdm1() if dm is None else np.asarray(dm))
            self.builds += 1
            self.request(command="build", molecule="m", functional=functional, grid=self.grid, density=density, output=out)
            with h5py.File(out) as f:
                return lib.tag_array(f["veff"][...], ecoul=f.attrs["energy_coulomb"], exc=f.attrs["energy_xc"], vj=None, vk=None)

        mf.get_veff = get_veff
        energy = mf.kernel(dm0=start)
        assert mf.converged
        write(mf.make_rdm1())
        reply = self.request(command="forces", molecule="m", functional=functional, grid=self.grid, density=density)
        assert abs(reply["energy_total"] - energy) < 1e-8
        self.request(command="close", molecule="m")
        return energy, np.array(reply["forces"]), reply


def distances(r):
    return np.array([np.linalg.norm(r[i] - r[j]) for i, j in ((0, 1), (0, 2), (1, 2))]) * lib.param.BOHR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("--molecule", choices=MOLECULES, default="water")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--grid", default="medium")
    ap.add_argument("--functional", action="append", choices=FUNCTIONALS)
    ap.add_argument("--optimize", action="store_true")
    args = ap.parse_args()
    symbols, coordinates, unpaired = MOLECULES[args.molecule]
    with tempfile.TemporaryDirectory() as tmp:
        program = Program(args.program, args.backend, args.grid, Path(tmp), symbols, unpaired)
        for name in args.functional or ("pbe", "r2scan"):
            hybrid = name in HYBRIDS
            if not args.optimize:
                _, forces, reply = program.solve(coordinates, name, True)
                h, worst = 0.02, 0.0
                for atom, axis in ((0, 1), (1, 1), (1, 2), (2, 0)):
                    energies = []
                    for step in (h, -h, 2 * h, -2 * h):
                        moved = coordinates.copy()
                        moved[atom, axis] += step
                        energies.append(program.solve(moved, name, True)[0])
                    slope = (8 * (energies[0] - energies[1]) - (energies[2] - energies[3])) / (12 * h)
                    worst = max(worst, abs(forces[atom, axis] + slope))
                line = f"{name:8s} against energy differences {worst:.1e} Eh/bohr, net force {reply['net_force']:.1e}"
                if not hybrid:
                    line += f", without four-index integrals {abs(program.solve(coordinates, name, False)[1] - forces).max():.1e}"
                print(line, flush=True)
                continue

            program.builds, geometries = 0, []

            def energy_and_forces(mol, name=name, hybrid=hybrid, geometries=geometries):
                geometries.append(mol.atom_coords())
                energy, f, _ = program.solve(mol.atom_coords(), name, hybrid)
                return energy, -f  # PySCF asks for the gradient

            start = gto.M(atom=list(zip(symbols, coordinates, strict=True)), unit="bohr", basis="sto-3g", spin=unpaired, verbose=0)
            converged, ours = geometric_solver.kernel(as_pyscf_method(start, energy_and_forces), maxsteps=50)
            mol = expand(list(zip(symbols, coordinates, strict=True)), 26, unpaired)[0]
            native = kohn_sham(mol, name, unpaired)
            native.grids.atom_grid, native.nlcgrids.atom_grid, native.conv_tol = (99, 590), (50, 194), 1e-10
            gradients = native.nuc_grad_method()
            gradients.grid_response = True
            _, reference = geometric_solver.kernel(gradients, maxsteps=50)
            a, b = distances(ours.atom_coords()), distances(reference.atom_coords())
            print(f"{name:8s} optimized (converged {converged}): {len(geometries)} geometries, {program.builds} matrices, distances "
                  f"{np.round(a, 5)} A, PySCF's {np.round(b, 5)}, largest difference {abs(a - b).max():.1e} A", flush=True)
        program.process.stdin.close()
        program.process.wait()


if __name__ == "__main__":
    main()
