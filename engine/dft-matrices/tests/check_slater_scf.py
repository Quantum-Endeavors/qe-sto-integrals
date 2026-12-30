#!/usr/bin/env python3
"""Self-consistent Kohn-Sham energies over Slater functions, against PySCF.

    python check_slater_scf.py PROGRAM [--molecule NAME] [--backend host] [--grid small] [--functional NAME ...] [--result R.h5]

PROGRAM is sto-dft-matrices; one process (`--serve`) builds all matrices of all functionals. PySCF runs the
self-consistency cycle twice: once with its own integrals and grid, every Slater function expanded in many Gaussians, and
once with no atoms and no grid, reading J, K and V_xc from the program. Molecules with unpaired electrons are done with
UKS. Without --result, the two-electron integrals come from the same expansion (so no GPU is needed); with it, they come
from a result file of `qe-sto-integrals run --long-range 0.3 water.json` (`--write-input water.json` writes that input). Needs pyscf, scipy and h5py.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
from pyscf import ao2mo, dft, gto, lib
from scipy.special import gamma

FUNCTIONALS = {"pbe": "pbe", "pbe0": "pbe0", "b3lyp": "b3lyp", "r2scan": "r2scan", "wb97m-v": "wb97m_v"}
OMEGA = 0.3
# made-up exponents
SHELLS = {
    "H": [(1, 0, 1.25), (2, 1, 1.3)],
    "N": [(1, 0, 6.4), (2, 0, 1.5), (2, 0, 2.3), (2, 1, 1.4), (2, 1, 2.8)],
    "O": [(1, 0, 7.4), (2, 0, 1.75), (2, 0, 2.7), (2, 1, 1.6), (2, 1, 3.3)],
    "V": [(1, 0, 22.3), (2, 0, 8.4), (3, 0, 3.7), (4, 0, 1.4), (2, 1, 9.4), (3, 1, 3.4), (4, 1, 1.3), (3, 2, 1.7), (3, 2, 4.0)],
}
# bohr, and the number of unpaired electrons
MOLECULES = {
    "water": ([("O", (0.0, 0.0, 0.22)), ("H", (0.0, 1.43, -0.88)), ("H", (0.0, -1.43, -0.88))], 0),
    "nh2": ([("N", (0.0, 0.0, 0.27)), ("H", (0.0, 1.52, -0.93)), ("H", (0.0, -1.52, -0.93))], 1),
    "o2": ([("O", (0.0, 0.0, 1.14)), ("O", (0.0, 0.0, -1.14))], 2),
    "vo": ([("V", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 3.0))], 3),
}


def expansion(n, l, zeta, terms):
    """Least-squares fit of the normalized r^(n-1) exp(-zeta r) by r^l times Gaussians: [exponent, coefficient]."""
    exps = np.geomspace(3e4, 0.027, terms) * zeta**2
    r = np.geomspace(1e-5, 40, 4000) / zeta
    w = np.sqrt(np.gradient(np.log(r)) * r**3)
    target = (2 * zeta) ** (n + 0.5) / np.sqrt(gamma(2 * n + 1)) * r ** (n - 1) * np.exp(-zeta * r)
    norm = np.sqrt(2 * (2 * exps) ** (l + 1.5) / gamma(l + 1.5))
    matrix = norm * r[:, None] ** l * np.exp(-exps * r[:, None] ** 2)
    c, *_ = np.linalg.lstsq(matrix * w[:, None], target * w, rcond=1e-13)
    print(f"  expansion n={n} l={l} zeta={zeta}: rms error {np.linalg.norm((matrix @ c - target) * w):.1e}")
    return [[float(a), float(b)] for a, b in zip(exps, c, strict=True)]


def expand(atoms, terms, unpaired=0):
    """The molecule in PySCF, the engine's functions (atom, n, l, m, zeta) in the engine's order, and where PySCF
    (all s, then p, d ... as x, y, z) has them."""
    symbols = {symbol for symbol, _ in atoms}
    basis = {s: [[l, *expansion(n, l, z, terms)] for n, l, z in SHELLS[s]] for s in symbols}
    mol = gto.M(atom=atoms, unit="bohr", basis=basis, spin=unpaired, verbose=0)
    functions, order = [], []
    for a, (symbol, _) in enumerate(atoms):
        first = [mol.ao_loc_nr()[b] for b in range(mol.nbas) if mol.bas_atom(b) == a]
        starts = dict(zip(sorted(SHELLS[symbol], key=lambda s: s[1]), first, strict=True))
        for n, l, zeta in sorted(SHELLS[symbol]):
            for m in range(-l, l + 1):
                functions.append((a, n, l, m, zeta))
                offset = {-1: 1, 0: 2, 1: 0}[m] if l == 1 else m + l
                order.append(starts[n, l, zeta] + offset)
    return mol, functions, np.array(order)


def write_result(path, mol, functions, order, integrals=(("eri", 0.0), ("eri_lr", OMEGA))):
    """What the program reads from a result file, with all integrals from the expansion."""
    n = len(functions)

    def reorder(matrix):
        return matrix[np.ix_(order, order)]

    with h5py.File(path, "w") as f:
        f["geometry/Z"] = mol.atom_charges().astype("i4")
        f["geometry/coordinates"] = mol.atom_coords()
        for k, name in enumerate(("atom", "n", "l", "m")):
            f[f"basis/{name}"] = np.array([x[k] for x in functions], "i4")
        f["basis/zeta"] = np.array([x[4] for x in functions])
        f["S"], f["T"] = reorder(mol.intor("int1e_ovlp")), reorder(mol.intor("int1e_kin"))
        f["H"] = f["T"][...] + reorder(mol.intor("int1e_nuc"))
        for name, omega in integrals:
            with mol.with_range_coulomb(omega):
                dense = ao2mo.restore(1, mol.intor("int2e", aosym="s8"), n)[np.ix_(order, order, order, order)]
            i, j = np.tril_indices(n)
            pairs = dense[i, j][:, i, j]
            f[name] = pairs[np.tril_indices(len(i))]
            if omega:
                f[name].attrs["omega"] = omega


def kohn_sham(mol, functional, unpaired, electrons=None):
    """RKS or UKS; `electrons` for a molecule without atoms."""
    if electrons is not None:
        mol.nelectron, mol.spin = electrons, unpaired
    return (dft.UKS if unpaired else dft.RKS)(mol, xc=FUNCTIONALS[functional])


def split_spins(density, electrons, unpaired):
    """The closed-shell starting density as those of alpha and beta electrons."""
    alpha = (electrons + unpaired) / 2
    return np.array([density * alpha / electrons, density * (electrons - alpha) / electrons]) if unpaired else density


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program", nargs="?")
    ap.add_argument("--molecule", choices=MOLECULES, default="water")
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--grid", default="medium")
    ap.add_argument("--functional", action="append", choices=FUNCTIONALS)
    ap.add_argument("--terms", type=int, default=26, help="Gaussians per Slater function")
    ap.add_argument("--reference-grid", type=int, nargs=2, default=(120, 434), help="PySCF's grid; r2scan needs 200 974")
    ap.add_argument("--result", type=Path)
    ap.add_argument("--write-input", type=Path)
    args = ap.parse_args()
    geometry, unpaired = MOLECULES[args.molecule]
    if args.write_input:
        atoms = [{"element": s, "x": x, "y": y, "z": z} for s, (x, y, z) in geometry]
        shells = {s: [{"n": n, "l": l, "zeta": z} for n, l, z in SHELLS[s]] for s in dict(geometry)}
        args.write_input.write_text(json.dumps({"geometry": {"units": "bohr", "atoms": atoms}, "basis": {"shells": shells}}))
        return

    mol, functions, order = expand(geometry, args.terms, unpaired)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        result = args.result
        if result is None:
            result = tmp / "result.h5"
            write_result(result, mol, functions, order)
        with h5py.File(result) as f:
            S, H = f["S"][...], f["H"][...]
            assert np.array_equal(f["basis/m"][...], [x[3] for x in functions])

        server = subprocess.Popen([args.program, "--serve", "--backend", args.backend], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)

        def request(**fields):
            server.stdin.write(json.dumps(fields) + "\n")
            server.stdin.flush()
            reply = json.loads(server.stdout.readline())
            if not reply["ok"]:
                raise SystemExit(reply["error"])
            return reply

        out = str(tmp / "out.h5")
        request(command="open", molecule="m", result=str(result))
        request(command="starting_density", molecule="m", output=out)
        with h5py.File(out) as f:
            start = split_spins(f["density"][...], mol.nelectron, unpaired)
        back = np.argsort(order)
        worst = 0.0
        for name in args.functional or FUNCTIONALS:
            native = kohn_sham(mol, name, unpaired)
            native.grids.atom_grid, native.grids.prune, native.conv_tol = tuple(args.reference_grid), None, 1e-10
            native.nlcgrids.atom_grid, native.nlcgrids.prune = (60, 194), None
            reference = native.kernel(dm0=start[..., back[:, None], back] if unpaired else None)  # the same state

            empty = gto.M(verbose=0)  # no atoms: this side computes no integrals and builds no grid
            empty.incore_anyway = True
            mf = kohn_sham(empty, name, unpaired, mol.nelectron)
            mf.energy_nuc = lambda *_: mol.energy_nuc()
            mf.get_hcore, mf.get_ovlp, mf.conv_tol = (lambda *_: H), (lambda *_: S), 1e-9
            seconds, loads = [], []

            def get_veff(_mol=None, dm=None, *_args, name=name, mf=mf, seconds=seconds, loads=loads, **_kwargs):
                with h5py.File(tmp / "density.h5", "w") as f:
                    f["density"] = mf.make_rdm1() if dm is None else np.asarray(dm)
                reply = request(command="build", molecule="m", functional=name, grid=args.grid,
                                density=str(tmp / "density.h5"), output=out)
                seconds.append(reply["exchange_seconds"] + reply["grid_seconds"])
                loads.append(reply["load_seconds"])
                with h5py.File(out) as f:
                    return lib.tag_array(f["veff"][...], ecoul=f.attrs["energy_coulomb"], exc=f.attrs["energy_xc"], vj=None, vk=None)

            mf.get_veff = get_veff
            energy = mf.kernel(dm0=start)
            worst = max(worst, abs(energy - reference))
            print(f"{name:8s} {energy:.8f}  PySCF {reference:.8f}  difference {energy - reference:+.1e}  "
                  f"{mf.cycles} cycles, {np.mean(seconds):.3f} s per matrix after {sum(loads):.3f} s of loading, converged {mf.converged and native.converged}", flush=True)
        server.stdin.close()
        server.wait()
    print(f"largest difference {worst:.1e} Eh")


if __name__ == "__main__":
    main()
