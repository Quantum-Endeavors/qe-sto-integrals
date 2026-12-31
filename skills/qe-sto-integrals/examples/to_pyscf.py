"""RHF in PySCF on qe-sto-integrals integrals (an example to adapt).

PySCF never sees the basis functions: it gets S, H and the 8-fold packed ERIs directly, so its own
orbital ordering conventions do not matter. Needs `pip install pyscf h5py`.

    python to_pyscf.py result.h5 [charge]
"""

import sys

import h5py
import numpy as np
from pyscf import gto, scf


def main(path, charge=0):
    with h5py.File(path, "r") as f:
        S = f["S"][...]
        H = f["H_x2c" if "H_x2c" in f else "H"][...]  # after `run --x2c`: the scalar relativistic Hamiltonian
        eri = f["eri"][...]  # 8-fold packed, exactly PySCF's "s8" layout
        Z = f["geometry/Z"][...]
        R = f["geometry/coordinates"][...]
    n = S.shape[0]
    e_nuc = sum(Z[a] * Z[b] / np.linalg.norm(R[a] - R[b]) for a in range(len(Z)) for b in range(a))

    mol = gto.M()
    mol.nelectron = int(Z.sum()) - charge
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    # On mf, not mol: at verbose >= 4, gto.M() has already stored a nuclear repulsion of zero.
    mf.energy_nuc = lambda *args: e_nuc
    mf.get_hcore = lambda *args: H
    mf.get_ovlp = lambda *args: S
    mf._eri = eri
    mf.init_guess = "1e"
    mf.kernel(dm0=None)
    print(f"N = {n}, E(RHF) = {mf.e_tot:.10f} Eh")
    return mf


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
