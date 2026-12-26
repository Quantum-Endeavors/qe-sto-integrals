# STO electron-repulsion integrals: supplementary data

Supplementary data for W. Chen, L. Silberman, U. Segal and C. Greif, *Fourier Transform-Based
Computation of Two-Electron Four-Center Coulomb Repulsion Integrals* (arXiv:2610.12608, revised
for the International Journal of Quantum Chemistry).

## Conventions

- Normalized STOs: `chi = N r^(n-1) exp(-zeta r) S_lm(theta, phi)`, with `N = (2 zeta)^(n+1/2) / sqrt((2n)!)`.
- `S_lm` are real spherical harmonics, normalized on the unit sphere, with no Condon-Shortley
  phase.
  - l = 1: m = -1, 0, 1 are y, z, x.
  - l = 2: m = -2..2 are xy, yz, z^2, xz, x^2-y^2.
- Integrals are in chemists' notation `(ij|kl)`, in hartree. Coordinates are in bohr inside the
  HDF5 files and in angstrom in the JSON inputs. Exponents are in bohr^-1.

## Files

| file | content |
|---|---|
| `inputs/eo_dzp_eq.json` | ethylene oxide, ADF DZP basis, HF/cc-pVTZ geometry from CCCBDB |
| `inputs/eo_dzp_stretched.json` | the same, with both C-O bonds stretched to 1.600 A |
| `inputs/table1_zeta1.json` | the functions of Table 1 (zeta = 1; centers at x = 0, 1, 2, 3 bohr) |
| `integrals/eo_dzp_eq.h5`, `integrals/eo_dzp_stretched.h5` | all one- and two-electron integrals (65 functions, 2,301,585 unique ERIs) |
| `integrals/table1_zeta1.h5` | all real-harmonic integrals over the Table 1 functions |
| `table1_zeta1_complex.json` | Table 1 in the complex-harmonic convention, with the reference and Ref. [9] values |
| `eo_dzp_eri_sample.csv` | the 13,995 sampled integrals compared with the Gaussian-expansion reference (Tables 2 and 3) |
| `eo_dzp_eq.sample.json`, `eo_dzp_stretched.sample.json` | the same samples, with shell quartets and timing |
| `eo_dzp_eq.validate.json`, `eo_dzp_stretched.validate.json` | 200 random four-center shell blocks per geometry vs the reference |
| `sweep.json` | the convergence study (Table 4) |
| `gto_expansion_rhf_eo_dzp_eq.jsonl` | RHF energies with N even-tempered Gaussians per STO (Table 5) |
| `figure1/*.run.json` | the timings of Figure 1 |

## HDF5 layout

- `S`, `T`, `V`, `H = T + V`: overlap, kinetic, nuclear attraction and core Hamiltonian,
  `(nbf, nbf)`.
- `dipole`: dipole integrals, `(3, nbf, nbf)`.
- `eri`: the unique ERIs, in the 8-fold packed order used by PySCF's `ao2mo` "s8" layout.
  - Pair index: `ij = i(i+1)/2 + j` for `i >= j`.
  - Integral index: `ijkl = ij(ij+1)/2 + kl` for `ij >= kl`.
- `basis/{atom,n,l,m,zeta,norm,index}`: one entry per function.
- `geometry/Z`, `geometry/coordinates` (bohr).
- `meta` (attributes): engine version, numerical options, timing, and the exact-pass reports.

Example: the RHF energy with PySCF.

```python
import h5py, numpy as np
from pyscf import gto, scf
f = h5py.File("eo_dzp_eq.h5")
Z, R = f["geometry/Z"][...], f["geometry/coordinates"][...]
mol = gto.M(); mol.nelectron = int(Z.sum()); mol.incore_anyway = True
e_nuc = sum(Z[a]*Z[b]/np.linalg.norm(R[a]-R[b]) for a in range(len(Z)) for b in range(a))
mf = scf.RHF(mol)
mf.energy_nuc = lambda *a: e_nuc   # on mf, not mol: at verbose >= 4 a function set on mol is ignored
mf.get_hcore = lambda *a: f["H"][...]; mf.get_ovlp = lambda *a: f["S"][...]
mf._eri = f["eri"][...]
print(mf.kernel())   # -152.867711658
```
