# Kohn-Sham forces and geometry optimization

`sto-dft-matrices --serve` (`kohn-sham-matrices.md`) also computes the forces on the atoms for all its functionals:
`pbe`, `r2scan`, `pbe0`, `b3lyp` and `wb97m-v`. Closed-shell and open-shell molecules, also with
the relativistic Hamiltonian of `run --x2c` (then for elements up to radon). `examples/optimize_geometry.py`
optimizes a geometry with them; PySCF runs the self-consistency cycle and geomeTRIC moves the atoms:

```sh
python examples/optimize_geometry.py input.json --functional r2scan -o optimized.json
```

`optimized.json` is the same input with the new coordinates, for example for a run with four-index integrals. For an
open-shell molecule add `--unpaired-electrons`: 1 for a radical, 2 for a triplet. For the relativistic Hamiltonian add `--x2c`; elements
beyond calcium need it.

## Functionals without exact exchange need no four-index integrals

```sh
qe-sto-integrals run input.json -o result.h5 --no-eri
```

leaves out `/eri`, which is by far the most expensive part. For `pbe` and `r2scan` the Coulomb matrix then comes from
the density on the integration grid. Everything else works as described in `kohn-sham-matrices.md`, except `--parts`.
When a result file has `/eri`, the Coulomb matrix always comes from it.

## The request

```
{"command": "forces", "molecule": "a", "functional": "r2scan", "density": "density.h5"}
```

`grid` is optional (`medium`). Send the density of the converged calculation: the forces are the derivative of the
energy only there. Their error is proportional to what is left of the orbital gradient, so converge it to about 1e-5
(`conv_tol_grad` in PySCF). The reply:

| field | content |
|---|---|
| `forces` | one row x, y, z per atom, Eh/bohr; the gradient of the energy is their negative |
| `energy_total` | with nuclear repulsion; the other energies are those of `build` |
| `net_force` | the largest component of the sum over all atoms. It would be zero with exact integration |
| `exchange_grid_error` | functionals with exact exchange: the exchange energy on the grid of the forces minus the one from the integrals, Eh |
| `load_seconds`, `matrix_seconds`, `force_seconds` | time for bringing the molecule onto the GPU, for the matrix the forces start from, and for the forces |

To make room, the program may take integrals off the GPU for the forces. The next matrix loads them again.

## Method

With D fixed and W = D F D / 2 (F is the Kohn-Sham matrix; for open shells W = D_α F_α D_α + D_β F_β D_β), the energy's derivative has these parts. None needs
derivatives of four-index integrals.

- **Kinetic energy and overlap**, tr D dT − tr W dS: differences of eighth order of the closed forms.
- **Electrostatics**: attraction by the nuclei and repulsion between the electrons are integrated together on the
  grid. The derivative of a nucleus' potential is integrated by parts: ∫ρ ∂V_A/∂R_A = ∫∇ρ V_A. The potential of the
  electrons comes from Becke's method (J. Chem. Phys. 88, 2547 and 89, 2993 (1988)): the density is cut into one piece per atom,
  each is expanded in spherical harmonics, and Poisson's equation is solved for every one of them. The pieces are cut with a sharper step than
  the weights of the grid, and midway between the atoms, which makes the energy about ten times more accurate.
- **Exchange-correlation**: the exact derivative of the energy on the grid, which moves with the atoms. Leaving out
  the motion costs little for a GGA, but 1e-4 Eh/bohr for r²SCAN. VV10 likewise, on its own grid.
- **Exact exchange**: Σ_ij ∫ψ_i ψ_j V_ij, where V_ij is the potential of the product of two occupied orbitals,
  computed like that of the density. The fractions of full-range and long-range exchange enter that
  potential, so ωB97M-V costs no more than PBE0. For open shells the sum runs over the pairs of each spin. This grid is smaller than the one for the functional:

| `grid` | grid for exact exchange, points per atom before pruning |
|---|---|
| `coarse`, `small` | 50 × 302 |
| `medium` | 75 × 434 |
| `heavy`, `fine`, `ultrafine` | 100 × 770 |

Only the forces use exact exchange from the grid. The matrices and energies use the four-index integrals.

**Relativistic Hamiltonian.** When the result file has `/H_x2c`, the forces, `energy_total` and the starting density belong to
it. No new integrals are needed. H_x2c is a function of S, T, V and W, so

    d tr(D H_x2c) = tr(P_S dS) + tr(P_T dT) + tr(P_V dV) + tr(P_W dW)

where one backward pass through the matrix algebra gives the four matrices P (`x2c.cpp`). P_T and P_S replace D and
part of W in the differences of T and S. V with the density itself stays in the electrostatics, where it cancels against
the electrons' potential far from the nuclei, and the rest, V with P_V − D and W with P_W, is integrated on the same grid as
if it were a functional of the density and of the kinetic energy density.

## Time

On an A100 with 40 GB, seconds, `medium` grid, an earlier DZP basis with as many functions as QE-DZP-V2:

| | caffeine, 24 atoms, N = 260 | dodecane, 38 atoms, N = 310 |
|---|---|---|
| one matrix: `pbe`, `r2scan` with `/eri` | 0.10, 0.17 | 0.16, 0.34 |
| one matrix: `pbe`, `r2scan` without `/eri` | 0.42, 0.49 | 0.75, 0.91 |
| one matrix: `pbe0`, `b3lyp`, `wb97m-v` | 0.11, 0.11, 0.29 | 0.18, 0.19, 0.57 |
| forces: `pbe`, `r2scan` | 1.1 (0.7 without `/eri`) | 2.4 (1.7 without `/eri`) |
| forces: `pbe0`, `b3lyp`, `wb97m-v` | 7.2, 7.1, 7.4 | 13.7, 13.6, 14.1 |

Caffeine's radical cation, an open shell, takes 1.3 s for the forces of `pbe` and `r2scan` and 12.6 to 12.9 s for those of the hybrids.

Whole optimizations with `examples/optimize_geometry.py` on the same machine:

| | steps | seconds per step | of it integrals, self-consistency cycle, forces |
|---|---|---|---|
| caffeine, `pbe` (`run --no-eri`) | 8 | 22 | 16, 3 to 9, 0.8 |
| caffeine, `pbe0` (`run --accuracy geometry-step`) | 10 | 43 | 33, 2 to 4, 7 |
| water, `pbe0` and `wb97m-v` | 4 | 2 | 1.3 and 1.7, 0.2, 0.2 |

The hybrids then take one more calculation with full accuracy at the final geometry. For caffeine it changed the energy by
5e-9 Eh.

## Accuracy

Water, distorted, in Slater functions, at self-consistency on the `medium` grid: the forces of all five functionals agree
with differences of the total energy to 8e-7 Eh/bohr. There the Coulomb and exchange energies come from four-index integrals.
Without `/eri` the forces of `pbe` and `r2scan` change by 2e-7. For the radical NH₂ the differences are at most 5e-7 (`tests/check_slater_forces.py`). An optimization of water with `pbe` on the `small` grid
ends within 3e-5 Å of the distances PySCF finds with its own gradients.

For larger molecules the grid sets the error. The largest difference to the forces on the `fine` grid, Eh/bohr:

| | caffeine, `small` | caffeine, `medium` | dodecane, `small` | dodecane, `medium` |
|---|---|---|---|---|
| `pbe` | 7e-5 | 1.7e-5 | 2.8e-5 | 1.1e-5 |
| `r2scan` | 8e-5 | 2.5e-5 | 3.8e-5 | 1.4e-5 |
| `pbe0` | 9e-5 | 1.6e-5 | 2.8e-5 | 9e-6 |
| `b3lyp` | 7e-5 | 1.6e-5 | 2.2e-5 | 9e-6 |
| `wb97m-v` | 7e-5 | 2.7e-5 | 4.2e-5 | 8e-6 |

**Heavy atoms** (`run --x2c`), made-up basis sets, `medium` grid, on an A100 (`tests/check_heavy_atoms.py`): the force on a
hydrogen atom against differences of the self-consistent total energy, and the largest difference of any force to the `ultrafine` grid, Eh/bohr:

| | TeH₂ (N = 73), energy differences | TeH₂, `ultrafine` | PbH₄ with a 1s of ζ = 10000 (N = 83), `ultrafine` |
|---|---|---|---|
| `pbe` (without `/eri`) | 9.1e-6 | 3.9e-5 | 2e-7 |
| `r2scan` (without `/eri`) | 8.5e-6 | 6.2e-5 | 2.5e-5 |
| `pbe0` | 2.4e-6 | 3.6e-5 | 8e-7 |
| `b3lyp` | 2e-7 | 3.5e-5 | 8e-7 |
| `wb97m-v` | 1.7e-6 | 3.5e-5 | 2.3e-6 |

For the radical TeH `pbe0` agrees with energy differences to 6e-7. The error that is left on `medium` sits on the heavy atom, where
`net_force` shows it (4e-5 for TeH₂). PbH₄ is symmetric, which hides that part.

Iodobenzene (N = 178), `medium` against `fine`: 6e-5 for `pbe`, `pbe0`, `b3lyp` and `wb97m-v`, 1.5e-4 for `r2scan`. Against energy
differences: 2.4e-6 for `pbe0`, 2.5e-5 for `r2scan`. Integrals take 1.7 s without `/eri`, 55 s with it and 68 s with long range,
one self-consistency cycle 2 to 4 s, the forces 0.5 s (`pbe`, `r2scan`) and 2.7 s (the others).

TeH₂ optimized with geomeTRIC from a distorted start: 10 steps with `r2scan` (about 1.5 s each) and with `wb97m-v` (about 5.5 s each).

geomeTRIC's default stops at a largest force of 4.5e-4, so `medium` is enough for it.

The grid for exact exchange was chosen from this table: caffeine, all of exact exchange (`pbe0` takes a quarter of it)
and the long-range part alone (ω = 0.3), against 125 × 974 points per atom before pruning
(`selftest/measure_exchange_forces`):

| points per atom | full, Eh/bohr | s | long range, Eh/bohr | s |
|---|---|---|---|---|
| 30 × 194 | 1.4e-3 | 1.1 | 3.0e-4 | 1.1 |
| 50 × 302 (`small`) | 2.7e-4 | 2.5 | 3.4e-5 | 2.0 |
| 50 × 434 | 9e-5 | 4.2 | 1.3e-5 | 2.7 |
| 75 × 434 (`medium`) | 6e-5 | 6.2 | 1.2e-5 | 4.1 |
| 75 × 590 | 2.6e-5 | 9.9 | 4e-6 | 5.7 |
| 100 × 770 (`fine`) | 9e-6 | 24.7 | 1.3e-6 | 11.0 |

The angular points matter most. Dodecane needs less: 9e-5 with 50 × 302 and 1.1e-5 with 75 × 434 points. After an optimization, `net_force` and `exchange_grid_error` show whether a molecule needs
the `fine` grid. In a symmetric molecule `net_force` vanishes on any grid and says nothing.
