# core-matrices — STO one-electron matrices on the GPU

`sto-build-core-matrices` computes, for a plan (geometry + STO basis, `docs/plan-format.md`), the
one-electron matrices over normalized real STOs:

- `S` (overlap), `T` (kinetic), `V_ne` (nuclear attraction), `H_core = T + V_ne`;
- the dipole integrals `dipole_x/y/z` = `<mu|x_k|nu>`, origin (0, 0, 0), bohr;
- with the plan option `x2c`, `W` = `<grad mu|V_ne|grad nu>` for the scalar X2C Hamiltonian
  (`docs/methods/scalar-x2c.md`).

```sh
sto-build-core-matrices plan.json core.h5
# backend=cuda n_atoms=3 N=7 wall_time=0.412s
```

Exit status: 0 ok, 2 usage, 3 no CUDA device, 1 any other failure. The `qe-sto-integrals` driver
runs it for you and copies the matrices into its result file.

## Method

- **Grid pass (GPU).** Space is divided between the atoms (`grid_math.hpp`), and each share is
  integrated on the atom's own grid: Gauss-Legendre panels in r fitted to the atom
  (`quadrature.cpp`) times a Lebedev rule. Points are generated on the device, negligible ones
  are dropped, and V_ne, the dipoles and the overlap that corrects them are accumulated as
  cuBLAS DGEMMs over batches of the rest (deterministic, no atomics).
- **S and T** are not taken from the grid:
  - both STOs on one atom: the Gamma-function closed form (any l);
  - on two different atoms: Mulliken's closed form in prolate spheroidal coordinates, expanded so
    that no sum cancels (`docs/methods/two-centre-overlap-kinetic.md`).
- What stays on the grid: V_ne (three-centre terms have no closed form over STOs) and the
  two-centre dipole integrals. For same-centre dipole pairs the `X_k S` part uses the exact
  overlap, `<mu|x_k|nu> = X_k S_exact + <mu|x_k - X_k|nu>`.

Grid options come from the plan's `"options"` object: `radial_order` 14, `panel_width` 0.9,
`angular_points` 3470, `tail_exponent` 30, `point_tolerance` 1e-15 (defaults; `docs/options.md`).

## Accuracy

- S and T: exact to ~1e-13 (two-centre closed form vs an independent converged quadrature;
  same-centre closed form).
- V_ne and the dipoles: `docs/accuracy.md`. Shifting a molecule by t changes the dipole matrices by
  exactly t S (to 1e-13).

## Speed

A100 PCIe 40 GB, dipoles included: 0.2 s for molecules of a few atoms, 2.8 s for caffeine (24 atoms, N = 260)
and 6.1 s for dodecane (38 atoms, N = 310), both with a DZP set. With one 64 x 22 x 48 x 96 grid for every atom
they took 17 and 32 s.

## Output (`core.h5`)

Datasets `S`, `T`, `V_ne`, `H_core`, `dipole_x`, `dipole_y`, `dipole_z` (N x N, float64), `W` on request, and
`center_ids`, `center_elements`, `center_coordinates` (bohr), `orbital_center_ids`, `orbital_n`,
`orbital_l`, `orbital_m`, `orbital_alphas`, `orbital_norms`; attributes `format_name`
(`sto_core_matrices_cpp`), `format_version` (1), `metadata_json`.

## Tests

`ctest -R core_matrices`: Gauss-Legendre nodes, Lebedev rules, real spherical harmonics, the
same-centre closed forms, ten two-centre S/T reference cases (tilted axes, a zeta = 5.1 core, d and
f, n = 5, R up to 11 bohr) at 1e-13 + 1e-12|I|, and the grid pass on the host and on the GPU: V_ne and
the dipoles of an iodine-hydrogen pair with exponents up to 300 against closed forms, V_ne and W of a
three-atom molecule against converged values (`tests/make_w_reference.py`), and both for a radon atom with
exponents up to 10000 against closed forms.
