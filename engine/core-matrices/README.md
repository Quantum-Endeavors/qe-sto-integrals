# core-matrices — STO one-electron matrices on the GPU

`sto-build-core-matrices` computes, for a plan (geometry + STO basis, `docs/plan-format.md`), the
one-electron matrices over normalized real STOs:

- `S` (overlap), `T` (kinetic), `V_ne` (nuclear attraction), `H_core = T + V_ne`;
- the dipole integrals `dipole_x/y/z` = `<mu|x_k|nu>`, origin (0, 0, 0), bohr.

```sh
sto-build-core-matrices plan.json core.h5
# backend=cuda n_atoms=3 N=7 wall_time=0.412s
```

Exit status: 0 ok, 2 usage, 3 no CUDA device, 1 any other failure. The `qe-sto-integrals` driver
runs it for you and copies the matrices into its result file.

## Method

- **Grid pass (GPU).** A Becke multi-centre partition with per-atom radial x angular product
  grids (Gauss-Legendre panels in r, Gauss-Legendre x uniform in (cos theta, phi)), generated on
  the device in batches; S, T, V_ne and the dipoles are accumulated as cuBLAS DGEMMs over the
  batches (deterministic, no atomics). T uses the exact closed-form STO Laplacian.
- **Same-centre overwrite.** Entries with both STOs on one atom are replaced by the
  Gamma-function closed form (any l).
- **Two-centre overwrite.** S and T entries on two different atoms are replaced by Mulliken's
  closed form in prolate spheroidal coordinates, expanded so that no sum cancels
  (`docs/methods/two-centre-overlap-kinetic.md`).
- What stays on the grid: V_ne (three-centre terms have no closed form over STOs) and the
  two-centre dipole integrals. For same-centre dipole pairs the `X_k S` part uses the exact
  overlap, `<mu|x_k|nu> = X_k S_exact + <mu|x_k - X_k|nu>`.

The radial panels are equal except the first, which is halved towards the nucleus until it resolves
the molecule's largest exponent.

Grid options come from the plan's `"options"` object: `radial_panels` 64, `radial_order` 22,
`angular_n_u` 48, `angular_n_phi` 96, `tail_exponent` 30, `becke_iterations` 3 (defaults).

## Accuracy

- S and T: exact to ~1e-13 (two-centre closed form vs an independent converged quadrature;
  same-centre closed form).
- V_ne: the 48x96 angular grid converges tr(D V_ne) and its slope in the nuclear positions;
  24x48 left ~0.6-0.85 mEh unconverged on a 45-atom molecule (lactose). Shifting a molecule by t
  changes the dipole matrices by exactly t S (to 1e-13).

## Speed

V100, lactose with a DZP set (45 atoms, N = 455): 12 s including the dipoles; benzene TZP 0.4 s.

## Output (`core.h5`)

Datasets `S`, `T`, `V_ne`, `H_core`, `dipole_x`, `dipole_y`, `dipole_z` (N x N, float64), and
`center_ids`, `center_elements`, `center_coordinates` (bohr), `orbital_center_ids`, `orbital_n`,
`orbital_l`, `orbital_m`, `orbital_alphas`, `orbital_norms`; attributes `format_name`
(`sto_core_matrices_cpp`), `format_version` (1), `metadata_json`.

## Tests

`ctest -R core_matrices` (host): Gauss-Legendre nodes, real spherical harmonics, the same-centre
closed forms and ten two-centre S/T reference cases (tilted axes, a zeta = 5.1 core, d and f,
n = 5, R up to 11 bohr) at 1e-13 + 1e-12|I|.
