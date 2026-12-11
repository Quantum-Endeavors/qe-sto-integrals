# Plan format

The JSON document `sto-build-core-matrices`, `ft_eri` and `gto-eri-gpu blocks` read.
`qe-sto-integrals plan input.json` prints the one it would run.

```json
{
  "n_basis_functions": 7, "n_pairs": 28, "n_slots": 406, "packing": "canonical-8fold-v1",
  "centers": [{"center_id": 0, "element": 8, "coordinates": [0.0, 0.0, 0.221]}, ...],
  "orbitals": [{"orbital_index": 0, "center_id": 0, "n": 1, "l": 0, "m": 0, "zeta": 7.66}, ...],
  "options": {"lmax": 34, "k_max": 40.0, ...}
}
```

- `centers`: coordinates in bohr; `element` is Z.
- `orbitals`: one entry per function in the order of `conventions.md`, `zeta` (or `alpha`) in
  bohr⁻¹. The functions of a shell must be consecutive with `m = −l … l`.
- `n_basis_functions`, `n_pairs`, `n_slots`: optional cross-checks.
- `options`: the program's result-defining options. `ft_eri` takes `lmax`, `k_max`, `k_scale`,
  `k_nodes`, `projection_n_u`, `radial_panels`, `radial_order`, `tail_exponent`,
  `becke_iterations` and rejects unknown names; `sto-build-core-matrices` takes `radial_panels`,
  `radial_order`, `angular_n_u`, `angular_n_phi`, `tail_exponent`, `becke_iterations`. The two
  therefore get separate plan files with the same centres and orbitals.

`ft_eri` records `definition_sha256`, the SHA-256 of the canonical JSON of the plan's definition
(centres, orbitals, result-defining options), in its output.
