# ft-eri — STO two-electron integrals on the GPU

`ft_eri` turns a plan (geometry + STO basis, `docs/plan-format.md`) into every unique two-electron
integral (ERI) of the molecule, in one program on one GPU:

1. the pair densities' momentum-space representation (the canonical bond-frame pair cache) is
   **generated on the device** and never written to disk;
2. `engine/eri`'s CUDA contraction runs on it (transformed Filon rule in momentum, bond-frame
   coupling; `docs/methods/canonical-filon-contraction.md`);
3. optionally, the omitted momentum tail `[K, inf)` is added (rational-Filon nodes, or the
   Taylor-model library `engine/taylor-tail`);
4. as the tensor is written, one-, two- and (optionally) (AA|BC) three-centre entries are
   overwritten with exact values (`docs/methods/`).

Most users should not call `ft_eri` directly: the `qe-sto-integrals` driver
picks the options, runs it together with the one-electron matrices and writes one HDF5 result
file. Call `ft_eri` when you need its knobs.

```sh
ft_eri plan.json -c data/legendre/legendre_coefficients_L34.h5 -o eri.h5 --progress \
       [--three-centre exact|off] [--tail-nodes 12 | --tail-model tail_tables_v1.bin]
```

## Options

The **result-defining** numerical options live in the plan's `"options"` object (so they are part
of the plan's definition hash and recorded in the output): `lmax`, `k_max`, `k_scale`, `k_nodes`,
`projection_n_u`, `radial_panels`, `radial_order`, `tail_exponent`, `becke_iterations`.
`-c` must name the Legendre coefficient file for the plan's `lmax` (`data/legendre/`, L34 and L38
ship; `tools/tables/generate_legendre_coefficients.py` makes others).

Command-line flags:

| flag | default | what |
|---|---|---|
| `-c`, `--coefficients` (or `FT_ERI_COEFFICIENTS`) | — | Legendre coupling coefficients for the plan's `lmax` |
| `-o`, `--output` | `eri_packed.h5` | packed ERI file |
| `--progress` | off | `progress: i/N tasks` lines on stderr |
| `--one-centre exact\|off` | exact | overwrite one-centre entries with the closed form |
| `--two-centre exact\|off` | exact | overwrite two-centre entries (l <= 3; pairs with g keep the contraction) |
| `--three-centre exact\|off` | off | overwrite (AA\|BC) entries with the Becke-potential pass (GPU) |
| `--tail-nodes M` | 0 | rational-Filon tail with `M` nodes beyond `k_max` (12 recommended) |
| `--tail-model TABLES.bin` | — | Taylor-model tail (l <= 3, zeta <= 0.62 `k_max`); `--tail-degree D` (6) |
| `--contraction-tolerance E` | 0 | what the contraction may leave out of an entry by dropping angular degrees that are too small to matter (`docs/methods/canonical-filon-contraction.md`, section 5a); 0 = every degree |
| `--values-into FILE:DATASET` | — | write the ERIs, in the order of `docs/result-format.md`, as a new dataset of that HDF5 file instead of into the output file |
| `--device-memory-mb M` | what is free | the contraction plans with at most this much GPU memory (to try a smaller GPU) |
| `--output-host` / `--output-device` / `--output-chunk-mb M` | automatic | where the tensor accumulates when it does not fit on the GPU (below) |
| `--threads T`, `--streams S`, `--max-columns N`, `--k-chunk N` | automatic | resources; never change values |
| `--no-profile`, `--profile-generation`, `--no-pipeline`, `--host-moments` | | performance diagnostics |
| `--tail-beta-cap`, `--tail-phase`, `--tail-moment-phase`, `--tail-k-break-factor`, `--tail-seed`, `--tail-transform`, `--shift-on` | | rational-Filon / Taylor-tail tuning (`docs/methods/momentum-tail-rational-filon.md`, `engine/taylor-tail/README.md`) |

stdout carries machine-readable report lines (`ONE_CENTRE ...`, `TWO_CENTRE ...`,
`THREE_CENTRE ...`, tail lines); `eri_output.hpp` documents them.

## Output

One HDF5 file, format `fourier_sto_packed_eris` v1 (`engine/eri/include/fourier_sto/eri_output.hpp`
documents every dataset): `eri/values` holds the M(M+1)/2 unique values in packed pair order,
M = N(N+1)/2, and `lookup/pair_index_lut` maps an orbital pair to its packed pair index. The file
also carries the plan definition, its SHA-256 and the exact-overwrite counts.

## Memory

If the packed tensor fits on the GPU beside the contraction's smallest workspaces, it stays there.
Otherwise each task's matrix is copied back and scattered into host memory (one pass; needs host
RAM of about 1.25x the tensor), or, when that does not fit either, the tensor is built in device
chunks (repeating the tasks that reach each chunk). All three placements give bitwise identical
values. The contraction's own task matrices always stay on the GPU; they scale with the number of
functions on the largest atom times N.

## Build

Built from the repository root (`docs/building.md`); needs CUDA 12.x, cuBLAS, HDF5 >= 2.0 (C++
API), a BLAS, nlohmann_json and a C++23 compiler (GCC 13).

## Tests

`ctest -R ft_eri`: the rational-Filon tail rule against its Python reference
(`tests/data/tail_rule_reference.json`), the plan definition hash, and on a GPU the device moment
table and the tail samples of `tests/plans/water_dzp.json`. `tests/tailref/` is the independent
Python reference of the tail rule and exact STO transforms; `run_tail_stress.py`,
`tail_rotation_check.py` and `tail_generation_convergence.py` are study scripts.
