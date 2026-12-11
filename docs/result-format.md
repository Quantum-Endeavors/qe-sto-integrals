# Result file

`qe-sto-integrals run` writes one HDF5 file:

| path | shape, type | content |
|---|---|---|
| `/meta` | attributes | see below |
| `/geometry/Z` | [n_atoms] int32 | atomic numbers |
| `/geometry/coordinates` | [n_atoms, 3] float64 | bohr |
| `/basis/index` | [N] int32 | 0 … N−1 |
| `/basis/atom` | [N] int32 | atom of each function (0-based, input order) |
| `/basis/n`, `/basis/l`, `/basis/m` | [N] int32 | quantum numbers |
| `/basis/zeta` | [N] float64 | exponent, bohr⁻¹ |
| `/basis/norm` | [N] float64 | radial normalization `N_n(zeta)` |
| `/S`, `/T`, `/V`, `/H` | [N, N] float64 | overlap, kinetic, nuclear attraction, T + V |
| `/dipole` | [3, N, N] float64 | `<mu|x|nu>`, `<mu|y|nu>`, `<mu|z|nu>`, origin (0,0,0) |
| `/eri` | [M(M+1)/2] float64 | unique ERIs at `slot_index(i, j, k, l)`; 1-D chunks of 2²⁰ values |

`/meta` attributes: `format` (`qe-sto-integrals-result`), `format_version` (1), `engine_version`,
`convention_version` (1, `conventions.md`), `units`, `eri_index` (`slot_index`),
`n_basis_functions`, `n_unique_eris`, `created_utc`, `input_sha256`, `options_json` (the engine
options used, `options.md`), `exact_reports_json` (how many entries each exact pass replaced),
`timing_json`, and `eri_*` attributes copied from the engine (`eri_definition_sha256`, the exact
pass modes and counts).

The file is written as `<name>.partial` and renamed when complete, so a file with the final name is
always whole.

## Reading it

```python
import h5py, numpy as np

def pair(a, b):
    a, b = max(a, b), min(a, b)
    return a * (a + 1) // 2 + b

with h5py.File("result.h5") as f:
    S, H = f["S"][...], f["H"][...]
    eri = f["eri"]                       # read lazily; f["eri"][...] loads everything
    v = eri[pair(pair(0, 1), pair(2, 3))]   # (0 1|2 3)
```

To get a dense `N⁴` array for a small molecule, see `skills/qe-sto-integrals/examples/read_result.py`;
for PySCF, `examples/to_pyscf.py`.
