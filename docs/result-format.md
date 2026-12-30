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
| `/W`, `/H_x2c` | [N, N] float64 | only with `run --x2c`: `<grad mu|V|grad nu>`, and the scalar relativistic Hamiltonian to use in place of `/H` (`methods/scalar-x2c.md`); attributes `speed_of_light`, `method` |
| `/dipole` | [3, N, N] float64 | `<mu|x|nu>`, `<mu|y|nu>`, `<mu|z|nu>`, origin (0,0,0) |
| `/eri` | [M(M+1)/2] float64 | unique ERIs at `slot_index(i, j, k, l)`. Absent with `run --no-eri` |
| `/eri_lr` | as `/eri` | only with `run --long-range OMEGA`: the ERIs of erf(ω r12)/r12, same order; attributes `omega` (bohr⁻¹), `operator` |

`/meta` attributes: `format` (`qe-sto-integrals-result`), `format_version` (1), `engine_version`,
`convention_version` (1, `conventions.md`), `units`, `eri_index` (`slot_index`),
`n_basis_functions`, `n_unique_eris`, `created_utc`, `input_sha256`, `options_json` (the engine
options used, `options.md`), `exact_reports_json` (how many entries each exact pass replaced),
`timing_json` (below), and `eri_*` attributes copied from the engine (`eri_definition_sha256`, the
exact pass modes and counts).

`timing_json` (wall seconds; also the `timing` object of `qe-sto-integrals run`'s JSON summary):

| key | meaning |
|---|---|
| `total_seconds` | the whole run |
| `core_seconds` | one-electron matrices (S, T, V, H, dipoles) |
| `eri_seconds` | the ERI step, all of it: the contraction plus what the exact passes added |
| `eri_contraction_seconds` | `eri_seconds` minus every pass's `added_seconds` |
| `eri_lr_seconds` | the long-range ERIs (only with `--long-range`) |
| `write_seconds` | writing this file |
| `exact_passes` | per pass (`one_centre`, `two_centre`, `three_centre`): `mode` (`exact`/`off`), `entries` (ERIs it overwrote with exact values), `seconds` (its own compute time), `added_seconds` (how much it lengthened the ERI step) |

The two- and three-centre passes run in the background while the contraction runs, so their
`seconds` can be much larger than their `added_seconds`; the one-centre pass runs inline (the two
are equal). The three-centre pass runs only when the molecule has a zeta above 25 or an f shell (`options.md`);
otherwise its `mode` is `off` and `entries` 0.

The file is written as `<name>.partial` and renamed when complete, so a file with the final name is
always whole.

## Long-range ERIs

`qe-sto-integrals run input.json -o result.h5 --long-range 0.3` also computes the ERIs of
erf(ω r12)/r12, which range-separated hybrid functionals need for their long-range exchange (ω = 0.3 is
ωB97M-V's). ω is in bohr⁻¹, from 0.1 to 0.5. They double the size of the result file. The short-range
ERIs, erfc(ω r12)/r12, are `/eri` − `/eri_lr`. `/eri` is the same with or without the option.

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

### Using the integrals in PySCF

PySCF never sees the basis functions: give it S, H and the packed ERIs directly. `/eri` is already in
PySCF's 8-fold `s8` layout, so it goes into `mf._eri` unchanged.

```python
from pyscf import gto, scf

mol = gto.M()                       # no atoms, no basis: PySCF only needs the electron count
mol.nelectron = int(Z.sum()) - charge
mol.incore_anyway = True            # use mf._eri, never recompute
mf = scf.RHF(mol)
mf.energy_nuc = lambda *a: e_nuc    # from /geometry (bohr); set it on mf, not on mol (see below)
mf.get_hcore = lambda *a: H
mf.get_ovlp = lambda *a: S
mf._eri = eri                       # f["eri"][...]
mf.init_guess = "1e"                # needed: the default guess ("minao") builds atoms from mol's basis
mf.kernel()
```

The default initial guess fails because `mol` has no atoms or basis;
`"1e"` diagonalises H in the metric S, which needs nothing else.

Set `energy_nuc` on `mf`, not on `mol`. At `verbose=4` and above, `gto.M()` has already stored a nuclear
repulsion of zero, so a function set on `mol` afterwards is ignored: the SCF still converges, but the
energy lacks the nuclear repulsion.
