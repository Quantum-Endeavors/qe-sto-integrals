---
name: qe-sto-integrals
description: Compute and use one- and two-electron integrals over Slater-type orbitals (STOs) with the qe-sto-integrals GPU engine or its hosted service; read its HDF5 result files, check them, and feed them to PySCF or other quantum-chemistry code. Use when the user wants STO integrals, ERIs, S/T/V/H matrices or dipole integrals over Slater functions, or mentions qe-sto-integrals.
---

# qe-sto-integrals

Exact and near-exact integrals over Slater-type orbitals: S, T, V (nuclear attraction), H = T + V,
dipole integrals and every unique two-electron integral, written to one HDF5 file.

## When to use it, and what it cannot do

Use it for STO basis sets on molecules of H–Ca. It refuses (with a code, a message and the fix)
anything outside the supported envelope: Z = 1–20, l ≤ 3, l + 1 ≤ n ≤ min(5, l + 4),
0.45 ≤ ζ ≤ 50 bohr⁻¹, N ≤ 1024. It computes integrals only, not SCF energies: run the SCF in the
user's own code (example below).

## Running it

Self-hosted (NVIDIA GPU, compute capability 7.0+, NVIDIA Container Toolkit). Build the image from the
repository first (it is not published to a public registry), then run it:

```sh
git clone https://github.com/Quantum-Endeavors/qe-sto-integrals.git && cd qe-sto-integrals
docker build -t qe-sto-integrals .
docker run --rm --gpus all -v "$PWD:/work" -w /work qe-sto-integrals check input.json
docker run --rm --gpus all -v "$PWD:/work" -w /work qe-sto-integrals run input.json -o result.h5
```

On a new machine, run `qe-sto-integrals selftest` once (exit 0 = the GPU, driver and engine
work; it prints one JSON report). Always `check` first: it validates the input and prints N, the result size
(`8 · M(M+1)/2` bytes, `M = N(N+1)/2`) and the options. Exit status: 0 ok, 2 invalid input,
3 no GPU, 4 out of memory, 5 engine failure. Progress is on stderr; one JSON summary on stdout.

After loading a result, **check your loader**: `qe-sto-integrals validate result.h5` recomputes
random blocks with an independent engine; and compare a few entries you read against
`read_eri`-style direct lookups (examples/read_result.py) before trusting a converter.

## Common traps

- Units: input geometry needs `"units"`; everything in the result is bohr / hartree.
- `/eri` is 8-fold packed: `(i j|k l) = eri[slot_index(i, j, k, l)]`, chemists' notation.
- Orbital order is atoms → shells ascending (n, l, ζ) → m = −l…l; real harmonics have no
  Condon–Shortley phase (p: m = −1, 0, 1 is y, z, x). Use `/basis` rather than recomputing it.
- The ERI tensor grows as N⁴/8: read `/eri` lazily or in slices for large N.

## Input format

<!-- generated from docs/input-format.md -->

```json
{
  "geometry": {
    "units": "angstrom",
    "atoms": [
      {"element": "O", "x": 0.0, "y": 0.0,    "z": 0.117},
      {"element": "H", "x": 0.0, "y": 0.757,  "z": -0.467},
      {"element": 1,   "x": 0.0, "y": -0.757, "z": -0.467}
    ]
  },
  "basis": {
    "shells": {
      "O": [{"n": 1, "l": 0, "zeta": 7.66}, {"n": 2, "l": 0, "zeta": 2.25}, {"n": 2, "l": 1, "zeta": 2.21}],
      "H": [{"n": 1, "l": 0, "zeta": 1.24}]
    }
  }
}
```

- `geometry.units` is required (`angstrom` | `bohr`); there is no default.
- Atoms are a list of `{element, x, y, z}` (symbol or atomic number), **or** `"xyz": "<XYZ text>"`
  (with or without the count and comment lines). With a count line, a comment line (may be empty)
  must follow and then exactly that many atom lines: a file with more or fewer rows than its count,
  or more than one frame, is refused (`XYZ_COUNT_MISMATCH`, `XYZ_MULTIPLE_FRAMES`).
- `basis.shells` gives each element's shells; every atom of an element gets the same shells. Each
  shell stands for its `2l+1` functions.

### The supported envelope

| | supported |
|---|---|
| elements | Z = 1–20 (H–Ca) |
| angular momentum | l ≤ 3 (s, p, d, f) |
| principal quantum number | l + 1 ≤ n ≤ min(5, l + 4) |
| exponents | 0.45 ≤ ζ ≤ 50 bohr⁻¹ |
| size | N ≤ 1024 basis functions |

Inside the envelope every integral class has been measured against independent references
(`accuracy.md`). Anything outside is rejected before any computation, with every problem listed:

```json
{"ok": false, "problems": [
  {"code": "ZETA_OUT_OF_RANGE", "message": "element K (19), shell 4s, zeta 0.38 < 0.45.",
   "fix": "Use exponents in 0.45 <= zeta <= 50 (bohr^-1)."}]}
```

Codes: `INPUT_INVALID`, `GEOMETRY_MISSING`, `GEOMETRY_INVALID`, `GEOMETRY_EMPTY`, `UNITS_MISSING`,
`UNITS_INVALID`, `ELEMENT_UNKNOWN`, `ELEMENT_OUT_OF_RANGE`, `ATOMS_TOO_CLOSE` (< 0.5 bohr),
`BASIS_MISSING`, `BASIS_NAME_UNSUPPORTED`, `BASIS_INVALID`, `BASIS_DUPLICATE_ELEMENT`,
`BASIS_MISSING_ELEMENT`, `L_OUT_OF_RANGE`, `N_OUT_OF_RANGE`, `ZETA_OUT_OF_RANGE`,
`DUPLICATE_SHELL`, `TOO_MANY_BASIS_FUNCTIONS`, `GEOMETRY_TOO_LARGE`, `BASIS_TOO_LARGE`,
`TOO_MANY_PROBLEMS`, `XYZ_COUNT_MISMATCH`, `XYZ_MULTIPLE_FRAMES`.

**Size limits**, checked before anything else so that validating an input stays cheap: at most
1024 atoms (every atom has at least one basis function), an XYZ string of at most 256 KiB, at most
64 `basis.shells` entries and 64 shells per element (unused elements included). At most 50 problems
are listed; the last then says that more were cut. Values quoted in messages are cut to 40
characters.

`qe-sto-integrals check input.json` runs only this validation and prints N, the result size and
the options that would be used.

## Conventions

<!-- generated from docs/conventions.md -->

Every number this engine produces follows the conventions below. Most "the integrals are wrong"
reports turn out to be a mismatch in one of them: check ordering, phases and the packed index
first.

### Units

Atomic units throughout: lengths in **bohr**, energies in **hartree**, exponents in **bohr⁻¹**.
Input geometries must state their units (`angstrom` or `bohr`); angstrom is converted with
1 bohr = 0.529177210903 Å (CODATA 2018).

### Basis functions

A basis function is a normalized real Slater-type orbital

    phi(r) = N_n(zeta) r^(n-1) e^(-zeta r) S_lm(theta, phi)
    N_n(zeta) = (2 zeta)^(n + 1/2) / sqrt((2n)!)

with `r`, `theta`, `phi` measured from the function's own atom.

**Real spherical harmonics `S_lm`** are orthonormal on the sphere and carry **no Condon–Shortley
phase**:

    S_l0  = K_l0 P_l(cos theta)
    S_lm  = sqrt(2) K_lm P_l^m(cos theta) cos(m phi)       m > 0
    S_l-m = sqrt(2) K_lm P_l^m(cos theta) sin(m phi)       m > 0
    K_lm  = sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!)

where `P_l^m(x) = (1-x²)^(m/2) d^m P_l/dx^m` (no `(-1)^m`). So every harmonic is a polynomial in
x, y, z with the sign you would write down by hand:

| l | m = −l … l |
|---|---|
| 1 | y, z, x |
| 2 | xy, yz, 3z²−r², xz, x²−y² (each times its positive normalization) |
| 3 | y(3x²−y²), xyz, y(5z²−r²), z(5z²−3r²), x(5z²−r²), z(x²−y²), x(x²−3y²) |

Programs that number Gaussian functions differently (PySCF, for example, orders p as x, y, z)
need no reordering to run SCF on these integrals, since S, H and the ERIs come from the same
basis; reorder only when mixing with integrals or orbitals from another program.

### Orbital order

Basis functions are numbered 0 … N−1:

1. atoms in input order;
2. within an atom, shells sorted ascending by `(n, l, zeta)`;
3. within a shell, `m = −l, …, l`.

`/basis` in the result file lists every function with its atom, n, l, m, zeta and normalization,
so a reader never has to recompute the order.

### Matrices

`S`, `T`, `V` (nuclear attraction, sum over all nuclei of `-Z_A/|r - R_A|`), `H = T + V` and the
dipole matrices `<mu|x_k|nu>` (origin at (0, 0, 0), no nuclear part) are full `N x N` symmetric
arrays in this order.

### Two-electron integrals

Chemists' notation, `(mu nu|lam sig) = ∫∫ phi_mu(1) phi_nu(1) r12⁻¹ phi_lam(2) phi_sig(2)`.
All functions are real, so the 8-fold symmetry holds and only unique values are stored:

    pair_index(a, b) = max(a,b) (max(a,b) + 1) / 2 + min(a,b)
    slot_index(i, j, k, l) = pair_index(pair_index(i, j), pair_index(k, l))

`/eri` has `T = M(M+1)/2` values, `M = N(N+1)/2`, and `(i j|k l)` is `eri[slot_index(i, j, k, l)]`
for any order of the indices. This is the layout PySCF calls 8-fold packed (`ao2mo` "s8").

## Result file

<!-- generated from docs/result-format.md -->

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
`timing_json` (below), and `eri_*` attributes copied from the engine (`eri_definition_sha256`, the
exact pass modes and counts).

`timing_json` (wall seconds; also the `timing` object of `qe-sto-integrals run`'s JSON summary):

| key | meaning |
|---|---|
| `total_seconds` | the whole run |
| `core_seconds` | one-electron matrices (S, T, V, H, dipoles) |
| `eri_seconds` | the ERI step, all of it: the contraction plus what the exact passes added |
| `eri_contraction_seconds` | `eri_seconds` minus every pass's `added_seconds` |
| `write_seconds` | writing this file |
| `exact_passes` | per pass (`one_centre`, `two_centre`, `three_centre`): `mode` (`exact`/`off`), `entries` (ERIs it overwrote with exact values), `seconds` (its own compute time), `added_seconds` (how much it lengthened the ERI step) |

The two- and three-centre passes run in the background while the contraction runs, so their
`seconds` can be much larger than their `added_seconds`; the one-centre pass runs inline (the two
are equal). The three-centre pass runs only when the molecule has a zeta above 25 or an f shell (`options.md`);
otherwise its `mode` is `off` and `entries` 0.

The file is written as `<name>.partial` and renamed when complete, so a file with the final name is
always whole.

### Reading it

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

#### Using the integrals in PySCF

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

## Accuracy

<!-- generated from docs/accuracy.md -->

What is exact, what is numerical, and how far the numerical parts are from independent references.
All figures are maximum absolute errors (hartree for energies, atomic units otherwise).

| quantity | how | accuracy |
|---|---|---|
| S, T | closed forms (same atom: Gamma functions; two atoms: Mulliken's prolate spheroidal form) | ~1e-13 vs converged quadrature and 50-digit evaluation |
| V (nuclear attraction) | Becke multi-centre grid, 64 radial panels refined at the nucleus, 48×96 angular | energy error ≤ 1e-7 Eh in the cases below |
| dipoles | Becke grid; same-atom pairs use the exact overlap | grid quantity |
| one-centre ERIs | closed form (Gaunt coefficients × radial integrals) | exact to rounding |
| two-centre ERIs | prolate spheroidal coordinates (closed-form potential; Neumann expansion) | ~4e-14 vs gto-eri |
| (AA\|BC) ERIs | contraction; exact Becke-potential pass when some ζ > 25 or an f shell | ≤ 5.6e-12 (ζ ≤ 50) |
| (AB\|AC), (AB\|CD) ERIs | momentum-space contraction + tail | (AB\|AC) ≤ 3.7e-12, (AB\|CD) ≤ 2.4e-12 (ζ ≤ 50) |

The 3- and 4-centre figures are against the gto-eri reference dataset (`../dataset/`): STO
"clusters" cut from QM7 molecules with s–f shells at ζ from 0.4 to 200, every reference value
converged by three agreeing refinement levels (rel 1e-12, abs 1e-13), at the automatic options
(`options.md`). Within the supported envelope (ζ ≤ 50) nothing measured exceeded 1e-11.

**V (nuclear attraction).** Energy error caused by V's grid, in Eh: for atoms against the same
calculation with every integral in closed form; for molecules as tr[D ΔV] against a 512-panel grid
with each atom's own-nucleus terms in closed form (in the atoms this estimate matched the true
energy difference within ~3 %).

| case | 16 equal panels | 64 equal panels (default up to 1.0.1) |
|---|---|---|
| Ca atom, TZ | −0.325 | 3.7e-10 |
| Ca atom, DZ | −7.35e-3 | 8.4e-10 |
| Ar atom, TZ | −2.66e-6 | 1.8e-9 |
| KH | −0.135 | 5.0e-8 |
| H2S | −2.7e-3 | 1.0e-8 |
| H2S, S 1s at ζ = 50 | −0.315 | −7.6e-10 |

More panels do not improve on 64. The cause at 16 was a tight 1s next to diffuse functions: the
radial grid's outer radius follows the most diffuse function, so each of 16 equal panels was
1.7–3.4 bohr wide.

64 equal panels still missed the tightest functions the engine accepts when a very diffuse one sat
in the same molecule. Since 1.0.2 the first panel is halved towards the nucleus until it resolves the
molecule's largest exponent. Largest error of a V entry (hartree; the same grids on the CPU with a
10×20 angular grid, against 256 or more panels):

| case | 64 equal panels (1.0.1) | 64 refined panels (1.0.2) |
|---|---|---|
| KH, QE-DZP-V2 | 7.0e-11 | 9.3e-12 |
| CaH2, Ca 1s at ζ = 50, H 1s at ζ = 0.45 | 1.0e-2 | 1.4e-11 |
| Ca and He 15 bohr apart, Ca 1s at ζ = 50, He 1s at ζ = 0.45 | 3.7e-2 | 5.3e-12 |

The error of 1.0.1 grows with the size of the molecule. With QE-DZP-V2 (no ζ above 24.8) it stayed
below 1e-6 Eh for molecules up to 60 bohr long. S, T and the electron-repulsion integrals never used
this grid.

**Not yet published here** (being measured for this release): the end-to-end check of this
repository's build on whole molecules.
`qe-sto-integrals validate result.h5` lets anyone recompute random 3-/4-centre blocks of their own
result with `gto-eri-gpu` and compare.

## Examples

Next to this file (if you only have SKILL.md, the hosted service also serves them at `https://eri.qendeavors.com/skill/examples/<name>`):

- `examples/read_result.py`: dense tensor or single entries.
- `examples/to_pyscf.py`: RHF in PySCF on these integrals.
