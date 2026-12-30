---
name: qe-sto-integrals
description: Compute and use one- and two-electron integrals over Slater-type orbitals (STOs) with the qe-sto-integrals GPU engine or its hosted service; read its HDF5 result files, check them, and feed them to PySCF or other quantum-chemistry code. Use when the user wants STO integrals, ERIs, S/T/V/H matrices or dipole integrals over Slater functions, or mentions qe-sto-integrals.
---

# qe-sto-integrals

Exact and near-exact integrals over Slater-type orbitals: S, T, V (nuclear attraction), H = T + V,
dipole integrals and every unique two-electron integral, written to one HDF5 file.

## When to use it, and what it cannot do

Use it for STO basis sets on molecules of H–Ca, or up to radon with the scalar relativistic Hamiltonian
(`run --x2c`, `docs/methods/scalar-x2c.md` in the repository). Without `--x2c` it refuses (with a code, a
message and the fix) anything outside this envelope: Z = 1–20, l ≤ 3, l + 1 ≤ n ≤ min(5, l + 4),
0.45 ≤ ζ ≤ 50 bohr⁻¹, N ≤ 1024. `run` computes integrals, not SCF energies: run the SCF in the user's own code
(example below). For DFT (PBE, PBE0, B3LYP, r²SCAN, ωB97M-V) it also computes the Kohn-Sham matrices and forces of
a density your code sends: `docs/kohn-sham-matrices.md` and `docs/kohn-sham-forces.md` in the repository.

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

`run --x2c` accepts more: Z = 1–86 (H–Rn), n ≤ 7 and
ζ ≤ 50000 (`methods/scalar-x2c.md`).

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
arrays in this order. With `run --x2c` there are also `W = <grad mu|V|grad nu>` (the sum over x, y and z, with
the sign of V, so its diagonal is negative) and `H_x2c`.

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

### Long-range ERIs

`qe-sto-integrals run input.json -o result.h5 --long-range 0.3` also computes the ERIs of
erf(ω r12)/r12, which range-separated hybrid functionals need for their long-range exchange (ω = 0.3 is
ωB97M-V's). ω is in bohr⁻¹, from 0.1 to 0.5. They double the size of the result file. The short-range
ERIs, erfc(ω r12)/r12, are `/eri` − `/eri_lr`. `/eri` is the same with or without the option.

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
| V (nuclear attraction) | multi-centre grid, radial panels fitted to each atom, 3470 angular points | entries within 5e-10 Eh in the cases below |
| W, scalar X2C Hamiltonian (`--x2c`) | the same grid with 18 radial nodes per panel; matrix algebra | energies within 1e-9 Eh up to radon, below |
| dipoles | the same grid; same-atom pairs use the exact overlap | grid quantity |
| one-centre ERIs | closed form (Gaunt coefficients × radial integrals) | exact to rounding: within 4e-12 Eh on values up to 70 Eh, over 800 random ones with ζ from 0.4 to 50000 and n ≤ 7, against 40-digit values |
| two-centre ERIs | prolate spheroidal coordinates (closed-form potential; Neumann expansion; one-centre expansion for tight cores) | ~4e-14 vs gto-eri, for ζ up to 50000 |
| (AA\|BC) ERIs | contraction; exact Becke-potential pass when some ζ > 25 or an f shell | ≤ 5.6e-12 (ζ ≤ 50) |
| (AB\|AC), (AB\|CD) ERIs | momentum-space contraction + tail | (AB\|AC) ≤ 3.7e-12, (AB\|CD) ≤ 2.4e-12 (ζ ≤ 50) |
| long-range ERIs, erf(ω r12)/r12 | momentum-space contraction, no tail, no exact pass | ≤ 2.0e-14 at ω = 0.3 (ωB97M-V); ≤ 2.8e-13 for ω from 0.1 to 0.5 |

The 3- and 4-centre figures are against the gto-eri reference dataset (`../dataset/`): STO
"clusters" cut from QM7 molecules with s–f shells at ζ from 0.4 to 200, every reference value
converged by three agreeing refinement levels (rel 1e-12, abs 1e-13), at the automatic options
(`options.md`). Within the supported envelope (ζ ≤ 50) nothing measured exceeded 1e-11.

**V (nuclear attraction).** Largest error of an entry of V, in Eh, against closed forms (two atoms) or
against a finer grid with a different partition of space (the others; two such references agree with each
other to 3e-14 on water). "Before" is the grid of release 1.0.1: 64 equal radial panels, 48×96 angular
points and Becke's partition.

| case | before | now |
|---|---|---|
| water, a DZP set | 1.3e-12 | 2.1e-10 |
| water with an O 1s at ζ = 31.7 and a diffuse f | 3.6e-9 | 4.8e-11 |
| CaCl2 | 1.7e-7 | 6.0e-12 |
| caffeine, a DZP set | 2.3e-9 (from one carbon alone) | 1.7e-10 |

The two-atom test of `sto-build-core-matrices` (closed forms, an iodine-like atom with ζ up to 300) is within
2.4e-11.

"A DZP set" on this page was an earlier set of exponents with as many functions. The bundled water and caffeine examples have used
QE-DZP-V2 since 1.1.0, and rows that say so were measured with it.

What an energy sees is the sum over all entries, weighted with the density. For single carbon and hydrogen atoms
of caffeine and dodecane, with an approximate density, that error is now 1e-10 to 7e-10 Eh per atom; before, it was
up to 1.7e-7 Eh for one carbon of dodecane. Converged PBE0 and ωB97M-V energies moved by up to 4e-10 Eh for
water, 2.5e-9 for CaCl2, 1.5e-8 for caffeine and 3.3e-7 for dodecane.

Two things made the difference. The radial panels start narrow enough for each atom's own tightest function; the
width of the earlier equal panels followed the most diffuse one, which also made V wrong by thousands of Eh for a
1s of ζ = 381 (iodine). And the partition's derivatives all vanish at the neighbouring nuclei, so a neighbour's
tight core contributes nothing to an atom's grid; Becke's polynomial left a remainder there that no grid of that
atom resolves.

**Scalar X2C** (`run --x2c`, `methods/scalar-x2c.md`). The grid was run on the CPU with the functions the GPU uses.
The reference is PySCF on the same orbitals, each expanded in about 200 Gaussians, with S and T from the closed forms.
The molecules hold double-zeta-like test sets with s to f functions and n up to 6. "Energy" is twice the sum of the
orbital energies of H_x2c over the occupied orbitals.

| case | largest ζ | largest error in V, Eh | in W / 4c² | in H_x2c | energy, Eh | its error |
|---|---|---|---|---|---|---|
| HI | 380 | 2.0e-10 | 5.2e-10 | 2.4e-10 | −10717.7 | 4e-10 |
| AuH | 750 | 3.1e-10 | 4.6e-9 | 5.8e-10 | −27615.2 | 1.2e-9 |
| RnO | 907 | 3.3e-10 | 9.3e-9 | 4.9e-10 | −34449.2 | 5e-10 |
| AuH | 10000 | 6.3e-9 | 1.1e-5 | 6.6e-9 | −27536.8 | 1.1e-9 |

For the last case W has entries of 8e13, so 1e-5 in W / 4c² is the rounding of a double. S agrees to
6e-15 and T to 4e-14 of its diagonal, n = 6 included. A radon hydride with a 1s of ζ = 43000 has
H_x2c entries of 2e6 within 1.5e-8 and its ten lowest orbital energies within 3e-10. The matrix algebra agrees with
PySCF's `sfx2c1e` on the same matrices to 1e-10 for entries up to 3e5. For one electron on a bare nucleus the lowest energy
approaches Dirac's exact one from above as the basis grows (radon: 4158.424 Eh, 0.16 Eh short with 18 functions;
slow because the exact function is singular at a point nucleus).

**ERIs of heavy atoms** (`run --x2c`). On an A100 PCIe 40 GB, against `gto-eri` on 24 to 45 sampled entries that mix core
and valence functions; made-up double-zeta-like sets with s to f functions. "Energy" is the X2C Hartree-Fock energy, and its change is taken against the settings in use:

| molecule | N | largest ζ | settings | largest error, 3 and 4 centres | change of the energy, Eh |
|---|---|---|---|---|---|
| TeH2 | 73 | 420 | K 40, 96 panels | 1.4e-7 | 8.1e-8 |
| | | | K 64, 307 panels | 5.5e-12 | 1.5e-11 |
| | | | **K 192, 1500 panels** | 3.1e-17 | |
| Te2H2 | 136 | 420 | K 40, 96 panels | 7.6e-12 | 1.6e-7 |
| | | | **K 192, 1500 panels** | 6.1e-18 | |
| PbH4 | 83 | 870 | K 40, 96 panels | 3.3e-8 | 6.0e-9 |
| | | | **K 192, 1500 panels** | 2.9e-11 | |
| TeH2, larger set | 146 | 420 | K 64, 307 panels | 1.4e-11 | 1.7e-10 |
| | | | **K 192, 1500 panels** | 3.3e-16 | |
| PbH4, larger set | 166 | 870 | **K 192, 1500 panels** | 3.6e-15 | |
| PbH4 | 84 | 10000 | K 40, 96 panels | 3.9e-8 | 5.5e-9 |
| | | | K 128, 1500 panels | 3.6e-9 | 5.2e-11 |
| | | | **K 192, 1500 panels** | 3.6e-9 | |
| PbH4 | 85 | 50000 | K 40, 96 panels | 3.5e-9 | 5.6e-9 |
| | | | **K 192, 1500 panels** | 6.9e-10 | |

The larger sets add to every shell one with n + 1 and the same exponent, as the derivative with respect to an exponent
needs. Above ζ ≈ 500 the radial grid leaves what is seen here, on entries that hold the
tightest function. The sample can miss the worst entry: going from K = 128 to 192 changes no ERI of TeH2 by more than
9e-11 and none of PbH4 by more than 2.5e-9, and the energies by at most 5e-11 Eh.
(AA\|BC) entries, from the exact pass, are within 1e-13.

The larger set of Te2H2 (N = 272) runs on that GPU since the matrices of a pair of Te atoms are kept once instead of
twice when two sets do not fit: 156 s for the ERIs on 16 CPU threads, with a peak of 37 GB of GPU memory. The worst of 36
sampled entries is off by 2.1e-14. One set or two gives the same ERIs to the last bit (TeH2, PbH4 with the larger set,
Te2H2).

**Long-range ERIs.** Checked before the GPU implementation with a CPU version of the same method against
`gto-eri` with the same operator (itself checked against a one-dimensional momentum integral evaluated with
mpmath, ≤ 2e-14). Sampled entries of every class, from one centre to four:

| case | ω | entries | largest difference |
|---|---|---|---|
| CaCl2 (N = 60) | 0.3 | 40 | 1.3e-15 |
| four atoms, C 1s at ζ = 50 next to a 3s at 0.45, d and f shells (N = 23) | 0.1, 0.15, 0.5 | 20 each | 4.6e-15 |
| the same | 0.3 | 50 | 1.6e-15 |

The engine itself, on an A100 (40 GB), against `gto-eri-gpu --omega` with `qe-sto-integrals validate`:

| case | ω | `/eri_lr` entries | largest difference |
|---|---|---|---|
| caffeine, QE-DZP-V2 (N = 260) | 0.3 | 4,090 | 5.1e-15 |
| C12H26 chain, DZP (N = 310) | 0.3 | 4,818 | 2.0e-14 |
| the four atoms above (N = 23) | 0.1 | 41,232 | 8.4e-15 |
| the same | 0.3 | 41,232 | 1.1e-14 |
| the same | 0.5 | 41,232 | 2.8e-13 |

Heavy atoms (`run --x2c --long-range 0.3`, made-up basis sets), 60 sampled blocks of two centres and more, with the ordinary 96 radial
panels, with 384, and with the 1500 that are used. `/eri` of the same runs is within 1.9e-14.
The columns for 96 and 384 panels were measured with slightly different hydrogen functions.

| | N | largest ζ | entries | 96 panels | 384 | **1500** |
|---|---|---|---|---|---|---|
| HI | 68 | 381 | 17,308 | 3.6e-10 | 7.8e-16 | 7.8e-16 |
| TeH₂ | 73 | 420 | 13,062 | 9.1e-7 | 3.3e-13 | 1.0e-15 |
| PbH₄ | 83 | 10000 | 11,372 | 4.5e-10 | 1.2e-15 | 1.2e-15 |
| Te₂H₂ | 136 | 420 | 17,452 | 5.9e-13 | 3.7e-15 | 3.7e-15 |
| C₆H₅I | 178 | 381 | 8,084 | | | 2.1e-16 |

They take 1 to 5 seconds in addition to `/eri`, 11 for C₆H₅I, whose `/eri` takes 50 (and is within 9.2e-15).

The bundled examples pass `selftest` with ω = 0.3 as well. When the operator was
added, the ordinary 1/r values of the three molecules were bit for bit those of release 1.0.1. Time for the ERIs, in
seconds, including writing them into the result file:

| case | 1/r | long-range, in addition |
|---|---|---|
| caffeine, QE-DZP-V2 (A100 SXM4) | 32 | 13 |
| C12H26 chain, DZP | 66 | 29 |

`qe-sto-integrals validate` checks `/eri_lr` too, in blocks of any number of centres.

**Terms left out by default.** The contraction leaves out angular degrees that change an ERI by less than 1e-14
(`--contraction-tolerance`, `options.md`). Against a run that keeps every term, on an A100 PCIe 40 GB
(QE-DZP-V2 and the third row on an A100 SXM4 40 GB):

| case | largest change, 1/r | largest change, long-range | time for both, s, every term | time for both, s, default |
|---|---|---|---|---|
| water, QE-DZP-V2 | 1.1e-16 | 5.6e-17 | 1.7 | 1.6 |
| CaCl2 | 3.9e-17 | 2.4e-16 | 2.4 | 2.4 |
| water with a 1s at ζ = 31.7 and f shells at 0.83 | 6.9e-17 | 5.6e-17 | 1.7 | 1.7 |
| caffeine, QE-DZP-V2 | 4.7e-16 | 1.0e-15 | 75 | 45 |
| C12H26 chain, DZP | 2.9e-16 | 7.4e-16 | 176 | 95 |

The self-consistent PBE0 and ωB97M-V energies agree in all printed digits (1e-10 Eh).

**Geometry-step accuracy** (`--accuracy geometry-step`, off by default). Largest change of any ERI against the
default options, and change of the self-consistent energy (PBE0 and ωB97M-V, `medium` grid):

| case | largest change, 1/r | largest change, long-range | change of the energy, Eh |
|---|---|---|---|
| water, QE-DZP-V2 | 3.1e-11 | 3.1e-11 | ≤ 1e-10 |
| CaCl2 | 5.4e-11 | 5.7e-10 | ≤ 1e-10 |
| water with a 1s at ζ = 31.7 and f shells at 0.83 | 6.7e-11 | 9.0e-11 | 2e-10 |
| caffeine, QE-DZP-V2 | 4.0e-10 | 1.5e-9 | 3.2e-9 |

Time for the ERIs of caffeine (the earlier DZP set) on an A100 PCIe 40 GB, in seconds, and what other settings would give (change of the
PBE0 energy at a fixed density):

| options | time | largest change of an ERI | change of the energy, Eh |
|---|---|---|---|
| every term | 57.5 | | |
| tolerance 1e-14 (default) | 35.0 | 3.6e-16 | < 1e-10 |
| **tolerance 1e-8 (`geometry-step`)** | 18.3 | 3.8e-10 | 4.2e-9 |
| tolerance 1e-7 | 16.0 | 3.9e-9 | 4.4e-8 |
| `lmax` 26, 48 radial panels, no tolerance | 34.9 | 1.2e-9 | 2e-10 |
| the same with tolerance 1e-8 | 17.9 | 1.2e-9 | 4.5e-9 |
| `lmax` 26, 24 radial panels, 64 nodes, no tolerance | 25.1 | 4.4e-9 | 1.1e-9 |
| the same with tolerance 1e-8 | 15.9 | 4.4e-9 | 3.6e-9 |

A smaller `lmax` and fewer panels save little once the tolerance leaves out the high degrees, so `geometry-step` does
not use them.

**Not published here yet**: an end-to-end comparison of a build of this repository with the reference on whole
molecules.
`qe-sto-integrals validate result.h5` lets anyone recompute random 3-/4-centre blocks of their own
result with `gto-eri-gpu` and compare.

## Examples

Next to this file (if you only have SKILL.md, the hosted service also serves them at `https://eri.qendeavors.com/skill/examples/<name>`):

- `examples/read_result.py`: dense tensor or single entries.
- `examples/to_pyscf.py`: RHF in PySCF on these integrals.
