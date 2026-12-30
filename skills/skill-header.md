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

