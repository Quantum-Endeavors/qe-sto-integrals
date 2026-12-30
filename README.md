# qe-sto-integrals

One- and two-electron integrals over **Slater-type orbitals** (STOs) on the GPU: overlap,
kinetic, nuclear attraction, core Hamiltonian, dipole integrals and **every unique electron
repulsion integral**, in one HDF5 file.

Build the Docker image from this repository with the `Dockerfile` at its root (or ask your AI
coding tool to do it for you). It needs Docker on a Linux machine with an NVIDIA GPU (compute
capability 7.0+, e.g. V100, A100, H100), the NVIDIA driver and the NVIDIA Container Toolkit; the
build itself compiles the CUDA code and takes a while:

```sh
git clone https://github.com/Quantum-Endeavors/qe-sto-integrals.git
cd qe-sto-integrals
docker build -t qe-sto-integrals .
```

Once it is built, run it from the directory that holds your input:

```sh
docker run --rm --gpus all -v "$PWD:/work" -w /work qe-sto-integrals check input.json
docker run --rm --gpus all -v "$PWD:/work" -w /work qe-sto-integrals run input.json -o result.h5
```

`check` validates the input and prints the problem size and the result file's size; `run` computes
the integrals. Input format, examples and the result layout: see "Start here" below.

First time on a machine, check it: `docker run --rm --gpus all qe-sto-integrals
selftest` runs the GPU unit tests and the bundled examples (`examples/`), compares sampled blocks
with the independent reference program, and runs one example twice to check the output is bit for
bit the same (`--full` adds a 260-function example; about 10 GB of RAM and disk).

## What is exact and how accurate the rest is

| integrals | method | accuracy |
|---|---|---|
| S, T | closed forms (same atom; two atoms in prolate spheroidal coordinates) | ~1e-13 |
| one- and two-centre ERIs | closed forms | exact to rounding / ~4e-14 |
| three- and four-centre ERIs | momentum-space contraction of Becke-partitioned pair densities (transformed Filon rule, bond-frame coupling), analytic momentum tail, exact (AA\|BC) pass for tight functions | ≤ 5.6e-12 against converged references (ζ ≤ 50) |
| V, dipoles | Becke multi-centre grid | grid quantities |

Details: `docs/accuracy.md`, and the method write-ups in `docs/methods/`.

The three- and four-centre ERIs are based in part on the Fourier-transform method of W. Chen,
L. Silberman, U. Segal and C. Greif, *Fourier Transform-Based Computation of Two-Electron
Four-Center Coulomb Repulsion Integrals*, arXiv:2610.12608 (2026),
https://arxiv.org/abs/2610.12608. The closed-form passes, the momentum tail and the exact (AA|BC)
pass were added since.

## Supported envelope

H–Ca (Z = 1–20), s–f functions (l ≤ 3), 0.45 ≤ ζ ≤ 50 bohr⁻¹, up to 1024 basis functions. Inputs
outside it are rejected with a code, a message and the fix (`docs/input-format.md`). With the scalar
relativistic Hamiltonian (`run --x2c`) it goes up to radon (`docs/methods/scalar-x2c.md`).

## Repository

| path | what |
|---|---|
| `engine/ft-eri` | `ft_eri`: the ERI program (pair representation generated on the GPU, contraction, tail, exact passes) |
| `engine/eri` | the contraction library and the exact one-, two- and three-centre ERI code |
| `engine/taylor-tail` | the Taylor-model momentum tail (CUDA library) |
| `engine/core-matrices` | `sto-build-core-matrices`: S, T, V, H, dipoles, and W for scalar X2C |
| `engine/dft-matrices` | `sto-dft-matrices`: Coulomb, exact-exchange and exchange-correlation matrices of a density, for Kohn-Sham DFT |
| `reference/gto-eri-gpu` | an independent reference: STOs expanded in Gaussians, refined until converged |
| `python` | the `qe-sto-integrals` driver: validation, options, result file |
| `examples` | example inputs (water, CaCl2, caffeine, a carbon atom), also used by `selftest` |
| `dataset` | how the gto-eri reference dataset was generated |
| `data` | Legendre coupling tables (L34, L38) and the Taylor-tail tables |
| `docs` | conventions, formats, options, accuracy, building; `docs/methods/` for the mathematics |
| `skills`, `.claude-plugin` | an agent skill and Claude Code plugin for using the engine |

## Start here

- `docs/building.md`: Docker image, building from source, hardware.
- `docs/input-format.md`, `docs/result-format.md`, `docs/conventions.md`.
- `docs/kohn-sham-matrices.md`: DFT (PBE, PBE0, B3LYP, r²SCAN, ωB97M-V) with another program, such as PySCF, running
  the self-consistency cycle.
- `docs/kohn-sham-forces.md`: forces for all these functionals, and geometry optimization with PySCF and geomeTRIC
  (`examples/optimize_geometry.py`).
- `skills/qe-sto-integrals/examples/to_pyscf.py`: run RHF in PySCF on the result.

For agents: `/plugin marketplace add Quantum-Endeavors/qe-sto-integrals`, then
`/plugin install qe-sto-integrals` installs the skill (and, once the hosted service opens, its MCP
connection, with the token in `QE_STO_INTEGRALS_TOKEN`).

## License

Apache-2.0 (`LICENSE`). If you use it in published work, please cite it and the paper above
(`CITATION.cff` lists both).

`sto-dft-matrices` links to [Libxc](https://libxc.gitlab.io) (MPL-2.0), which is not part of this repository; the Docker
image contains an unmodified build of it.

This covers the basis set in `basis-sets/` too (QE-DZP-V2, H–Ca with temporary exponents for
Sc–Rn, built from scratch by Quantum Endeavors). It is there so the engine can be used without a basis set of your own; we do not claim
it is a particularly good one (how it was built: the ERI service's MCP server,
`get_documentation('basis-set')`).

## Contact

For details, questions or comments, email info@qendeavors.com.
