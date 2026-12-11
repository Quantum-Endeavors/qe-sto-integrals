# Accuracy

What is exact, what is numerical, and how far the numerical parts are from independent references.
All figures are maximum absolute errors (hartree for energies, atomic units otherwise).

| quantity | how | accuracy |
|---|---|---|
| S, T | closed forms (same atom: Gamma functions; two atoms: Mulliken's prolate spheroidal form) | ~1e-13 vs converged quadrature and 50-digit evaluation |
| V (nuclear attraction) | Becke multi-centre grid, 48×96 angular | grid quantity; see below |
| dipoles | Becke grid; same-atom pairs use the exact overlap | grid quantity |
| one-centre ERIs | closed form (Gaunt coefficients × radial integrals) | exact to rounding |
| two-centre ERIs | prolate spheroidal coordinates (closed-form potential; Neumann expansion) | ~4e-14 vs gto-eri |
| (AA\|BC) ERIs | contraction; exact Becke-potential pass when some ζ > 25 | ≤ 5.6e-12 (ζ ≤ 50) |
| (AB\|AC), (AB\|CD) ERIs | momentum-space contraction + tail | (AB\|AC) ≤ 3.7e-12, (AB\|CD) ≤ 2.4e-12 (ζ ≤ 50) |

The 3- and 4-centre figures are against the gto-eri reference dataset (`../dataset/`): STO
"clusters" cut from QM7 molecules with s–f shells at ζ from 0.4 to 200, every reference value
converged by three agreeing refinement levels (rel 1e-12, abs 1e-13), at the automatic options
(`options.md`). Within the supported envelope (ζ ≤ 50) nothing measured exceeded 1e-11.

**Not yet published here** (being measured for this release): V's error at the 48×96 grid against
a converged reference, and the end-to-end check of this repository's build on whole molecules.
`qe-sto-integrals validate result.h5` lets anyone recompute random 3-/4-centre blocks of their own
result with `gto-eri-gpu` and compare.
