# Accuracy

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
