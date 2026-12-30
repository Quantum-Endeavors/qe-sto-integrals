# Accuracy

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
