# Two-centre S and T: exact values, overwriting the grid

`sto-build-core-matrices` builds S, T and V_ne by Becke-grid quadrature. Two kinds of entry are
then overwritten with closed forms:

- **Same-centre** entries (both STOs on one atom): a Gamma-function integral, any l.
  `apply_same_center_corrections` (`same_center.cpp`).
- **Two-centre** entries (the STOs on two different atoms), since 2026-10-19. This
  document covers them. `apply_two_center_overlap_kinetic` (`two_center.cpp`).

What stays on the grid:

- V_ne, because the nuclear attraction of a two-centre density to a third nucleus has no closed
  form over STOs.
- The two-centre dipole integrals.

The two-centre ERIs are a separate piece of work with a different method:
`two-centre-exact.md`.

## How wrong the grid was

Largest absolute error of the grid's two-centre entries against an independent converged
quadrature:

| system | angular grid | S | T | effect on the HF energy |
|---|---|---|---|---|
| benzene / a DZP set | 48×96 (default) | 4.6e-10 | 1.7e-10 | 1.8e-10 Eh |
| benzene / a DZP set | 24×48 | 8.2e-7 | | 1.3e-7 Eh |
| lactose / a DZP set | 48×96 | 1.0e-7 | 3.4e-7 | |
| lactose / a DZP set (pairs within 6 bohr) | 24×48 | 1.2e-5 | 4.9e-6 | −3.6 µEh |

Quadrature error is not variational: a coarse grid can lower the energy as well as raise it.

## Method (Mulliken)

**Pair frame.** z points from A to B, the origin is at the midpoint, and s = R/2. In prolate
spheroidal coordinates:

- ξ = (r_A + r_B)/R, η = (r_A − r_B)/R, φ about the axis;
- r_A = s(ξ + η), r_B = s(ξ − η);
- z_A = s(1 + ξη), z_B = s(ξη − 1);
- ρ² = s²(ξ² − 1)(1 − η²);
- d³r = s³(ξ² − η²) dξ dη dφ.

**The integrand as a polynomial.** A real STO is r^(n−1−l) e^(−ζr) times a solid harmonic. The
solid harmonic is r^l P̄_l^m(z/r) = ρ^m Σ_k c_k z^(l−m−2k) r^(2k), with c_k taken from
d^m P_l/dx^m. The convention is Condon–Shortley-free, the pipeline's. The angular normalization is
K = sqrt((2l+1)/(4π) · (l−m)!/(l+m)!), times √2 when m ≠ 0. So each STO is a polynomial in (ξ, η)
times ρ^|m| cos/sin(|m|φ).

**The φ integral** gives zero unless the two |m| and cos/sin types match. When they match, it is
π, or 2π for m = 0. In the pair frame, S and T are therefore diagonal in m: one number per
(shell a, shell b, m).

**The exponential.** e^(−ζ_a r_A − ζ_b r_B) = e^(−pξ − qη), with p = s(ζ_a + ζ_b) and
q = s(ζ_a − ζ_b). What is left is a finite sum of products of one-dimensional moments, all
closed form.

### Expanding so that nothing cancels

The textbook route expands in powers of ξ and η. The moments then have both signs, and small
integrals come out of large cancelling terms. Against 50-digit evaluation it lost up to 1.7e-10
absolute, for f functions on Z = 118 against Z = 53. The fix is to expand about the point where
the integrand peaks, so every moment is positive:

- **ξ = 1 + u, always.** The u-moments are ∫₀^∞ u^i e^(−pu) du = i!/p^(i+1).
- **|q| < 4: expand in η itself.** The η-moments are e^(−|q|) ∫₋₁¹ η^j e^(−qη) dη, from their
  power series.
- **|q| ≥ 4: expand about the corner (ξ, η) = (1, σ),** with σ = −sign(q) and η = σ(1 − w).
  The w-moments are ∫₀² w^j e^(−|q|w) dw, all positive. With x = 2|q|:
  - for x ≤ 50 + j, they come from the series 2^(j+1) e^(−x) Σ_k x^k/((j+1)(j+2)…(j+1+k));
  - otherwise, from j!/|q|^(j+1) · (1 − e^(−x) Σ_{k≤j} x^k/k!).
- An overall factor e^(−p+|q|) is applied at the end.

The switch at |q| = 4 was set from the error per |q| bin. Corner-only expansion left 3e-12
errors at small |q|, and η-only left the 1.7e-10 above at large |q|.

In code, `make_bases(centre, sigma)` writes r_A, r_B, z_A, z_B and ρ² as polynomials in (u, η)
or (u, w). `radial_angular` builds each STO from them, and `local_integral` contracts the two
polynomials against the moment tables.

### Kinetic energy

∇²(r^(n−1) e^(−ζr) Y_lm) = [b0 r^(n−3) + b1 r^(n−2) + b2 r^(n−1)] e^(−ζr) Y_lm, where p' = n − 1,
b0 = p'(p'+1) − l(l+1), b1 = −2ζ(p'+1) and b2 = ζ². So T = −½⟨a|∇²|b⟩ is three overlap-type
integrals with shifted powers of r_B. The r_B^(−1) of the b0 term cancels against the volume
element's (ξ − η), so no singular term appears.

### Rotation to the molecule

Pair-frame values are rotated with real Wigner matrices: Y_lm(u) = Σ_m' C_mm' Y_lm'(Q u). C is
built by projection on an angular quadrature that is exact for degree 2l: Gauss–Legendre with
l + 2 points × trapezoid with 2l + 3 points. One matrix is built per (atom pair, l) and cached
inside the pair.

## Code

| File | What |
|---|---|
| `include/sto_core/two_center.hpp`, `src/two_center.cpp` | `two_center_overlap_kinetic(...)` for one orbital pair; `apply_two_center_overlap_kinetic(S, T, plan)` overwrites both triangles of every two-centre entry. Orbitals are grouped into shells (n, l, ζ) per centre. OpenMP runs over atom pairs. |
| `src/builder.cpp`, `src/gpu_builder_cuda.cu` | Call it right after `apply_same_center_corrections`, on both the CPU and CUDA paths. The dipole's same-centre correction uses its own copy of the grid S, so the dipoles are unchanged. |
| `../sto_core_matrices/src/sto_core_matrices/two_center.py` | The same algorithm in the Python reference package (`builder.py` calls it). Agrees with the C++ to ~1e-15. |

**Limits:** none on l. Any l the basis-set schema allows (l ≤ 4) works; the pair loop holds up to
m = 7. (The two-centre ERI patch, by contrast, is limited to l ≤ 3.)

**Cost:** lactose/DZP (N = 455, 100,650 two-centre entries) takes 28 ms on 8 threads and 117 ms
on one, against ~50 s for the grid build on a V100.

## Validation

- **Independent converged quadrature.** A prolate (ξ, η) grid with tanh-sinh in η, refined until
  the change was below 2e-14:
  - benzene: S 8.6e-14, T 1.9e-13 over 6,450 entries;
  - lactose: S 1.5e-13, T 2.4e-13 over 30,100 entries.

  That is the reference's own level.
- **50-digit evaluation (mpmath) of the same moments**, all shell pairs × m × R ∈ {1, 3, 8} bohr:

  | basis set | cases | worst absolute error |
  |---|---|---|
  | a QZ4P-type set (to Z = 118) | 525,304 | 9.7e-14 |
  | a TZ2P+-type set | 3,314 | 8e-15 |
  | a DZP set | 7,235 | 1.3e-15 |
  | a TZP set | 22,664 | 1.3e-15 |

- **C++ vs an independent Python implementation (not shipped):** 4e-16 (S) and 1e-15 (T) on
  water. On 3,000 random QZ4P-type pairs, 4e-15 and 2e-13; T carries ζ² factors.
- **V100 (2026-10-19):**
  - lactose two-centre S/T match the reference to 1.5e-13 / 2.4e-13;
  - V_ne, the dipoles and all same-centre entries are bitwise equal to the previous build.
- **Tests:**
  - `engine/core-matrices/tests/test_two_center.cpp`: ten reference cases from the converged quadrature. They cover
    tilted axes, a ζ = 5.1 core, d and f functions, n = 5, q = 0, R ≈ 11, an axis along −z, and a
    symmetry zero. Tolerance 1e-13 + 1e-12|I|. It also checks swap symmetry, and that the
    whole-matrix overwrite matches single pairs on a three-centre plan while leaving same-centre
    entries alone.

## Not done

- **Dipoles.** The two-centre dipole integrals ⟨a|x_k|b⟩ could use the same machinery: x_k is one
  more polynomial factor in the pair frame. They stay on the grid for now.
