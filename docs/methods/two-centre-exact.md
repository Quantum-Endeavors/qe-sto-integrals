# Two-centre ERIs: exact values, overwriting the contraction

The momentum-space contraction truncates every ERI at `k_max`. One-centre entries get the exact
closed form (`one-centre-closed-form.md`). This document covers the two-centre entries: all
four STOs on exactly two atoms A and B. `ft_eri` overwrites
them with exact values as the tensor is written. `--two-centre exact` is the default;
`--two-centre off` keeps the contraction's values.

Two formulas in the derivation this was first built from were wrong; the corrections are below.

## How wrong the contraction was

Errors against gto-eri (the Gaussian-expansion reference, converged to 1e-12 rel / 1e-14 abs),
with production settings (K = 40), in two commercial STO basis sets (single-zeta and DZP):

| system | entries | hybrid (AA\|AB) | exchange (AB\|AB) | Coulomb (AA\|BB) |
|---|---|---|---|---|
| water / SZ | all 224 | 4.4e-6 | 1.8e-8 | 1.2e-9 |
| CO / DZP | 1,500 sampled | 1.5e-6 | 5.6e-8 | 2.2e-10 |
| CO / DZP | all 93,825 (largest correction) | 4.0e-5 | | |

Three-centre entries on water are off by at most 1.8e-8. The water HF energy moves by
1.3 µEh with exact two-centre ERIs, and by a further 8 nEh with exact three-centre ones.
Lactose in a DZP basis has 31.5 M two-centre entries (0.59% of 5.4e9).

## Method

Everything is done in the pair's prolate spheroidal coordinates:

- ξ = (r_A + r_B)/R
- η = (r_A − r_B)/R
- φ about the axis from A to B

The integrals are formed in the pair frame, using real harmonics about that axis, where φ
separates. They are then rotated to the molecule with real Wigner matrices, which come from
an exact angular quadrature.

- **(AA|BB), (AA|AB), (AB|BB).** The potential of a one-centre density is closed form:
  - V(r) = Σ_LM G_ab^LM 4π/(2L+1) N_a N_b v_L(r_A) Y_LM.
  - The radial part is v_L(r) = r^−(L+1) ∫₀^r s^(Np+2+L) e^−αs ds + r^L ∫_r^∞ s^(Np+1−L) e^−αs ds.
  - These are integer-order regularized incomplete gamma functions, each evaluated from its
    cancellation-free side.
  - V is integrated against the other density on a 2D (ξ, η) grid; φ is done analytically by
    the T_M selection rule. All densities and sectors in a pair go through one GEMM per M.
- **(AB|AB).** The Neumann expansion of 1/r12:

  ```
  1/r12 = (2/R) Σ_L Σ_{M≥0} ε_M (2L+1) (−1)^M [(L−M)!/(L+M)!]²
          P_L^M(ξ<) Q_L^M(ξ>) P̄_L^M(η1) P̄_L^M(η2) cos M(φ1 − φ2)
  ```

  - P and Q for ξ > 1 are mpmath's type 3; P̄ is Condon–Shortley-free.
  - **The (−1)^M is easy to drop.** With it, the expansion matches direct 1/r12 to 1e-16.
  - Each density is projected on P̄_L^M(η) by a GEMM. The ξ1, ξ2 double integral is split at
    ξ1 = ξ2:

    I = ∫ dξ Q(ξ) [F1(ξ) C2(ξ) + F2(ξ) C1(ξ)], with C(ξ) = ∫₁^ξ F P dξ'.

  - C is accumulated panel by panel, with Gauss–Legendre points between consecutive outer nodes.
  - **The L sum is often said to truncate. It does not** when the two exponents differ, because
    of the e^(−p t η) factor. The code sums L ≤ 60.

### Grids

- **ξ:** x = ξ − 1 uses fixed exp-sinh nodes (h = 0.07, t from −4.3; 116 nodes).
  - The smallest node is x ≈ 1e-25. Keep x, not ξ: 1 + x rounds to 1, and the Jacobian and Q
    need x itself.
  - Nodes stop where e^(−ζ_min R x) < e^−60, beyond which P_L would overflow.
  - Because the nodes are fixed, **Q_L^M(1 + x_k) is a generated constant table**
    (`src/fourier_sto/two_centre_tables.inc`, from `tools/generate_two_centre_tables.py`,
    mpmath, M ≤ 6, L ≤ 100).
  - The Casoratian P_L Q_(L−1) − P_(L−1) Q_L = (−1)^M (L+M−1)!/(L−M)! was verified, in case Q is
    ever needed at runtime.
- **η:** 96 Gauss–Legendre points.
  - Tanh-sinh resolves the peaked e^(−ptη) of tight cores better (ζ = 381: GL96 fails at
    pt ≈ 1000).
  - But tanh-sinh breaks the Neumann projections, which need a rule exact for high-degree
    polynomials. Gauss–Legendre is used for both.
- **Panels:** 12 points each.
- **φ:** analytic.

### Tight cores

A core exponent ζ puts structure of size 1/(ζR) at the nucleus, at ξ = 1, η = ±1. Above ζR = 200 the rules above
fail, for three separate reasons:

- 96 points in η are too coarse there;
- the exp-sinh nodes are spaced by ever larger ratios towards ξ = 1, so they get sparser where the core is;
- the Neumann sum needs L ~ √(ζR), beyond the table of Q.

So an atom pair with a function above ζR = 200 takes a second path; other pairs keep the first one.

- **Grid.** The potential route gets its own rule: 20-point Gauss–Legendre panels in ξ and in η, each reaching 3
  times farther from the nucleus than the one before. It needs no table of Q.
- **(AB| densities with a tight function** leave the Neumann route. The other function is smooth near the tight
  one's nucleus, so its Taylor series there turns the density into a short sum of one-centre terms
  r^p e^(−ζr) Y_LM, whose potentials are closed form. They are integrated on the same grid against every (AB|
  density. The series is analytic for r < R; its coefficients come from Cauchy's formula on the circle |r| = R/4,
  which avoids cancellation. Term k is of size k!/(ζR)^k; at most 25 are kept.

Largest error against gto-eri, 12 to 32 random integrals per system with n ≤ 7 and l ≤ 3, before and after:

| system | before | after |
|---|---|---|
| ζ 50000 beside light functions, R = 2.9 | 2.9e-3 | 1.6e-15 |
| ζ 12000 beside light functions, R = 2.9 | 2.8e-3 | 8.0e-16 |
| ζ 3000 and 900, R = 5.3 | 2.4e-8 | 3.8e-17 |
| ζ 43 and 900, R = 4.6 | 1.0e-6 | 2.6e-17 |
| ζ 50, R = 20 | 1.6e-12 | 1.6e-16 |

The last row is inside the limits of the earlier versions.

## Code

| File | What |
|---|---|
| `engine/eri/include/fourier_sto/two_centre_eri.hpp`, `src/fourier_sto/two_centre_eri.cpp` | `build_two_centre_patch(...)` → every two-centre slot (canonical p ≤ q) and its value. An atom pair that is a large part of the work uses every thread; the others are spread over the threads. |
| `engine/eri/src/fourier_sto/two_centre_tables.inc` | Generated: the ξ nodes, their weights, and Q_L^M on them. |
| `engine/eri/src/fourier_sto/eri_output.cpp` | `PackedEriWriter(..., TwoCentreMode::exact)`: the constructor starts the patch on a background thread, the first `write()` waits for it, and it is merged with the one-centre patch (each chunk copied once). `finish()` checks every slot was written once and records `two_centre` / `n_two_centre`. |
| `engine/eri/tools/make_two_centre_refs.py`, `engine/eri/tests/two_centre_refs.inc` | `gto-eri` reference values for the test. |

`ft_eri` creates the writer right after the plan is assembled, before payload generation, so the
evaluation overlaps the contraction. It prints one stdout line:

```
TWO_CENTRE mode=exact count=93825 atom_pairs=1 skipped_pairs=0 evaluate_ms=253.1 wait_ms=0.0 apply_ms=0.0 max_abs_correction=3.980e-05
```

- `evaluate_ms` is background time.
- `wait_ms` + `apply_ms` is the wall time the overwrite added. When the one-centre patch is
  also on, the shared apply time goes on its line.

### Limits

- **l ≤ 3.** An atom pair with a g function is skipped: its entries keep the contraction's
  values, counted in `skipped_pairs`.
- **Memory:** each atom pair in work holds its local ERI matrix (n_lp² doubles, n_lp = n(n+1)/2
  local pairs): 1.7 MB for a C–O DZP pair, 0.5 GB for a Te–Te pair with 126 functions and 7.6 GB with 248, plus
  16 bytes per entry of the result.
- **Cost:** lactose/DZP is 119 CPU-s (17 s on 8 laptop threads), hidden behind the GPU
  contraction.
- **Heavy atoms** cost far more, about the fourth power of the functions on the pair. The potential route goes over
  the grid in tiles of 20 × 20 points and leaves out, tile by tile, densities that add less than 1e-18 to every
  integral; for a Te–Te pair that is three quarters of the GEMM work. Te2H2 with 136 functions takes 14 s on 4 cores
  and 10 s on 16 threads beside a GPU run, with 272 functions 50 s there. Values do not depend on the threads.

## Validation

- **`engine/eri/tests/test_two_centre_eri.cpp` (`ctest -R two_centre`)**, against gto-eri,
  tolerance 2e-12·|I| + 1e-13, on diatomics with made-up exponents:

  | system | reference entries | max abs error |
  |---|---|---|
  | water-like s/p (O–H and H–H pairs) | 114 | 3.7e-14 |
  | CO-like with d functions and tight cores, tilted axis | 150 | 4.7e-14 |
  | heavy diatomic: ζ up to 48.6, n = 5, f, tilted axis | 102 | 9.8e-16 |
  | ζ 50 at 20 bohr from its partner | 27 | 1.6e-16 |
  | ζ up to 50000, n ≤ 7 | 32 | 1.6e-15 |
  | tight cores on both atoms | 4 | 3.8e-17 |

  It also checks that the patch holds exactly the canonical two-centre slots, ascending and
  unique, and that a g function skips the pair.
- **End to end:** a CO/DZP ERI file matches 1,500 gto-eri values to 8.4e-14.
- **Lactose/DZP on a V100 (`ft_eri`, 2026-10-18):**
  - 31,514,175 two-centre entries over 990 atom pairs, evaluated in 24.1 s on 15 CPUs. That is
    fully hidden behind the 585 s contraction: the first write waited 0.15 ms.
  - Against a `--two-centre off` run, the 31,509,233 entries that differ are all two-centre
    slots (the rest are bitwise equal). The largest correction is 4.1e-5.
  - End to end: 661.4 s vs 658.6 s; file write 73.4 s vs 72.9 s.
  - The `apply_ms` the patch reports (~25 s) does not add wall time: patched slices go to HDF5
    chunk by chunk.
  - Corrections by size:

    | range | entries |
    |---|---|
    | < 1e-14 | 17.0 M |
    | 1e-14 – 1e-12 | 8.7 M |
    | 1e-12 – 1e-10 | 5.4 M |
    | 1e-10 – 1e-8 | 358 k |
    | 1e-8 – 1e-6 | 25 k |
    | 1e-6 – 1e-5 | 2.3 k |
    | 1e-5 – 1e-4 | 144 |
- **Floor:** for integrals that cancel down to ~1e-5, refining the grids moves the result by
  ~1e-14. That is float64 summation. gto-eri sits at the same floor, so ~1e-14 absolute is
  the realistic limit.
