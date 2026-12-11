# One-centre ERIs: exact closed form, overwriting the contraction

The momentum-space contraction computes every ERI as an integral up to `k_max`. Its truncation
error is largest for one-centre integrals (all four STOs on one atom; tight s cores, up to
several Eh at K = 40). These integrals have an exact closed form. `ft_eri` therefore overwrites
every one-centre entry of the packed tensor with it as the tensor is written. This is the default, `--one-centre exact`; `--one-centre off` keeps the
contraction's values.

The derivation and test vectors are reproduced here.

## Formula

```
(ab|cd) = Na Nb Nc Nd  sum_L  4 pi / (2L+1) [ sum_M G_ab^LM G_cd^LM ]
                              [ U(alpha, beta; Np+2+L, Nq+1-L) + U(beta, alpha; Nq+2+L, Np+1-L) ]

U(a, b; m, n) = n! sum_{k=0..n} (m+k)! / ( k! b^(n+1-k) (a+b)^(m+k+1) )
```

- `alpha = za + zb`, `beta = zc + zd`, `Np = na + nb - 2`, `Nq = nc + nd - 2`.
- `N = (2 zeta)^(n+1/2) / sqrt((2n)!)`.
- `G_ab^LM = integral of Y_la,ma Y_lb,mb Y_LM over the sphere` is a real Gaunt coefficient.
  It is zero unless `|la-lb| <= L <= la+lb` and `la+lb+L` is even.
- The real harmonics are orthonormal and Condon–Shortley-free, with `m > 0` the cos type and
  `m < 0` the sin type. This is the engine's convention throughout (`docs/conventions.md`).
- Every term of U is positive, so there is no cancellation. The first term is formed in logs,
  with the four normalisations folded in; the rest come from the ratio of consecutive terms.

## Code

| File | What |
|---|---|
| `engine/eri/include/fourier_sto/one_centre_eri.hpp`, `src/fourier_sto/one_centre_eri.cpp` | `one_centre_eri(a, b, c, d)`; `build_one_centre_patch(...)`, which finds every one-centre slot of a packed tensor and its value, threaded over atoms. |
| `engine/eri/src/fourier_sto/one_centre_tables.inc` | **Precomputed constants, committed.** The 2,229 nonzero real Gaunt coefficients for orbital l <= 4 (L <= 8), plus n! and ln n! for n <= 170. |
| `engine/eri/tools/generate_one_centre_tables.py` | Generates the `.inc`. Exact Racah 3j in `Fraction`s, then 60-digit `Decimal`s, rounded once to double. Standard library only; run it only to change the table. |
| `engine/eri/src/fourier_sto/eri_output.cpp` | `PackedEriWriter(..., OneCentreMode::exact)` builds the patch in its constructor. `write()` copies, patches and writes only the 1 Mi-value HDF5 chunks that hold one-centre slots. `finish()` fails unless every slot was written exactly once. |

The work runs on the CPU, not the GPU: lactose (C12H22O11) in a DZP basis has 169,620 one-centre integrals at
~35–100 ns each. There is no extra disk I/O, because the overwrite happens while the tensor
streams into `eri.h5`. A separate pass afterwards would have to rewrite ~1,000 checksummed
8 MB chunks.

The output file records it in the root attributes `one_centre` (`"closed_form"` | `"none"`) and
`n_one_centre`. `ft_eri` prints one stdout line:

```
ONE_CENTRE mode=exact count=169620 evaluate_ms=18.512 apply_ms=402.877 max_abs_correction=3.125e-04
```

`max_abs_correction` is the largest |closed form − contraction| over the overwritten entries.

## Validation

- `engine/eri/tests/test_one_centre_eri.cpp` (`ctest -R one_centre`):
  - The ten 50-digit test vectors below agree to <= 5e-15 relative with Apple libm, and <= 6.2e-15 with glibc. The test allows 1e-14.
  - Every Gaunt coefficient agrees with exact Gauss–Legendre × uniform-phi quadrature of the
    test's own real harmonics to 1.8e-15.
  - The 8-fold symmetry holds.
  - The patch matches a brute-force quartet scan.
- Water in a single-zeta basis, all 122 one-centre integrals: closed form vs gto-eri (the
  Gaussian-expansion reference, converged to 1e-11) agree to max 7.5e-13. The contraction's values,
  using the test fixture's options (K = 40), are off by up to 1.1e-3.

### Test vectors (orbitals n l m (zeta))

| integral | reference (Eh) |
|---|---|
| (1s1s\|1s1s), zeta 24.4 = 5 zeta/8 | 15.25 |
| (1s1s\|1s1s), zeta 34.8 | 21.75 |
| (1s(34.8) 2s(11.35) \| 1s(34.8) 2s(11.35)) | 0.78337152001460175 |
| (2p0 2p0 \| 2p0 2p0), zeta 16.05 | 6.2820703125000037 |
| (2p1(16.05) 2p-1(10.45) \| same) | 0.22241676819999240 |
| (3d1 3d1 \| 3d1 3d1), zeta 3.1 | 0.85719959077380992 |
| (4f0 4f0 \| 4f0 4f0), zeta 2.2 | 0.47172106508806794 |
| (1s1s(34.8) \| 1s(34.8) 2s(11.35)) | 3.6820213517008855 |
| (2p0 2p0(16.05) \| 1s(34.8) 3s(6.7)) | 0.17136503097374756 |
| (3d0 3d0(6.9) \| 4f0 4f0(2.2)) | 0.55569904846826446 |
