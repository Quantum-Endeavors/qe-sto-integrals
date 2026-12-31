# (AA|BC) ERIs: exact potential on a three-centre grid

One- and two-centre ERIs are already overwritten with exact values (`one-centre-closed-form.md`,
`two-centre-exact.md`). This document covers the three-centre entries in which two orbitals
share an atom: (AA|BC) and (BC|AA), with A, B and C distinct atoms. `ft_eri` overwrites them
as the tensor is written. `--three-centre exact` is the default;
`--three-centre off` keeps the contraction's values.

## How wrong the contraction was

Errors are measured against the gto-eri reference dataset (`dataset/`; every value converged to
1e-11 rel / 1e-13 abs). Production settings (K = 40, rational-Filon tail with M = 12):

| clusters | entries | contraction, lmax 26 | contraction, lmax 38 | exact potential |
|---|---|---|---|---|
| 30 tight (zeta_max >= 55) | all (AA\|BC) | 4.7e-2 | 4.7e-2 | 6.9e-13 |
| 20 diffuse (zeta <= 16) | all (AA\|BC) | 9.6e-9 | 2.5e-11 | 3.9e-13 |

- **Tight A densities.** The contraction expands the B-C pair density about single centres and
  integrates momentum on [0, K]. A tight one-centre density on A needs momenta far beyond K. No
  lmax or tail setting repairs this: lmax 26 to 42 leaves it at 4.7e-2.
- **Diffuse functions.** The single-centre expansion of the Becke-partitioned B-C density is
  truncated at lmax. Raising lmax to 38 brings this down to 2.5e-11, but not below.

The worst entries we found were re-checked with gto-eri at rel 1e-14 / abs 1e-17. The dataset
values agree with that check to about 4e-18, so every error in the table belongs to ft_eri.

## Method

The potential of the one-centre density phi_a phi_b on A is closed form (`two-centre-exact.md`):

    V_ab(r) = sum_LM G_ab^LM 4 pi/(2L+1) N_a N_b v_L(r_A) Y_LM(r_A).

Here v_L is a pair of integer-order incomplete gamma functions (`sto_math::PotentialRadial`).
That turns the ERI into a one-electron, three-centre integral of known functions:

    (ab|cd) = int V_ab(r) phi_c(r) phi_d(r) d^3r,   a, b on A; c on B; d on C.

It is evaluated on a Becke multicentre grid over A, B and C only, one grid per atom triple
(A, {B, C}). Other atoms of the molecule play no part.

- **Radial grid.** Gauss-Legendre panels in t = ln r, with r^2 dr = r^3 dt. The grid runs from
  r_min = 1e-5 / zeta_max up to r_max = (largest triple distance) + 70 / (zeta_B,min + zeta_C,min),
  where the c-d product has decayed to e^-70.
- **Angular grid.** A product grid: Gauss-Legendre in cos(theta) times 2 n_theta uniform phi.
- **Cells.** Becke's partition over the three centres, with 4 smoothing iterations (below).
- **Evaluation.** For every kept point, V_ab w is tabulated for every A pair and phi_c phi_d for
  every B-C pair, and a GEMM accumulates result[AA pair][BC pair]. Points are screened on
  w |phi_c| |phi_d| (orbital envelopes, 1e-20); a whole radial node is dropped on the host when
  that bound fails for all its directions. The radials of one A shell pair come from one table of
  Poisson terms e^-x x^k / k! (prefix sums for Q, tail sums for P), one exp per shell pair and
  point (`shell_pair_radials`).
- **GPU** (`cuda/three_centre.cu`, the default when the drivers find a device). Three host
  threads each own an evaluator (its own stream, cuBLAS handle and a fixed 512 MiB budget, taken
  before the contraction sizes its memory) and take triples in turn. A chunk is a run of whole
  radial nodes of one centre; its candidate points are generated in node order (position, Becke
  weight, screening) and a dropped point keeps weight 0 instead of being compacted out. Each cell
  is then contracted plain (tabulate V_q w and phi_u phi_v, one DGEMM) or **factorized**: on a
  node of the cell's own centre, V_q (A's cell) or phi_u (B's, C's) is a radial factor times
  Y_LM, so a strided-batched DGEMM per node first sums the angular functions against the other
  operand and a second DGEMM over (node, LM) applies the radial factors. That puts (L+1)^2 rows in
  place of A's pairs or B's orbitals (~2.7x fewer flops on caffeine/TZP). A cell is factorized
  when a quarter of the budget holds at least 16 nodes' intermediates, else it runs plain.
  When few A pairs are selected, V_q w phi_u (B folded in) is the GEMM operand against phi_v
  instead of V_q w against phi_u phi_v, whichever writes fewer rows. Chunk sizes depend only on
  the triple and the fixed budget, so a value depends neither on the device's free memory nor on
  which device ran it. A triple whose B-C pairs leave no room for one node's points (two heavy atoms
  with over a hundred functions each) is evaluated for half of B's orbitals at a time, on the same grid;
  with the budget cut to 100 MB (`ERI_THREE_CENTRE_BUDGET_MB`, for tests) Te2H2's ERIs change by at most
  2.8e-16. The per-point numerics live in `three_centre_math.hpp` (host/device code;
  an earlier host evaluator built from it agreed with the GPU to ~4e-16). `ERI_THREE_CENTRE_PROFILE=1` prints per-cell GPU times (generate, potentials,
  orbitals, node GEMMs, DGEMM); `ERI_THREE_CENTRE_FACTORIZE=off` (or a subset of `abc`) limits
  which cells may factorize.
- **Host** (no device): triples one after another, each triple's grid build and batches spread
  over all threads, partial sums in 128 fixed chunks added in order (thread-count independent).

### Angular pruning

Inside a centre X, at radius r < d (d = the nearest other centre of the triple), the integrand
is two things multiplied together:
- X's own functions, of degree at most 2 l_A + l_B + l_C;
- the other centres' functions, whose expansions about X converge like (r/d)^L.

So degree D(r) = own + ln(eps) / ln(r/d) is enough, and n_theta(r) = ceil((D+1)/2), between 4
and the full count. With eps = 1e-17 a tight cluster drops from 96 M to 31 M grid points (3.1×).
Its errors are unchanged to the printed digit (7.2e-13 max).

### Why becke 4, not 3 or 5

This was found on cluster c00450: B is a diffuse 5f (zeta 2.05), C a tight 4f (zeta 34.5).
All grids have radial 0.3 / 12 and theta 48 (the earlier tuning).

| becke iterations | AA\|BC max | grid points |
|---|---|---|
| 3 | 2.5e-11 | 12.0 M |
| 4 | 1.3e-13 | 11.5 M |
| 5 | 2.2e-10 | 10.8 M |

- **becke 3: leak.** The cells of B and A still have weight about eps^8 over the tight function
  at C. Seen from B, that function is a spike about 0.04 rad wide, which theta 48 cannot
  resolve. The error is the same for every AA pair, because it is the AA monopole times this leak.
  Radial refinement does nothing for it; theta 24 / 36 / 48 / 60 gives 4.8e-9 / 3.8e-10 /
  2.4e-11 / 3.0e-12.
- **becke 4: fixes the leak.** It also uses slightly fewer points.
- **becke 5: too sharp.** The cell edges become too steep for the grid.

## Grid and validation

Defaults (`ThreeCentreOptions`): radial_step 0.4, radial_order 12, theta_points 48,
becke_iterations 4, prune_eps 1e-17. `ERI_THREE_CENTRE_GRID="step,order,theta[,becke[,prune_eps]]"`
overrides them (tuning only).

Grids scored over every (AA|BC) entry of the 2,500 base clusters of the reference dataset
(44.5 M entries; the pass alone), max error by the largest zeta of the
entry's four functions:

| grid (step, order, theta, becke) | points | zeta <= 8 | zeta <= 50 | zeta > 50 |
|---|---|---|---|---|
| 0.3, 12, 48, 4 (previous default) | 19.4e9 | 4.0e-12 | 5.9e-12 | 1.3e-11 |
| **0.4, 12, 48, 4** | 14.7e9 | 4.0e-12 | 5.9e-12 | 1.3e-11 |
| 0.5, 12, 48, 4 | 11.8e9 | 8.4e-12 | 1.1e-11 | 1.3e-11 |
| 0.3, 8, 48, 4 | 13.1e9 | 1.4e-11 | 1.5e-11 | 1.4e-11 |
| 0.4, 12, 40, 4 | 11.6e9 | 1.2e-10 | 1.3e-10 | 9.4e-11 |
| 0.3, 12, 36, 4 | 13.6e9 | 7.7e-10 | 1.2e-9 | 6.4e-10 |
| 0.3, 12, 48, 3 | 20.1e9 | 2.1e-12 | 4.3e-11 | 7.5e-11 |
| 0.4, 12, 40, 3 | 12.0e9 | 1.1e-11 | 3.3e-10 | 3.6e-10 |

Fewer angular points fail even when every function is diffuse: what theta 48 resolves is the
other centres' nuclear cusps seen through the Becke cells, not the zeta range. Most of the
floor near 5e-12 is the reference's own tolerance (1e-11 relative on values ~0.1).

Becke 4 is kept because of the c00450 case below: becke 3 is fine while every zeta <= 16 but
leaks above (4.3e-11).

## Which entries are evaluated

Without the pass, the contraction (lmax 38, rational-Filon tail M = 12) is off on the same 44.5 M
entries by up to 1.8e-8 when every zeta <= 16, 1.4e-3 when every zeta <= 50 and 7.7e-2 overall.
It is an error for one-centre densities, largest when a function on B or C is tight; pairs with
odd l_A + l_A' (no monopole) are far less affected. The contraction is within 3.9e-12 of gto-eri
only where every function of the entry has zeta <= 4 and l_A + l_A' <= 5; at zeta <= 6 there are
already 9.5e-11 errors. So an A shell pair is evaluated in a triple unless its functions and all
of B's and C's have zeta <= `keep_zeta` (4) and l_u + l_v <= `keep_lsum` (5).

`skip_bound` (default 0, off) also drops a pair when max|V_uv| x max int env_b env_c is below it
and every zeta is <= 16: only there do tiny entries have tiny contraction errors (<= 3.8e-13 for
|value| < 1e-12; with a tight function, entries below 1e-14 can be off by 5.6e-6). On C20H42 it
drops 16% of the triples but almost no grid points (the per-point screening already drops them),
so it saves little. `ERI_THREE_CENTRE_SELECT="keep_zeta,keep_lsum,skip_bound"` overrides all three.

With the defaults the dataset's (AA|BC) entries are within 5.95e-12 of gto-eri for every zeta
<= 50 (1.3e-11, 3 entries above 1e-11, beyond).

## When the pass is needed

The engine's automatic options (`qe_sto_integrals.options.auto_options`, `docs/options.md`) run
the pass only when the molecule has a basis function with zeta > 25. Only the molecule's own
functions count, not elements of the basis set that the molecule lacks.

Measured with the pass off at production options (lmax 34/38 rule, 96 radial panels, K 40, tail
M = 12), against gto-eri dataset v2:

- **Entries like typical all-electron DZ..TZP sets** (s at any zeta, p <= 10.85, d <= 3.5, no f; 456,000 (AA|BC)/(AB|CC)
  entries with zeta <= 23.67): all within 1.4e-11 (24 entries above 1e-11, all with a d at zeta
  0.58-0.80, more diffuse than any d in such sets). A tight 1s on the shared atom fails from zeta
  25.21 (5.2e-11) and 28.58 (3.5e-10): the radial grid and K = 40 no longer resolve it.
- **36 real molecules**, Li..Ca in four DZ/TZP STO sets (caffeine, methionine, chlorobenzene,
  CaCl2, ...): pass on vs off differ by at most 7.2e-12.
- **Not covered by the zeta rule:** f shells and diffuse d. With them the contraction's (AA|BC)
  entries are off by up to 4e-11 already at zeta < 4 (the single-centre lmax cut), 1.3e-9 at 22-24.
  Diffuse f appears in quadruple-zeta sets. Run `ft_eri --three-centre exact` for such work
  (the automatic options do not).

## Cost

A100-SXM4-40GB, whole ft_eri run (lmax 38, tail M = 12), three-centre pass off -> exact:

| molecule | off | exact | triples evaluated (left to the contraction) | max correction |
|---|---|---|---|---|
| water DZP | 0.9 s | 0.85 s | 3 | 3.1e-13 |
| benzene DZ | 2.3 s | 3.8 s | 600 (60) | 6.3e-12 |
| aspirin | 3.2 s | 5.8 s | 3,822 (168) | 2.8e-13 |
| caffeine | 4.1 s | 7.9 s | 5,712 (360) | 1.1e-12 |
| C20H42 | 22.4 s | 46.5 s | 79,020 (34,440) | 2.2e-12 |

The pass runs beside the contraction; the extra wall time is what it adds. An earlier host-thread
version was ~100x slower (caffeine: 480 s on 32 CPUs) and is not shipped. The GPU time is spread over point generation,
potentials, orbitals and the DGEMM (C20H42: 20 / 15 / 8 / 10 s of kernel time); it scales with
the grid points, ~4e5 per triple. With the factorized cells (2026-10-26) the pass alone on
caffeine/TZP (326 functions, 96 radial panels) takes 55 s instead of 75 s, and ft_eri's wait
for it after the contraction 9.9 s instead of 46 s (whole run 229 -> 222 s, the two share the
GPU); the 2,500-cluster dataset, mostly too small to factorize, is unchanged (75 -> 77 s). Values
are the same to <= 7.2e-16. lmax 34 saves ~10% of the whole run (caffeine 6.9 s,
C20H42 41.9 s) for slightly worse diffuse ABCD entries (1.1e-11 vs 5.4e-13).

## Limits

- **l <= 4 on all three atoms.** A triple with a higher l is skipped (`skipped_triples`) and keeps
  the contraction's values.
- **(AB|AC) and (AB|CD) are not covered.** Neither has a one-centre density with a closed-form
  potential, so both keep the contraction's values.
- **(AB|CD) and (AB|AC) remain numerical.** At lmax 38 with every zeta <= 50 they were off by
  2.1e-10 (ABCD) and 4.2e-9 (AB|AC) with 48 radial panels: a tight function (zeta ~40) on the
  shared atom with diffuse partners, under-resolved by the pair cache's radial grid. The
  default is 96 panels since 2026-10-25: ABCD 2.2e-11, AB|AC 4.0e-11 (two
  all-s entries of moderate zeta). With 96 panels the contraction alone also gets (AA|BC)
  entries with every zeta <= 16 to 6.7e-11 (1.8e-8 at 48), not yet enough to widen the keep rule.

Output: the `THREE_CENTRE mode=… count=… triples=… skipped_triples=… unselected_triples=…
shell_pairs=evaluated/total grid_points=… evaluate_ms=… wait_ms=… max_abs_correction=… device=cuda`
stdout line.

Tests: `engine/eri/tests/test_three_centre_eri.cpp` (GPU; two tight dataset clusters against
gto-eri, 4e-14; the slot set, host-thread-count independence, the selection).
