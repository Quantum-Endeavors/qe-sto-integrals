# Infinite momentum tail: shared-pole rational Filon rule (implementation notes)

*Implementation notes, edited for this repository. Development host: Tesla V100-SXM2-16GB
(driver 560.35.03, CUDA 12.6), GCC 13.3. This file is the map of what was built and where; paths
are relative to `engine/`.*

## 1. What the program computes now

Every packed ERI of the fused program is

    ERI = [existing contribution on 0 <= k <= K]  +  [new contribution on K <= k < inf],

where the first term is the canonical bond-frame / transformed-Filon
contraction exactly as before (bitwise, when the tail is off) and the second
is the same *retained* angular representation (Becke partition, `lmax`,
canonical channels, exact angular coupling) integrated over the rest of the
half-line with the shared-pole rational rule of section 3. Nothing is
fitted; no pole is optimized; no cusp model exists. `ft_eri ... --tail-nodes M`
turns it on (`M = 0`, the default, is the previous program).

## 2. Repository map (what the audit found; paths the tail touches)

| concern | where it lives | tail interaction |
|---|---|---|
| orbital definition, normalization, plan hash | `ft-eri/src/plan.cpp` | read only; `N r^{n-1} e^{-alpha r} Y_lm`, integer `n`, `l <= 8` storable (production `l <= 4`) |
| shell / product / channel metadata (canonical bond-frame products, azimuthal channels `M_s`, retained degree ranges, `K` transforms) | `ft-eri/src/layout.cpp` (`canonical.py`) | the same channels carry the tail rows; `build_canonical_layout(..., n_k)` now receives `N_low + M` |
| Becke partition (3 iterations of `(3x - x^3)/2`) | `ft-eri/src/math.cpp` `becke_weight`, device copy in `generator.cu` | unchanged; applied by the tail pass exactly as by the low band |
| canonical sparse multipole generation (projection + radial transform) | `ft-eri/src/cuda/generator.cu` | generalized into *row passes* (§4) |
| exact special cases returning full infinite-domain ERIs | **none exist** in the fused program or `eri`: every entry is the finite-band contraction, so no path had to be protected from a double tail. The only exact routine the tail adds is a *pair-transform* evaluator (same-centre products), used inside the band-plus-tail route, never as a full-ERI shortcut |
| low-band nodes and moments | `eri` `filon.{hpp,cpp}` (host), `ft-eri/src/cuda/moments.cu` (device) | untouched; the tail table is appended per distance (§5) |
| angular coupling, rotations, effective operators | `eri` `coupling_tables.cpp`, `kernels.cu`, `wigner.cpp` | untouched; they index `k` as an opaque shared index |
| GPU contraction | `eri` `cuda_contraction.cu` | two hooks only (§6) |
| cache serialization / validation | `eri` `pair_cache.{hpp,cpp}` | `Metadata::tail`, node-axis validation, `describe()` |
| ERI output | `eri` `eri_output.cpp` | root `tail_nodes`, group `plan/tail` |
| public entry point | `ft-eri/src/main.cpp` | `--tail-*` flags, timing lines `tail`, `tail-gen`, `tail-mom` |

Pre-existing option `tail_exponent` (real-space cutoff `r_max = R_AB + tau /
beta_min`) is unrelated to the momentum tail and keeps its name.

## 3. The rule (`include/ft_eri/tail_rule.hpp`, `src/tail_rule.cpp`)

Map, with `K` the plan's `k_max`, `beta_cap = 70` and
`a^2 = K (sqrt(K^2 + beta_cap^2) - K)` (40.31² at K = 40):

    v(k) = C/(k^2 + a^2),  C = K^2 + a^2,  eta = a^2/C,  chi(k) = sqrt(C) k/(k^2 + a^2) = sqrt(v(1 - eta v)).

**Nodes/weights.** The `M`-point Gaussian rule of `w0(v) dv = v^4 |dk/dv| dv =
(sqrt(C)/2) v^{5/2} (1 - eta v)^{-1/2} dv` on `[0, 1]` — *not* Gauss–Jacobi,
the `(1 - eta v)^{-1/2}` factor is part of the measure. Construction
(`TailRule::make`): Newton-polished Gauss–Legendre seed in `s = sqrt(v)` (the
seed integrand `2 s w0(s^2)` is analytic on the closed interval, so the
discrete measure represents every polynomial moment to rounding;
`n_seed = 400` default, convergence shown with 100–1600), Lanczos/Stieltjes
with full reorthogonalization for the recurrence coefficients of the
orthonormal `p_n`, Sturm bisection + Newton for the roots of `p_M`, and
`g_i = 1/sum_n p_n(v_i)^2`. No Vandermonde solve, no eigen-decomposition.
Nodes are stored ascending in `k` (the cache convention); `M = 16` spans
`k = 40.18 … 347.3`, `M = 24` to 505, `M = 32` to 663.

**Parity.** Every retained radial transform is `R_l(k) = k^l x (even function of k)`
and the coupling selects Bessel order `lambda ≡ l + l' (mod 2)`, so an
odd-`lambda` bilinear amplitude carries one factor `k`. Interpolated quantity:
`Bcal_lambda(v) = B_lambda(k)/(v^4 chi^{lambda mod 2})`, a polynomial-friendly
function of `v` for every exact rational family (its nearest singularities are
the transformed poles `v = C/(a^2 - beta^2)`, balanced symmetrically about the
interval by the choice of `a`: `x = 2v - 1 = ±2.97` for `beta = 0` and
`beta = 70`, geometric convergence `≈ 5.8^{-M}`).

**Weights.** `W_{i,lambda}(D) = g_i sum_n p_n(v_i) mu_{n,lambda}(D)`,
`mu_{n,lambda}(D) = int_K^inf v^4 chi^{eps} p_n(v) j_lambda(kD) dk`, and the
*stored* table is the parity-folded `What_{i,lambda} = W_{i,lambda}/chi_i^{eps}`
(`tail_weights`, `tail_weight_table`). `D = 0`: `What_{i,0} = g_i`, all other
orders zero (exact). Evaluation of `mu` (`tail_moments`), per distance:

* real axis `[K, k_b]`, `k_b = max(K, (lambda_max + 1)^2/D)`: composite 16-point
  Gauss–Legendre; panels in `v` (width 1/8, halving toward `v -> 0` so the
  degree-31 polynomials are resolved) split into `k`-uniform sub-panels whose
  Bessel phase `D dk` is at most `phase_per_panel` (default `2 pi`; `pi/2`
  changes nothing above 1e-15, see the test);
* the remainder `[k_b, inf)`: exact contour deformation onto the vertical line
  `k = k_b + i s/D`, `int_{k_b}^inf f(k) j_lambda(kD) dk = Re[(i/D) int_0^inf
  f(k_b + is/D) h^{(1)}_lambda(k_b D + is) ds]`; `f` has poles only at `±ia`
  (never enclosed), `h^{(1)}` decays like `e^{-s}` and is evaluated by its
  exact finite form (DLMF 10.49.6), well conditioned because
  `k_b D >= (lambda_max+1)^2`; Gauss–Legendre in `s` on `[0, 64]`.
  No inverse-power series, no exponential integrals, no truncation.

Cost: ~5k real-axis points + 192 contour points per distance at
`lambda_max = 44`; ~12 ms per distance single-threaded, threaded over
distances with the cgroup-aware pool (`tail_weight_table`).

**Fingerprint.** `TailRule::canonical_json()` (sorted keys, Python float
repr) and its SHA-256 identify the rule; both go into `Metadata::tail` and the
ERI file.

## 4. Tail samples (`include/ft_eri/tail_samples.hpp`, `src/tail_samples.cpp`, `src/cuda/generator.cu`)

The momentum axis of every canonical component is `N_low` Filon rows followed
by `M` tail rows holding `R~(k_i) = R(k_i)/v_i^2`. The bilinear algebra of the
unchanged contraction then yields `B_lambda/v^4`, which the folded weights
complete to `sum_i What_{i,lambda} B~_lambda(k_i)` — one shared radial index,
no `M^2` contraction, no per-quartet work.

**Same-centre components — exact.** For two integer-`n` STOs on one centre
the generator's own factorization is `h(r,u) = N_a N_b r^{n_a+n_b-2} e^{-beta r}
Pbar_{l_a}^{|m_a|}(u) Pbar_{l_b}^{|m_b|}(u)`, so each channel value is

    value(c,k,j) = I(M_s; m_a, m_b) N_a N_b G_L J(n_a+n_b, L, beta, k),
    J(n,L,beta,k) = int_0^inf r^n e^{-beta r} j_L(kr) dr
                  = Re[(-i)^{L+1} sum_{m=0}^{L} i^m a_m(L+1/2) k^{-m-1} (n-m-1)!/(beta - ik)^{n-m}],

with `G_L` the polar projection integral on the generator's own
Gauss–Legendre rule (exact for the polynomial integrand). The complex-Laplace
form is exact and, accumulated in 80-bit `long double`, agrees with a 40-digit
reference to 3e-16 over `n <= 14, L <= 8, beta in [0.5, 70], k in [40, 663]`
(`tests/tail_samples_check`); the derivative recurrence
`(-d/dbeta)^t Q_L` form is the *independent* reference implementation
(`tests/tailref/sto.py`) and loses ~3 digits at `t = 10, beta = 70` in double,
which is why the production evaluator uses the Laplace form. `J` requires
`n >= L + 2`, which every STO product satisfies (`l <= n - 1`). The evaluator
is a host routine (`exact_same_center_tail_samples`, 20 ms for caffeine's 220
components) and `upload_exact_tail_samples` writes the rows. Non-integer or
contracted radial forms are not in the plan format; nothing else is routed
here.

**Two-centre (Becke) components — numerical, refined.** `generate_payload`
was restructured into *row passes* (`RowPass`: a set of `k` nodes, per-node
scale, payload row offset, per-block radial grids, block scope, kernel
strategy). The low band is pass 0 with the blocks' production grids and the
original kernels (its numerics and output are unchanged — bitwise); the tail
is pass 1 with the rule's nodes, scale `1/v_i^2` folded into the Bessel
table, row offset `N_low`, and per-block *tail grids* (`tail_radial_grid`):
the block's segments `[0, R_AB]`, `[R_AB, r_max]` with at least the production
panel count and enough 16-point panels that `k_tail_max x dr <=
tail_phase_per_panel` (default `4 pi`: `tests/tail_samples_check` shows the
samples at their `r_max` floor of 3e-12–2e-11 relative for `pi … 4 pi`, and
`8 pi` losing to 8e-10). The pass never touches the low-band rows; it skips
same-centre blocks unless `--tail-numeric-same-center` (a diagnostic that
reproduces the exact rows). The polar projection (`projection_n_u`
Gauss–Legendre nodes) and the Becke switch are those of the low band.

The tail grids are 30x finer than the production grids (caffeine: up to
11,700 nodes per block at `M = 16`), which turned the low band's per-thread
kernels into the critical path (1.9 s on caffeine against a 0.9 s
contraction); the tail pass therefore uses a different kernel strategy, with
the summation orders of the low band left alone:

* the axial tables are stored `[table][u][r]` (r fastest) so that threads
  over `r` coalesce (this one is shared with the low band and bitwise neutral);
* the density of a chunk is materialized as `H[g][col][r]` and projected by
  one cuBLAS GEMM per azimuthal order, `rho^T = H^T W_M^T`, instead of the per-thread polar loop whose
  48-double private array spilled out of L1 on the long rows;
* the radial transform runs as one stacked-degree GEMM
  `C[(L' k), (L col)] = sum_r B_{L'}[k][r] rho_L[col][r]` whose diagonal
  degree blocks are the transforms — a 23-fold waste of flops that is still
  3–6x faster than cuBLAS's batched skinny GEMMs (which cannot parallelize a
  reduction over 10–30k nodes) and than a split reduction kernel
  (`--tail-transform 0|1|2` keeps all three; 1 is the default);
* scratch is bounded (`tail_scratch_budget_bytes`, 2 GiB) by narrowing the
  GEMM chunks, then by fewer streams;
* the per-block tail grids (C20H42: 1,891 grids, 23.6M nodes) are built on
  the host thread pool and concatenated in one pass, since that bookkeeping
  was a third of the tail pass on the largest workload.

Measured on caffeine (`--profile-generation`, serialized stages, M = 16): the
tail pass 1.92 s -> 0.27 s (Bessel 28 ms, axial 49 ms, projection 91 ms,
transform 127 ms, host preparation 43 ms); the exact same-centre rows cost
20 ms on the host, and the host tail-weight table (160 ms on 19 threads)
runs in a `std::async` task during the device generation. C20H42 (1,891
blocks): 1.96 s device + 0.4 s host at M = 16, 1.40 s + 0.3 s at M = 12.
The exact rows go to the device from one pinned staging buffer on a non-blocking stream: as
2,870 synchronous pageable copies (caffeine, a TZP set) they queued behind the three-centre pass's
transfers, 0.3 s -> 43 s, and the contraction started 50 s late (whole run 276 -> 263 s on an
A100 with the fix).

## 5. Moment tables (`include/ft_eri/moments.hpp`, `src/cuda/moments.cu`)

`device_moment_table_with_tail` builds the device low-band table as before
and interleaves the host tail table per distance with two strided
`cudaMemcpy2D`, giving `[n_distances][N_low + M][2 lmax + 1]` — the layout the
contraction's operator kernel already reads. `extended_zero_weights` is
`W_{i,0}(0)` of the Filon grid followed by `g_i`.

## 6. Contractor hooks (`eri`, minimal and defaulted)

* `fourier_sto::TailOptions` in `Metadata` (`n_nodes`, `k_match`, `beta_cap`,
  `scale2`, `method`, `rule_sha256`); `k_nodes` validation allows
  `n_nodes = k_nodes_filon + tail` with the Filon nodes below `k_max` and the
  tail above it; `describe()` prints the extension; a cache file may carry an
  optional `metadata/tail` group (none does today).
* `ContractionInputs::n_tail`; `CudaContraction` builds its Filon grid from
  the first `n_k - n_tail` nodes and takes `resident_zero_weights`; a
  tail-extended cache *requires* resident moments and zero weights (the
  contractor cannot reconstruct a rule it does not know).
* The packed ERI file gains root attribute `tail_nodes` (0 = finite band
  only) and, when > 0, `plan/tail` with the rule parameters, fingerprint and
  node momenta. An old output or cache never silently becomes full-domain:
  the attribute is absent/0 there.

An output without a tail is bitwise the same as before the tail existed.

## 7. Command line

    ft_eri plan.json -c legendre_coefficients_L34.h5 -o eri.h5 --tail-nodes 16
        [--tail-beta-cap 70] [--tail-scale2 A2] [--tail-seed 400]
        [--tail-phase 12.566]         # Bessel phase per radial panel of the tail grids (4 pi)
        [--tail-moment-phase 6.283]   # Bessel phase per real-axis panel of the weights (2 pi)
        [--tail-k-break-factor 1]     # k_b = factor (lambda_max+1)^2 / D
        [--tail-transform 1]          # tail radial transform: 0 per-degree GEMMs, 1 stacked GEMM, 2 split reduction
        [--tail-numeric-same-center]  # diagnostic
        [--profile-generation]        # adds the tail stage split

Output lines: `tail` (rule), `tail-gen` (numerical blocks, largest grid,
device time, scratch, exact components and host time), `tail-mom` (host
weight table time and size). `--host-moments` cannot be combined with a tail.

## 8. Tests and reference tools

| what | where |
|---|---|
| rule: nodes/weights/recurrence vs the Python reference, mass, polynomial exactness `2M-1`, cardinal identity, D = 0, small-D continuity, refinement | `tests/tail_rule_check.cpp` + `tests/data/tail_rule_reference.json` (ctest `tail_rule`) |
| Python reference rule, two-piece moments, mpmath cross-checks | `tests/tailref/rule.py` |
| exact STO transform (two independent exact forms + 40-digit reference) | `tests/tailref/sto.py`, `tests/data/tail_sto_reference.json` |
| exact evaluator vs the generator at the Filon nodes (production grid floor) and vs the refined numerical generation at the tail nodes | `tests/tail_samples_check.cpp` (ctest `ft_eri.tail_samples_water_dzp`, GPU) |
| analytic 1s anchors (self, Coulomb, hybrid, equal-exponent exchange; finite-band pieces) | `tests/tailref/anchors.py`, `tests/make_tail_plans.py`, `tests/run_tail_stress.py` |
| sample-generation convergence at fixed rule | `tests/tail_generation_convergence.py` |
| rotation/translation invariance with p/d shells (shell-traced invariants) | `tests/tail_rotation_check.py` |

## 9. Not done / known gaps

* The low band is deliberately untouched: its same-centre rows could use the
  same exact evaluator (that would remove a ~8e-10 real-space floor measured
  during development), a separate change.
* Cusp models: out of scope.
