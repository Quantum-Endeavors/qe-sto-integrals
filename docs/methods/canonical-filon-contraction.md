# Canonical bond-frame contraction with the transformed Filon rule

*Written 2026-09-27 with the format-6 implementation; edited for this repository. Development
host: Tesla V100-PCIE-16GB (sm_70), CUDA 12.6, GCC 13.3, OpenBLAS, HDF5 2.x. In this repository
the pair representation is generated on the GPU by `ft_eri` (`engine/ft-eri`) and handed to the
contraction in memory (section 11); the contraction itself is `engine/eri`. Validation figures
quoted from development used tools that are not part of this repository (an earlier
CPU contraction backend and a Python generator of the same representation); they are kept because
they are how the method was checked.*

## 1. What the contractor computes

For canonical real-orbital pairs `p = (mu <= nu)`, `q = (lambda <= sigma)`,

    C_pq = (4 pi)^2/(2 pi^2) * int_0^K dk  sum_{X, Y} A_{pX,qY}(k),

where `X` runs over the one or two local components (Becke-partitioned
expansion centres) of `p`, `Y` over those of `q`, and `A` is the exact
angular contraction of the two components' multipole expansions across the
displacement `D = X - Y`:

    A_{pX,qY}(k) = sum_m [u^{X,m}_p(k)]^dagger T^m(kD) u^{Y,m}_q(k),
    T^m_{ll'}(kD) = 4 pi sum_n a_bar^{|m|}_{n,ll'} i^n j_n(kD).

`u^{X}` are the component's complex multipoles rotated into the frame whose
z-axis is along `D`; `a_bar` are the universal fused Legendre-product
coefficients (`legendre_coefficients_L22.h5`). The outside factor
`(4 pi)^2/(2 pi^2) = 8` is applied exactly once as the alpha of each task's
final GEMM (`kContractionOutsideFactor`); the `4 pi` of the coupling lives in
the effective operator (section 4) exactly once; **no other factor exists**.

Three things changed relative to the dense pipeline:

1. the persistent multipoles are the canonical bond-frame products of
   section 2 (sparse azimuthal channels),
2. the radial integral is the transformed Filon rule of section 4, so the
   pointwise weights `w_i j_n(k_i D)` are replaced by moment weights
   `W_{i,n}(D)` folded into the effective nodal operators, and
3. only the **half spectrum `m >= 0`** of the complex displacement-frame
   operands is ever formed (section 3a): the densities are real, so
   `u_{L,-m} = (-1)^(L+m) conj(u_{L,m})` in every frame, the coupled ket
   inherits the relation, and the `-m` term of the `m`-sum is the complex
   conjugate of the `+m` term — `sum_m conj(u_m) v_m = conj(u_0) v_0 +
   2 sum_{m>0} Re(conj(u_m) v_m)`, exactly. Rotate/couple outputs and the
   GEMM's K dimension shrink from `(lmax+1)^2 = 529` to
   `(lmax+1)(lmax+2)/2 = 276` per node (caffeine: 1.63 s -> 0.93 s).

## 2. The persistent representation the contractor consumes

Format 6 (`fourier_sto_canonical_pair_multipoles`) stores, per **canonical
component** (a canonical shell-pair product `(m'_a, m'_b)` expanded about one
of its block's two centres), only its azimuthal channels: for a distinct-
centre block the bond frame `Q_f` has its z-axis from the lower centre row
`A` to the higher row `B`, the two orbitals' azimuths coincide, and the
product `tau_{m'_a}(phi) tau_{m'_b}(phi)` contains only the orders
`M in {|m'_a| + |m'_b|, ||m'_a| - |m'_b||}` of a single trigonometric type
(sine iff exactly one of `m'_a, m'_b` is negative; the sine `M = 0` channel
vanishes). Same-centre pairs are stored in the global frame with the exact
finite `L` range `max(M, |l_a - l_b|) .. l_a + l_b` (parity `l_a + l_b`).
Each channel is one real signed order `M_s` (`+M` cosine, `-M` sine) and a
retained `L` sequence; `value(c, k, j)` sits at
`component_value_offsets[c] + k * n_values[c] + j` in the flat `radial/values`
dataset. Water: 49,920 values instead of 1,980,576 for a dense `[C][N][H]`
table at the same 96 nodes (2.5 %); caffeine: a 249 MiB file (105 MiB
payload) instead of the 9.6 GiB dense cache at 384 nodes.

The global (real-orbital) products are recovered by the block-diagonal maps

    rho_{mu nu} = sum_{m'_a m'_b} K[(mu,nu),(m'_a,m'_b)] rho_{(m'_a,m'_b)},
    K = Rreal^{(l_a)}(Q_f)[m_mu, m'_a] Rreal^{(l_b)}(Q_f)[m_nu, m'_b],

with `Rreal` the real Wigner matrix `Y^R_{lm}(u) = sum_{m'} Rreal_{mm'} Y^R_{lm'}(Q_f u)`.
`K = I` for same-centre blocks (their canonical products are the packed pairs
`mu <= nu` themselves — the packed basis is never pushed through an
unrestricted Kronecker product). An incomplete shell in the input keeps the
full canonical product set and selects only the requested rows of `K`.

The frame -> displacement rotation the contraction needs is the composite

    u_L = G^{(L)}(D_hat) Rreal^{(L)}(Q_f) rho_bond_L,

of which only the channel columns `|M'| <= m_max` are ever formed
(`frames/rotation_columns` holds `Rreal^{(L)}[m, M']` for `|M'| <= m_max`;
`rotations/real_to_u` holds the directed `G^{(L)}(D_hat) = (-i)^L S^{(L)} C^{(L)}`
records per centre-row pair exactly as before).

## 3. Task schedule and the canonical -> global transform

`build_contraction_plan` (`contraction_plan.cpp`) keeps the one-task-per-
unordered-centre-pair schedule (largest first) but each task now carries two
index spaces: its **canonical** component ranges (the GEMM operands) and its
**global** component ranges (what the packed output indexes). The bra is the
larger canonical set (the fused ket kernel is proportional to ket columns).
Per centre row the plan builds a CSR map `CenterTransform`
(`global[g] = sum_e values[e] canonical[columns[e]]`) from the cache's
`transforms/` sub-blocks (two-centre shell pairs) and unit rows (same-centre
blocks). After the GEMM the task matrix is transformed on the device,
`B_global = K_X B_canonical K_Y^T` (two CSR kernels, O(nnz x columns), a few
percent of a task), and a **closed-form scatter** accumulates it into the
packed output: entry `(a, b)` of the global matrix lands on
`packed_pair_pair_index(owner[a], owner[b])` (`contraction_plan.hpp`), a
same-centre task emits its upper triangle only, a two-centre task weighs the
`p == q` self term by 2, and when two X–Y pairs `p != q` meet in both orders
`(p_X, q_Y)`, `(q_X, p_Y)` the lower-indexed entry's thread adds both terms in
matrix-index order while the other skips (`pair_component_on_center` finds
the partner from `pairs/component_ids`). That is exactly the term order the
retired per-entry `ScatterPlan` tables produced, so results are bitwise
unchanged — but nothing is enumerated or sorted at planning time any more
(section 10). Every task also lists the distinct bond frames of its
components (`CenterTask::frames`).

### 3a. Half spectrum of the complex operands

For a real function `rho(r_hat) = sum c_{Lm} Y_{Lm}` the complex coefficients
obey `c_{L,-m} = (-1)^m conj(c_{L,m})`, and a proper rotation preserves the
relation (the rotated function is still real). With the plane-wave factor
`(-i)^L` of `u = G rho`: `u_{L,-m} = (-1)^(L+m) conj(u_{L,m})`. The ket
`v_{L,m} = sum_{L'} i^(L+L') tcal^{|m|}_{LL'} u_{L',m}` (`tcal` real, even in
`m`) satisfies the same relation, so `conj(u_{L,-m}) v_{L,-m} =
conj(conj(u_{L,m}) v_{L,m})` and

    sum_{L,m} conj(u_{Lm}) v_{Lm} = sum_L [ conj(u_{L0}) v_{L0} + 2 sum_{m>0} Re(conj(u_{Lm}) v_{Lm}) ],

which is real (the `m = 0` entries are real for even `L` and imaginary for
odd `L`, so their product is real). Both backends therefore store the
stacked split-complex operands over the half-spectrum index `L(L+1)/2 + m`,
`m = 0..L` (`half_harmonics`/`half_index`, `contraction_plan.hpp`), the
couple stage multiplies the `m > 0` outputs by 2, and the real GEMM has
K = `2 k_chunk (lmax+1)(lmax+2)/2`. The `D = 0` path is untouched: its
operands are the dense *real* coefficients `rho^R_{LM}` (no conjugate
redundancy), K = `k_chunk (lmax+1)^2`, and one stacked allocation holds
either (`2 * 276 >= 529`). The identity was verified during development as a
consequence, not assumed: a CPU backend of the half-spectrum contraction was checked against a
dense complex reference, and the CUDA stages against that backend element by element.

## 4. Transformed Filon rule and effective operators

Nodes (`filon.hpp`, shared with the generator):
`theta = arctan(k/s)`, `theta_K = arctan(K/s)`, `N` Chebyshev roots
`x_i = -cos((2i+1) pi/(2N))` in **ascending** order (root `x_j =
cos((2j+1)pi/(2N))` sits at `i = N-1-j`), `theta_i = theta_K (1+x_i)/2`,
`k_i = s tan(theta_i)`. Default configuration `K = 40 bohr^-1, N = 96,
s = 8` (the task's initial `s = 2` was measured and is worse, section 7).

Moment weights (`moment_weights`):

    W_{i,lambda}(D) = int_0^K L_i(arctan(k/s)) j_lambda(kD) dk
                    = (2/N) sum'_n T_n(x_i) mu_{n,lambda}(D),
    mu_{n,lambda}(D) = int_0^pi cos(n phi) j_lambda(k(phi) D) |dk/dphi| dphi,

computed by composite 16-point Gauss-Legendre in `phi` (panels grow with `D`
so the Bessel phase advances at most `pi/2` per panel, at least
`max(48, ceil(N pi/5))` panels resolve `cos(n phi)`), then the exact Chebyshev
synthesis. The Jacobian is inside `W`; weights are signed and never clipped.
`D = 0`: `W_{i,lambda>0} = 0`, `W_{i,0}(0) = int_0^K L_i dk`.
`build_moment_table` evaluates every unique task distance in parallel on the
host — one thread per CPU the process may use (the cgroup CPU quota, not the
machine: `threads.hpp`), each distance's Chebyshev synthesis as chunked
single-threaded DGEMMs (caffeine, 276 distances: 0.27 s; C20H42, 317
distances to 43 bohr: 0.6 s — section 10); the table
`[n_distances][N][2 lmax + 1]` is uploaded once (caffeine: 9.5 MiB).
Recomputing every distance with doubled panels changed the table by at most ~1e-14 on every
workload measured.

Effective nodal operators (`coupling_tables.cpp`, `operator_kernel`): with
`n = l + l' mod 2` the phase `i^n = i^(l+l') (-1)^((n-l-l')/2)` splits off, so

    tcal^mu_{i,ll'}(D) = 4 pi sum_n a_bar^mu_{n,ll'} (-1)^((n-l-l')/2) W_{i,n}(D),
    Tcal^m_{i,ll'}(D)  = i^(l+l') tcal^{|m|}_{i,ll'}(D),

which the couple kernel applies with the phase as sign/swap arithmetic — the
identical structure to the retired `tau`, with `w_i j_n(k_i D)` replaced by
`W_{i,n}(D)`. One distance's operator (`[N][sum_mu d_mu^2]`, 3.2 MiB at
`N = 96, lmax = 22`) is assembled on the device per task (~20 us) and reused
while consecutive tasks share a distance. `Tcal_i` is not the pointwise
`T^m(k_i D)`: it carries the quadrature and is signed, so no pointwise
operator-norm or positivity assertion applies to it.

Zero displacement: `Tcal_i = W_{i,0}(0) I`, so a same-centre task
reconstructs both operands in the global frame (bra plain, ket scaled by
`W_{i,0}(0)`) and runs one real GEMM — no rotation, no complex workspace.

## 5. CUDA backend (`cuda_contraction.cu`, `kernels.cu`)

Everything is resident (the payload is 10-40x smaller than the dense table,
so the staged and streamed loading modes were removed; construction fails
with a byte breakdown if the resident set plus workspaces exceeds free
memory). Tasks alternate between **two sets** (stacked bra/ket workspaces,
task matrices, a GEMM stream each), served by one
*prep* stream (composite, operator, rotate, couple): the prep of task t+1
overlaps the GEMM of task t, and the GEMMs of consecutive tasks may overlap
each other. Events order every hazard (a GEMM waits for its set's prep, a
prep waits for the GEMM that last read the set, each scatter waits for the
previous task's scatter), and the packed output is accumulated in task
order on stream-ordered scatters, so the result is bitwise identical to the
single-stream schedule (`--no-pipeline` restores it for measurement — the
measured gain is small, 3-6 % on caffeine, because the skinny DGEMMs already
occupy every SM; the infrastructure is kept because it costs nothing and
helps the many-small-task workloads). The per-task frame tables travel
through double-buffered pinned staging with asynchronous copies; no per-task
host synchronization remains.

| stage | stream | kernel | work |
|---|---|---|---|
| composite | prep | `composite_kernel` | `Gamma_L = G_L Rreal_L[f]` for each frame slot of the task (slot 0 = global frame copies `G`'s columns); `(lmax+1)^2 (2 m_max+1)` complex values per frame (42 KiB at `m_max = 2`), rebuilt per task, never persisted |
| operator | prep | `operator_kernel` | `Tcal` for the task's distance from the moment table (skipped while the distance repeats) |
| rotate (bra) | prep | `rotate_kernel` | one block per (component, k-tile of `rotate_k_tile` nodes); channels outer, **one thread per output `(L, m >= 0)`** inside each channel's degree range (thread `h % blockDim` owns output `h` in every pass, so the two-channel accumulation needs neither atomics nor barriers); the frame's composite is read from the L2-resident global table (`--composite-shared` stages it in shared memory instead — measured slower, section 8); written stacked `[c][re/im][k][H_half]` |
| couple (ket) | prep | `couple_kernel` | one block per (component, k): the same sparse rotation into shared memory, then one thread per half-spectrum output `(L, m >= 0)` sweeps the row-contiguous effective-operator line of its `m` block, applying `i^(l+l')` as sign/swap arithmetic and the factor 2 for `m > 0` (adjacent threads share operator lines, so the loads broadcast; no reductions) |
| GEMM | GEMM | cuBLAS (`blas.cu`) | `8 * U^T V`, one DGEMM per block of 8 nodes, or a few when terms are left out (section 5a) |
| D = 0 | prep + GEMM | `reconstruct_kernel` + real GEMM | global-frame real reconstruction, K = `k_chunk H` |
| transform | GEMM | `transform_kernel` x2 | `K_X B K_Y^T` through the per-centre CSR maps |
| scatter | GEMM | `scatter_kernel` | one thread per global matrix entry; packed index and partner term by formula (section 3), no tables |

Launch defaults (V100, chosen from launch-parameter sweeps on caffeine): rotate block 256,
couple block 256, `rotate_k_tile` 8, composites in global memory,
pipelining on. Progression on caffeine (whole contraction, resident, median
of 5): dense archive 21.45 s -> first canonical kernels 4.40 s -> race-free
thread-per-output rotate/couple with global-memory composites 1.72 s ->
pipelining 1.63 s -> half spectrum **0.93 s**. The GEMM remains the dominant stage; its
K dimension shrank 4x with the node count and 2x with the half spectrum,
and further reduction would need to give up the GEMM formulation (section
8).

During development the CUDA stages were compared one by one against a CPU implementation of the
same contraction, and two GPU runs were required to be bitwise identical (which is what caught a
thread-ownership race in an intermediate rotate kernel).

### 5a. Terms left out

At node `k` the operator `Tcal` is the truncated multiplication by `exp(i k'.D)` averaged over the node's Lagrange
polynomial. Multiplying by a phase is a contraction, so the norm of `Tcal` is at most
`Lambda_k = int |L_k(k')| dk'` (times the operator's factor for the long-range integrals). Leaving the degrees
`>= L` of node `k` out of the bra therefore changes an entry by at most

    8 Lambda_k |bra component, degrees >= L| |ket component|

and the same with bra and ket exchanged. Rotations keep the norm within a degree, so these norms are those of the
stored channel values. `--contraction-tolerance` is the allowance per entry, split evenly over the nodes and the two
sides. `ft_eri` keeps every degree by default (0); `qe-sto-integrals run` allows 1e-14. With an allowance, a component's degrees that are negligible even
against the largest partner in the molecule are not formed at all, on either side, and the GEMMs leave out what is
negligible for the pair at hand.

A GEMM needs rectangles. So the components of each centre are sorted by the degree they need and cut into at most 12
classes, and the stacked rows are ordered by degree within blocks of 8 nodes. The cheapest set of GEMMs that covers
every pair of classes comes from a small cost model: joining classes multiplies some negligible terms, but small GEMMs
run far below the peak rate. The nodes of the momentum tail are always taken in full. The code is
`degree_truncation.{hpp,cpp}`.

Multiplying the small terms in single precision was tried and dropped: a large SGEMM is slower than a DGEMM on an A100
(13.7 against 18.8 Tflop/s), because only double precision uses its matrix units.

## 6. Numerical validation (measured during development)

| check | result |
|---|---|
| canonical reconstruction vs dense global generator at identical nodes, every water pair/slot (s..g; axes; reversal) | 5.6e-15 abs |
| channel selection rule vs analytic `2 pi`, `+-sqrt2 pi` values, all `|m| <= 4` | exact |
| real Wigner map vs direct evaluation, `l <= 6`, generic/pole/axis directions | 4e-15 |
| moment identities `sum_i W_{i,0} = Si(KD)/D`, `sum_i W_{i,1} = (1 - j_0(KD))/D`, polynomial exactness, refinement (M vs 2M), direct cardinal route (`engine/eri/tests/test_filon.cpp`) | 1e-15 .. 1e-13 |
| explicit unfused reference contraction vs the fused CPU and CUDA contractions, all 406 water entries | 2.3e-14; CUDA vs CPU 3.3e-16 |
| Filon (`N=96,s=8`) vs refined GL-1536 direct radial integration, same retained representation | water 1.1e-12, a ten-atom test 1.9e-14 (max abs) |
| every two-centre `(1s^2|1s^2)` entry of the alkanes C8-C20 vs the exact analytic Coulomb integral | <= 7e-10 beyond 15 bohr, 2.2e-10 beyond 40 bohr (a fixed GL-384 rule was off by up to 1.7e-2 there: it does not resolve `j_n(kD)` at large `D`; the Filon moments do, per distance) |
| Schwarz, eigenvalues, 1s self-integrals, symmetry | no violations above rounding; no negative eigenvalues below 1e-12 of the largest |

Today the end-to-end accuracy is measured against the gto-eri reference dataset (`dataset/`,
`docs/accuracy.md`). (Two- and one-centre entries are overwritten by exact values, so these
contraction figures matter for three- and four-centre entries.)

## 7. Radial configuration

Against a refined direct integration (1536 Gauss-Legendre nodes on the same
`[0, 40]`, same dense representation; the archived 384-node rule agrees with
it to 3e-15):

| N | s | water max abs | ten max abs (189-entry sample) |
|---|---|---|---|
| 96 | 2 | 6.1e-10 | 1.0e-11 |
| 96 | 4 | 3.9e-12 | 3.9e-14 |
| 96 | 8 | 1.1e-12 | 1.9e-14 |
| 96 | 16 | 1.2e-14 | 2.1e-14 |
| 96 | 32 | – | 2.7e-12 |
| 64 | 4 / 8 | 6.1e-10 / – | – / 2.7e-13 |
| 128 | 4 / 8 | 1.7e-12 / 2.5e-14 | – / 3.4e-15 |
| 192 | 4 | 2.8e-14 | – |

`s = 2` compresses `k in [10, 40]` into 10 % of the `theta` range, which
under-resolves compact core densities (O 1s, zeta = 7.66); `s = 32` starts to
under-resolve the diffuse `zeta = 1` functions of `ten`. `s = 8` is the
production default; every value is a plan option (`k_max`, `k_scale`,
`k_nodes`) and none is a universal accuracy guarantee — `reference/gto-eri-gpu` is the tool to
re-validate a new basis class.

## 8. Rejected alternatives (measured or derived)

- **Composite via two rotations (bond -> global -> displacement)**: keeps
  the dense `(2L+1)^2` rotation per (component, k) that dominated the old
  profile; the direct composite reduces per-(component, k) rotation work from
  16,215 complex to <= 2 x 529 complex-real terms.
- **Contracting in the bra's bond frame** (dense ket rotation per partner
  frame instead of a dense D-frame GEMM): 24 partner frames per task make
  the per-(ket, k) rotation cost comparable to the GEMM it would replace.
- **A persistent per-(frame, D) composite table**: `n^3` records (C20H42:
  242k x 42 KiB) — rebuilt per task instead (0.008 s of 0.93 s on caffeine).
- **Shared-memory staging of the composite** (`--composite-shared`): the
  ~50 KiB staging limits the rotate/couple kernels to one block per SM;
  measured 2.33 s vs 1.72 s serialized on caffeine (V100). The composite is
  L2-resident, so reading it from global memory wins; staging stays as an
  option for architectures with larger shared memory.
- **Warp-per-axial-task coupling** (one warp per `(mu, l)` sweeping both
  signed `m`, warp reductions): 1.0 s vs 0.43 s for the thread-per-output
  form on caffeine — the reductions and the sparse warp utilisation at small
  `mu` blocks cost more than the coalescing they bought.
- **Single-stream schedule**: rotate + couple (0.6 s) and the GEMM (1.0 s)
  use different resources (bandwidth vs FP64 pipes); running them back to
  back leaves each idle in turn (measured on caffeine).

## 9. Running

The contraction is run by `ft_eri` (`engine/ft-eri/README.md`); its numerical options
(`k_max`, `k_scale`, `k_nodes`, `lmax`, ...) are plan options, and the `qe-sto-integrals` driver
picks them (`docs/options.md`).

## 10. Setup cost (2026-10)

Measured on the development host with the file-based predecessor of `ft_eri` (V100; caffeine and
C20H42), the setup around the contraction was reduced from ~5.5 s to 2.0 s (caffeine) and ~47 s to
11.2 s (C20H42):

| Phase | caffeine before -> after (s) | C20H42 before -> after (s) | What it was |
|---|---|---|---|
| planning | 1.7 -> 0.004 | 18.3 -> 0.03 | `build_scatter`: one entry per (global component, global component) pair — ~4x the ERI count — sorted per task into segment tables; `build_center_transform`: every centre scanned every transform sub-block for every block |
| host table assembly | ~0.8 -> 0 | ~7 -> 0 | concatenating the scatter tables for upload |
| upload | 0.32 -> 0.24 | 2.35 -> 0.98 | 3.2 GB of scatter tables on C20H42 (device "tables" 4755 -> 955 MiB) |
| moment table | 0.89 -> 0.27 | 2.74 -> 0.62 | threads sized to the machine instead of the cgroup CPU quota (throttled); scalar triple loop -> chunked single-threaded DGEMM per distance |
| GEMM algorithm search | 0.62 -> 0 | 1.58 -> 0 | removed |
| contraction | 0.88 -> 0.92 | 7.25 -> 7.36 | unchanged within noise |

Outputs agreed with the previous binary to 7e-16 absolute (max |ERI| 4.8); the scatter change is
bitwise exact (same term order), the moment table's DGEMM summation order rounds differently.
`ft_eri` removes the remaining large setup item, the directed rotation records, by generating them
on the device.

## 11. In-memory representation and device-resident inputs

`ft_eri` drives this contraction without a cache file. `PairCache(CacheStorage, Metadata)` builds
the representation from in-memory tables (`CacheStorage::payload_detached` marks a payload that is
not host-readable — `RadialValues(detached_size)` — and rotation records that are generated on
demand, so the record validations are skipped and `extract_contraction_inputs` leaves
`radial`/`rotations` empty); `RotationRecordSource` (`fourier_sto/rotation_source.hpp`) supplies
one directed record per task to `ensure_composites`; and `CudaContraction` takes
`resident_payload`, `rotation_source` and `resident_moments`, adopting a device payload and moment
table instead of reading, computing and uploading them.
