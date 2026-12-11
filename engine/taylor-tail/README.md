# taylor-tail: fast momentum-tail correction for three- and four-centre STO ERIs

A small standalone CUDA library (`ft_tail`) that computes, for every unique ERI of a molecule,
the part of the integral beyond the momentum cutoff K that a [0, K] integration leaves out:

    (pq|rs) ≈ I_[0,K](pq|rs) + T_K(pq|rs)        T_K = this library

It does **not** touch the [0, K] integral, so it works with any program that produces K-truncated
integrals. It is the uncertified ("tail only") version: no error certificate, no bounds.

## How it works, in one paragraph

Each pair density φ_a φ_b gets a model whose Fourier transform is known in closed form:
the exact product for two orbitals on the same atom; a symmetric two-centre Taylor model of degree
4 (each orbital Taylor-expanded about the other's atom) for pairs on different atoms; or zero for
pairs whose tail is negligible. The models' tails beyond K are then contracted exactly (a
finite power series in K/k, rotated into each pair-of-centres frame), on the GPU, as V = A H Aᵀ.

## Accuracy and speed (16 test molecules H/C/N/O, DZ/DZP/TZ2P, one A100)

- **Accuracy:** degree 4 differs from a degree-10 model by at most 7.3e-15 Eh at K = 40 and
  2.8e-17 at K = 64, over every unique three- and four-centre ERI; the tail itself is up to 3e-7.
  The C++ library agreed with an independent Python implementation (not shipped) to 4e-17.
- **`ft_eri` uses degree 6** (`--tail-degree`, default 6). With a tight-core TZP basis
  (N 1s zeta 11.6) degree 4 differed from degree 6 by up to 2.4e-13 on caffeine (worst error vs
  gto-eri 1.4e-13 -> 2.3e-13); degree 6 here gives the earlier tail's values to 1e-19, at a cost
  of +2% to +12% over no tail (benzene TZP, caffeine, aspirin, C20H42; A100, 2026-10-23).
- **Speed:** measured inside `ft_eri` (median of 5 interleaved runs), K = 40:

  | Molecules | Extra time over `ft_eri` alone |
  |---|---|
  | small (N < 150) | within run-to-run noise (about ±3%) |
  | N = 185–260 | +0.1% to +2.8% (glycine +0.24 s, caffeine +0.04 s) |
  | lactose DZP (N = 455) | +3% (the tail does not fit on the device beside `ft_eri`) |

  At K = 64 the cost is similar but noisier, because `ft_eri`'s own run time varies by several
  per cent from run to run. By itself, the library's GPU-side work is 18 ms (water TZ2P) to
  0.4 s (caffeine DZP), and the tables load in about 40 ms.
- **What makes it fast beside `ft_eri`:**
  - all of its device memory, including the sort and scan scratch, comes from its own
    stream-ordered pool, so it never calls `cudaFree`, which waits for the whole GPU, `ft_eri`
    included;
  - when `ft_eri` keeps its output on the device and the tail fits in spare memory, the tail is
    computed straight away into a buffer beside the contraction, so at the end only a device add
    remains (the integration in `ft-eri/src/main.cpp`);
  - zero channels are dropped and built on the GPU; the coupling tables are batched; rotations
    use only the degree the kept terms need.

## Files

| File | What it is |
|---|---|
| `src/tail_model.hpp` | the API (below) |
| `src/tail_model.cu` | implementation; `#include`s the four kernel files |
| `src/spectra.cu`, `src/polyatomic.cu`, `src/harm.cu`, `src/interval.cuh` | GPU kernels (the interval/error-radius machinery in them is not used here) |
| `../../data/taylor-tail/tail_tables_v1.bin.gz` | geometry-independent tables read at run time (5.4 MB compressed, 43.7 MB raw) |
| `CMakeLists.txt` | builds the static library `ft_tail` |

The tables never need regenerating; they depend on nothing molecule- or basis-specific.
Unpack once:

```sh
gunzip -k data/taylor-tail/tail_tables_v1.bin.gz    # from the repository root
# sha256 of tail_tables_v1.bin: a7ea223f28c5051737498f634d283f5e16d8b95c4eb4ca7762ccf0c0f22f8529
```

## Build

Needs only the CUDA toolkit (cudart, cuBLAS, Thrust), C++17.

```cmake
add_subdirectory(engine/taylor-tail)
target_link_libraries(your_target PRIVATE ft_tail)
```

Inside this repository the top-level CMake builds it for sm_70, sm_80 and sm_90; standalone,
the default architecture is sm_80 (set `CMAKE_CUDA_ARCHITECTURES` for other GPUs). Keep
`--fmad=false`; it is what the library was validated with.

## Using it

```cpp
#include "tail_model.hpp"

std::vector<ft_tail::Center>    centers;   // {x, y, z} in bohr, in ascending center_id
std::vector<ft_tail::OrbitalIn> orbitals;  // {center row, n, l, m, zeta (bohr^-1)}, in orbital_index order
// ... fill from the plan ...

ft_tail::Options opt;
opt.k_max  = 40.0;   // the same K as the [0, K] integral
opt.degree = 4;      // Taylor degree of the two-centre models (the default; see "Accuracy")

ft_tail::TailModel model("tail_tables_v1.bin");   // load once, reuse for many molecules
ft_tail::Timings t = model.run(centers, orbitals, opt,
    [&](size_t offset, const double* tail, size_t count) {
        // tail[i] is the tail of packed ERI (offset + i); ranges arrive in increasing order
        for (size_t i = 0; i < count; ++i) eri[offset + i] += tail[i];   // see "Which ERIs" below
    });
```

`run` uses its own CUDA stream, so it can run on a separate host thread beside other GPU work.

### Output order

Values come in `ft_eri`'s packed upper-triangle order:

- **Pairs:** grouped by atom block (atoms a ≤ b of the pair, centres in ascending `center_id`),
  orbital pairs sorted by orbital index within a block. Pair index p = 0 … M−1, M = N(N+1)/2.
- **ERIs:** (p, q) with p ≤ q at index p(2M − p + 1)/2 + (q − p).

If your ERIs are stored differently, remap.

### Which ERIs to add it to

The library returns a tail for **every** unique ERI, including one- and two-centre ones. Add it
only where your value is a genuine K-truncated integral. In `ft_eri`, one- and two-centre ERIs
come from exact closed forms that already contain the whole integral, so the tail is added only to
the three- and four-centre ones (there, the closed forms overwrite those entries after the tail is
added). Adding the tail to a value that already includes it counts the tail twice.

### Running it beside your own GPU work (optional; this is where the timings above come from)

Two hooks in `ft_tail::Options`:

- **`wait_before_contraction`:** a callback run just before the tail's GPU-heavy contraction stage.
  Block in it until your own big kernels are done, so the two never compete for the GPU. The cheap
  setup stages run meanwhile.
- **`device_sink`:** if set, each block is handed over on the device instead of being copied to the
  host, so you can add it into your own device output with `ft_tail::device_add(dst, src, n, stream)`
  before copying out.

In `ft_eri` (`TailProducer` in `ft-eri/src/main.cpp`, with the `device_chunk_hook` in
`engine/eri`'s CUDA contraction) the tail runs on its own thread from the start of the run. When
`ft_eri`'s output is on the device and the whole tail fits in spare device memory
(`FT_ERI_TAIL_PRECOMPUTE_GB`, default 8), it is computed straight away into a device buffer and
added to each output chunk with one device add. Otherwise it waits in `wait_before_contraction`
until `ft_eri`'s contraction has finished, then adds itself chunk by chunk. For molecules of 300+
basis functions it starts only after `ft_eri` has allocated its GPU memory.

## Limits

- **At least two atoms;** shells up to f (l ≤ 3).
- **ζ_max ≤ 0.62 K** (24.8 at K = 40; the `qe-sto-integrals` driver uses the rational-Filon tail beyond it) **and (K + shift) × (shortest distance) ≥ 8.**
  Components with α > 0.8 K use a series centred at k = −c (the shift); the 160 powers are fully
  converged up to 2 ζ_max / K = 1.24. That covers H–Ca in typical DZ..TZ2P sets. With `shift_on = false`
  (`ft_eri --shift-on false`) the earlier limit K ≥ 2 ζ_max / 0.8 (ζ ≤ 16) applies and `run` throws past it.
- **Only the tail beyond K.** The [0, K] integral's own errors are not addressed.
