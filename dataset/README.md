# Reference ERI dataset (gto-eri, 3- and 4-centre)

Reference values of 3- and 4-centre STO ERIs, computed with gto-eri (converged Gaussian expansion;
`../reference/gto-eri-gpu/`). They are for checking `ft_eri`, with and without its momentum
tails. This directory holds the generator and the packer; the dataset file itself is published
separately (`../docs/accuracy.md`).

## Pipeline

```sh
python make_clusters.py qm7.mat --extra extra_geometries.json -o clusters_2500.jsonl --clusters 2500
python make_clusters.py qm7.mat --extra extra_geometries.json -o clusters_abcd.jsonl --clusters 2000 \
       --four-centre-fraction 1 --shells-per-centre 3 --min-centres 4 --id-prefix q --seed 2
gto-eri-gpu clusters clusters_2500.jsonl -o out_2500 --streams 4 --shard i/3            # per GPU
gto-eri-gpu clusters clusters_abcd.jsonl -o out_abcd --streams 4 --min-centres 4 --shard i/3
python assemble.py <(cat clusters_2500.jsonl clusters_abcd.jsonl) out_2500 out_abcd -o gto_eri_reference.h5
```

Inputs:
- `qm7.mat`: the public QM7 set (http://quantum-machine.org/data/qm7.mat, sha256
  `fd6c26c1…9ee6ea`; 7165 molecules, coordinates in bohr).
- `extra_geometries.json` (optional): a JSON list of `{"Z": [...], "xyz": [[x, y, z], ...]}`
  (bohr). The published dataset used 16 public molecules this way (lactose, cocaine, atenolol,
  caffeine, aspirin, benzene, …).

## What is in it

A **cluster** is 3 or 4 centres taken from a real molecule, each with 2 STO shells (3 in the
ABCD supplement). For each cluster the dataset holds **every unique 3- and 4-centre entry** of
its packed ERI tensor. The orbitals are in the planner's order, so a cluster's `plan` (its JSON
line) can be handed to `ft_eri` as is, with the desired `options`. Look entries up in ft_eri's output
through its `lookup/pair_index_lut`: its `eri/values` order is not the planner slot (`dataset_io.ft_eri_positions`).

- **Shells**:
  - types (n, l) = (l+1, l) and (l+2, l) for l = 0..3
  - zeta on 100 log-spaced values in [0.4, 200]
  - the 800 combinations are dealt from a shuffled deck, so they appear equally often
- **Geometry**: a random atom of a molecule plus 2 or 3 atoms within 6 bohr of it. Tuples are
  classified by shape and distances, and drawn until every bucket has its share:
  - **shape**: line / triangle for 3 centres; line / plane / 3d for 4. Tolerance 0.05 bohr.
  - **distances**: equal / some_equal / distinct. Tolerance 0.02 bohr.
  - Rare buckets are searched exhaustively and their real tuples reused up to 4 times.
  - Only the regular tetrahedron needs synthetic tuples: QM7 has two real ones (8 uses), and the
    other 230 (base) / 278 (supplement) are synthetic, with edges drawn from QM7's pairwise
    distances.
- **Supplement** (`q…` clusters, `min_centres = 4`): 2000 four-centre clusters with 3 shells per
  centre, computing only ABCD entries. In a 4-centre cluster only 24/256 of the index combinations
  touch all four centres, so the base set alone has few of them.
- **Dropped**: entries that came out **exactly 0** (every primitive quartet below the 1e-21
  Schwarz bound: tight functions on distant centres; 41 % of the base set's entries). They are
  counted per cluster in `/clusters/n_zero`, not stored.

Tolerances: rel 1e-11, abs 1e-13, Schwarz 1e-21 (gto-eri-gpu's default rel is now 1e-12).
During generation, 500 sampled entries were cross-checked against an independent CPU
implementation of the same expansion (not shipped). `error` is the last
level-to-level difference, i.e. a bound on the *previous* level's error. The median for
|value| > 1e-8 is 4e-16.

Layout: see `assemble.py`'s docstring (`/integrals/*` columns, `/clusters/*`, root attributes).
`flags` bit 1 marks entries whose four zetas are all ≤ 16, the domain of the Taylor-model tail.

## Dataset v3 (the supported envelope)

v2 (above) has shells with n − l ≤ 2 only, so it does not cover the 3s, 4s and 4p shells of
Na–Ca, and its exponents run to 200. v3 samples exactly the supported envelope
(`../docs/input-format.md`): Z 1–20, l ≤ 3, l + 1 ≤ n ≤ min(5, l + 4), 0.45 ≤ ζ ≤ 50. Each entry
also carries the **engine's own value** at its automatic options (`/integrals/engine`), so
`engine − value` is the engine's error, entry by entry.

`bash run_v3.sh` does everything on one GPU machine (build, clusters, reference, engine, packing,
summary). The sets:

| prefix | clusters | shells | geometry |
|---|---|---|---|
| `s` | 2000 | synthetic: the 13 envelope shell types × 100 log-spaced ζ in [0.45, 50], 2 per centre | QM7 + `small_molecules.json`, shape/distance buckets as in v2 |
| `q` | 1000 | the same, 3 per centre; four-centre entries only | as `s` |
| `r` | 600 | QE-DZP-V2 (`../basis-sets/`), 3 of the element's shells per centre | `small_molecules.json` (Li–Ca, F, noble gases), elements kept |
| `h` | 600 | QE-DZP-V2 shells of Na–Ca (drawn uniformly), 3 per centre | QM7 tuples, elements substituted, scaled up so no pair is closer than the sum of covalent radii |
| `t` | 300 | synthetic; the first centre has one shell at ζ 0.45 and one at ζ 50 | as `s` |
| `f` | 300 | synthetic; every centre has an f shell with ζ < 1 (diffuse f) | as `s` |

`small_molecules.py` builds `small_molecules.json`: 52 molecules with the elements QM7 lacks,
from rounded experimental bond lengths and angles (not optimized; an integral depends only on
the centres and shells). `check_high_n.py` checks gto-eri(-gpu) against exact one-centre values
for n − l = 3 and 4 first (CPU: worst 3.9e-14 over 70 integrals); a separate internal cross-check
of 12 three- and four-centre quartets with n − l = 3, 4 against an independent four-centre code
agreed to 1.1e-16. `engine_compare.py` runs `ft_eri` per cluster with
`qe_sto_integrals.options.auto_options` (the options `qe-sto-integrals run` picks for that
cluster's shells), and `summary.py` reports the engine's error by centre pattern, n − l, l, ζ,
shell set and edge case.

v2's recipe is unchanged: `make_clusters.py` with its default options produces v2's clusters
exactly.
