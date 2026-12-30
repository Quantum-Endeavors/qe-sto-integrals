# gto-eri-gpu — independent reference STO ERIs on the GPU

A second, independent way to compute STO two-electron integrals, used to check `ft_eri`. Each STO
(exact real solid harmonic x `r^(n-1-l) e^(-zeta r)`) is expanded in s Gaussians by the trapezoid
rule on an exact integral representation (not a fit); the Gaussian integrals are done by
McMurchie-Davidson; the expansion is refined (26 -> 120 Gaussians per STO) until **three
consecutive levels agree** to `max(abs_tol, rel_tol |I|)` (defaults `1e-13` / `1e-12`). It is slow
next to `ft_eri` but shares none of its numerics, so agreement between the two is meaningful.

It computes a whole **shell quartet** at once: a shell's 2l+1 real harmonics share one radial
Gaussian expansion, so all (2la+1)(2lb+1)(2lc+1)(2ld+1) integrals share every primitive quantity
(pair exponents and centres, Boys values, R tables). Per primitive quartet the device accumulates

    W_i[c][a] += sum_b C^ket_k[c][b] (-1)^|b| R_ik[a+b]

and per bra primitive pair `I[b][c] += sum_a C^bra_i[b][a] W_i[c][a]`, with b and c the spherical
component pairs. Sums run in a fixed order (per output over kets, Kahan per thread, a fixed tree
over bra pairs), so results do not depend on tiling, stream or thread count (tested). The Boys
function below T = 35 is an 8-term Taylor table with step 0.05 (~1e-16 relative). Primitive
quartets below the Schwarz bound `--screen-tol` (1e-21) are skipped.

Limits: l <= 3 per shell; any n >= l + 1.

## Use

```sh
gto-eri-gpu blocks plan.json quartets.json [-o out.json] [--streams 4] [--device 0]
gto-eri-gpu request request.json        # a list of single integrals, JSON results on stdout
gto-eri-gpu clusters clusters.jsonl -o out_dir [--streams 4] [--shard i/n] [--min-centres 3]
gto-eri-gpu bench [--l 3,3,3,3]
# shared options: --rel-tol --abs-tol --confirm N (consecutive agreeing levels after the first, 2)
#                 --omega W (> 0: erf(W r12)/r12 instead of 1/r12) --screen-tol --start-level --max-level
```

**`blocks`** — given a plan (`docs/plan-format.md`) and a list of shell quartets, output every
component. `quartets.json` is `{"shell_quartets": [[a, b, c, d], ...]}` (shells numbered in plan
order) and/or `{"orbital_quartets": [[mu, nu, lam, sig], ...]}` (each mapped to the shell quartet
that holds it; duplicates computed once). Output:

```json
{"method": "gto-eri-gpu", "options": {...},
 "blocks": [{"shells": [a,b,c,d], "first_orbitals": [...], "l": [...], "level": 3,
             "converged": true, "seconds": 0.03, "values": [...], "errors": [...]}],
 "not_converged": 0}
```

`values[((ia*nb + ib)*nc + ic)*nd + id]` is `(first_a+ia, first_b+ib | first_c+ic, first_d+id)`
with `i_x = m_x + l_x`; `errors` is the last level-to-level change (a bound on the previous level's
error). Progress lines `progress: i/N blocks` go to stderr. Exit status 3 if a block did not
converge. This is the mode the `qe-sto-integrals validate` command uses.

**`request`** — `{"integrals": [{"functions": [{"n", "l", "m", "zeta", "center": [x,y,z]} x 4]}]}`.

**`clusters`** — the reference-dataset generator (`dataset/README.md`). One `<cluster_id>.bin` per
cluster, written atomically: `"GTOGPU1\0"`, `uint64 n`, `uint64 slot[n]`, `double value[n]`,
`double error[n]`, `uint8 level[n]`, `uint8 converged[n]`, sorted by packed slot; a line per
cluster in `done.jsonl`; existing `.bin` files are skipped, so an interrupted run resumes.

## Validation

`ctest -R gto_eri_gpu` (GPU): the H2 closed form; one-centre (1s)^4 and (2pz)^4; the sum rule for
l = 1..3; tiling independence (bitwise); and one-centre (ns ns|ns ns) closed forms for n = 1..5 at
zeta 0.45..40 (tolerance `max(1e-13, 1e-12 |I|)`). During development it also agreed with an
independent CPU implementation of the same expansion (not shipped) to 1.75e-14 on random shell
quartets (l = 0..3, zeta 0.4-200, 3-4 centres), and on 150 dataset entries to 2.2e-14.

The expansion's upper cut-off follows the tightest function on the same centre (`expand_radial`).
Until 2026-12-11 it was fixed relative to each function's own exponent, which left integrals with a
tight and a diffuse function on one atom slightly low, while successive levels still agreed: one-centre
(1s 1s | 1s 1s) with exponents 7 and 0.625 by 8.8e-13, with 40 and 0.52 by 5.9e-12. With 3- and
4-centre integrals the effect was at most 4e-15 on a sample of 24 such quartets, so reference
values for those are unaffected at the 1e-12 level.

## Throughput (V100-SXM2 16 GB, rel 1e-11, abs 1e-13, screen 1e-21)

| shell quartet (l) | integrals | levels | seconds | primitive quartets/s |
|---|---|---|---|---|
| 0000 | 1 | 7 | 0.011 | 7.5e8 |
| 1111 | 81 | 7 | 0.028 | 2.2e8 |
| 2222 | 625 | 7 | 0.16 | 2.8e7 |
| 3333 | 2401 | 8 | 1.88 | 3.0e6 (~27 % of FP64 peak) |

On reference-dataset clusters (4 streams, 2 shells per centre) it averages ~8,500 integrals/s.
