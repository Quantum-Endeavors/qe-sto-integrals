# Engine options

`qe-sto-integrals run` always uses the automatic options below (`qe_sto_integrals.options.
auto_options`); they are the options the reference service uses, and a test
(`python/tests/auto_options_cases.json`) keeps the two identical. They are recorded in the result
file (`/meta` `options_json`). Call `ft_eri` directly to choose others.

## Two-electron integrals (`ft_eri`)

| option | value | why |
|---|---|---|
| `k_max` (K) | 40 bohr⁻¹ | momentum cutoff of the contraction; the tail beyond it is added separately |
| `k_scale`, `k_nodes` | 8, 96 | transformed Filon rule on [0, K] (`methods/canonical-filon-contraction.md` §7) |
| `lmax` | 34, or **38** if any f function has ζ < 1.0 | single-centre expansion of the pair densities; 34 is within 7e-13 of 38 without f, 3.7e-12 with f ζ ≥ 1.0, and diffuse f pairs need 38 |
| `radial_panels`, `radial_order` | 96, 16 | radial grid of the pair densities; 48 panels under-resolve tight functions (ζ ~ 37–39) on a shared atom with diffuse partners |
| `projection_n_u` | 48 | angular projection |
| `tail_exponent` | 45 | radial extent: `r_max = R + 45/beta_min` |
| `becke_iterations` | 4 | sharpness of the Becke split between the two atoms of a pair |
| momentum tail | **Taylor-model** (`--tail-model`) when every shell has l ≤ 3 and ζ ≤ 0.62 K = 24.8; else **rational-Filon** with 12 nodes (`--tail-nodes 12`); **none** for a single atom | the omitted [K, ∞) leaves 3-/4-centre ERIs off by up to ~2e-7; both tails remove it, agreeing to ≤ 1e-14 where both apply; the Taylor model is cheaper. A single atom has only one-centre ERIs, which are exact without a tail |
| `--contraction-tolerance` | 1e-14 | allowance per ERI for angular degrees left out by a proven bound (`methods/canonical-filon-contraction.md` §5a). ERIs change by at most ~1e-15, which is rounding; `ft_eri`'s own default is 0 and keeps every term |
| one- and two-centre ERIs | exact (closed forms) | `methods/one-centre-closed-form.md`, `methods/two-centre-exact.md` |
| exact (AA\|BC) pass | on when some ζ > 25, or the molecule has an f shell (since 1.0.1); never for a single atom | without it, s/p/d (AA\|BC) entries stay within ~1.4e-11 up to ζ ≈ 24 and need the pass above; with f shells, dataset v3 found 2.0e-10 at ζ 24.5 and ~5e-11 already at ζ < 10 without it, 3.3e-11 with it (`methods/three-centre-aa.md`) |

**Heavy atoms** (`run --x2c`): with three or more atoms and an exponent above 50 or n above 5, `k_max` is 192,
`k_nodes` 461 and `radial_panels` 1500, and the tail is rational-Filon. At the values above a tight core beside a
diffuse function leaves up to 1.4e-7 in an (AB|AC) entry (`accuracy.md`). The time hardly changes, because the exact
passes dominate for such molecules; 3000 panels ran out of memory on a 40 GB GPU already at N = 73.

## Long-range two-electron integrals (`run --long-range OMEGA`)

A second `ft_eri` run with the plan option `omega`. erf(ω r)/r has the Fourier transform of 1/r times
exp(−k²/4ω²) (`methods/long-range-operator.md`), so the momentum band is short and smooth:

| option | value | why |
|---|---|---|
| `k_max` | 12 ω | the factor is exp(−36) ≈ 2e-16 there; no tail is needed or accepted |
| `k_scale`, `k_nodes` | 5 ω, 48 | 48 nodes agree with 64 to ≤ 1e-15; 40 to 8e-14, 32 to 2e-11 |
| `lmax` | 26 | within 2e-16 of 34; 22 within 9e-14 |
| `radial_panels`, `radial_order`, `projection_n_u`, `tail_exponent`, `becke_iterations` | 96, 16, 48, 45, 4 | as above |
| `--contraction-tolerance` | 1e-14 | as above |
| one-, two- and three-centre exact passes | off | they are closed forms for 1/r |
| same-centre pair densities | exact transforms (always, with `omega` > 0) | a tight core next to a diffuse function on one atom needs a finer radial grid than the equal panels |

**Heavy atoms**: with an exponent above 50 or n above 5 `radial_panels` is 1500, here with any number of atoms, because no exact
pass replaces the two-centre ERIs.

ω must lie in [0.1, 0.5], the range checked against `gto-eri` (`accuracy.md`); at ω = 1 these settings
leave up to 1e-11.

## Steps of a geometry optimization (`--accuracy geometry-step`)

`run`, `plan` and `check` take `--accuracy full` (the default) or `--accuracy geometry-step`. The second one sets
`--contraction-tolerance 1e-8` for both sets of ERIs and changes nothing else. It is meant for the intermediate
geometries of an optimization, where the integrals are computed again and again. Compute the final geometry, and
every energy that is reported, with the default. The result file records the options that were used. What it changes
and saves is in `accuracy.md`.

## One-electron matrices (`sto-build-core-matrices`)

| option | value |
|---|---|
| `radial_order` | 14 (Gauss-Legendre nodes per radial panel) |
| `panel_width` | 0.9 bohr |
| `angular_points` | 3470 (Lebedev rule, exact to degree 101) |
| `tail_exponent` | 30 |
| `point_tolerance` | 1e-15 |

S and T are exact regardless (closed forms); these settings govern V and the dipoles. The radial
panels follow each atom: the first is 3/ζ wide for its tightest function, the next ones double up to
`panel_width` or a quarter of the distance to the nearest atom, whichever is smaller, and they grow
again outside the molecule until the most diffuse function has decayed to exp(−`tail_exponent`). So
tight cores next to diffuse functions need no special setting. A grid point is skipped when it can
change no matrix entry by more than `point_tolerance`; that leaves out half to two thirds of the
points of a larger molecule.

With `run --x2c` two things change: `x2c` is true, which adds W (`methods/scalar-x2c.md`), and `radial_order` is 18.
X2C is for heavy atoms, where 14 nodes leave up to 1.3e-8 Eh in an entry of V and 18 less than 1e-9 (`accuracy.md`).
