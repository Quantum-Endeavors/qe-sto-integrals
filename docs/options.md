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
| one- and two-centre ERIs | exact (closed forms) | `methods/one-centre-closed-form.md`, `methods/two-centre-exact.md` |
| exact (AA\|BC) pass | on when some ζ > 25, or the molecule has an f shell (since 1.0.1); never for a single atom | without it, s/p/d (AA\|BC) entries stay within ~1.4e-11 up to ζ ≈ 24 and need the pass above; with f shells, dataset v3 found 2.0e-10 at ζ 24.5 and ~5e-11 already at ζ < 10 without it, 3.3e-11 with it (`methods/three-centre-aa.md`) |

## One-electron matrices (`sto-build-core-matrices`)

| option | value |
|---|---|
| `radial_panels`, `radial_order` | 64, 22 |
| `angular_n_u` × `angular_n_phi` | 48 × 96 |
| `tail_exponent` | 30 |
| `becke_iterations` | 3 |

S and T are exact regardless (closed forms); these settings govern V and the dipoles. The radial
grid's outer radius follows the most diffuse function and is cut into equal panels, so a tight 1s
next to diffuse functions (K, Ca; to a lesser degree Na, Mg, S) needs many of them: 16 panels left
V up to 0.3 Eh too attractive, 64 bring the tested molecules below 1e-7 Eh (`accuracy.md`). Since
1.0.2 the first panel is also halved towards the nucleus until its innermost piece is at most
3/ζ_max wide, which exponents of about 40 and more next to very diffuse functions need.
