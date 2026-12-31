# The long-range operator erf(ω r)/r

Range-separated hybrid functionals split the Coulomb operator into a short-range and a long-range part,

    1/r = erfc(ω r)/r + erf(ω r)/r,

and need exchange with the long-range one. In momentum space the split is a factor:

    FT[erf(ω r)/r](k) = 4π/k² · exp(−k²/4ω²).

Everything in `canonical-filon-contraction.md` holds with that factor under the momentum integral.

## Where the factor goes

The Filon rule interpolates the pair-density amplitudes at N nodes and integrates the interpolant exactly
against the Bessel kernel. The factor is known in closed form, so it joins the kernel, not the
interpolated amplitude:

    W_{i,λ}(D) = ∫₀^K L_i(k) exp(−k²/4ω²) j_λ(kD) dk.

Nodes, pair densities, rotations and the contraction are those of 1/r; only the weight table changes
(`FilonGrid::operator_factor`, and the device table in `ft-eri/src/cuda/moments.cu`). With ω = 0 the code
takes the same path as before.

## Band and tail

At K = 12ω the factor is exp(−36) ≈ 2·10⁻¹⁶. The interval [K, ∞) contributes nothing at double precision,
so the momentum tails of the 1/r engine are not used. For ω = 0.3 the band is [0, 3.6] instead of [0, 40],
which is why fewer nodes (48) and degrees (26) are enough: high multipoles of a pair density about an
atom matter at large k.

## Same-centre pair densities

The 1/r engine replaces its one-centre and two-centre ERIs by closed forms, and those do not exist here.
The two-centre pair densities are resolved by the standard radial grid at these small momenta. The
same-centre ones are not always: the grid's equal panels reach out to an r_max set by the most diffuse
function, so a tight core on the same atom falls inside one panel (errors up to 6·10⁻⁴ for ζ = 50 next
to ζ = 0.45). Those need no grid at all. The product of two STOs on one centre has the exact transform

    ∫₀^∞ r^n e^{−βr} j_L(kr) dr = 2^L L! (n−1−L)! k^L ρ^{−(n+L+1)} C^{(L+1)}_{n−1−L}(β/ρ),   ρ² = β² + k²,

with n = n_a + n_b, β = ζ_a + ζ_b and C the Gegenbauer polynomial. Its recurrence has no cancellation at
any k, unlike the finite Hankel sum the tail rule uses at k ≥ K, which loses all digits as k → 0
(`sto_radial_transform_small_k`, tested against 50-digit values). With ω > 0 `ft_eri` always uses it for
the same-centre rows.

## Reference

`gto-eri-gpu --omega W` evaluates the same operator over Gaussians, where it amounts to replacing the
reduced exponent α = pq/(p+q) by αω²/(α+ω²) and scaling the integral by ω/√(α+ω²). It shares nothing
with the momentum-space method.
