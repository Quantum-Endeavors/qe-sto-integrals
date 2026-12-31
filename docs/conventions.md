# Conventions

Every number this engine produces follows the conventions below. Most "the integrals are wrong"
reports turn out to be a mismatch in one of them: check ordering, phases and the packed index
first.

## Units

Atomic units throughout: lengths in **bohr**, energies in **hartree**, exponents in **bohr⁻¹**.
Input geometries must state their units (`angstrom` or `bohr`); angstrom is converted with
1 bohr = 0.529177210903 Å (CODATA 2018).

## Basis functions

A basis function is a normalized real Slater-type orbital

    phi(r) = N_n(zeta) r^(n-1) e^(-zeta r) S_lm(theta, phi)
    N_n(zeta) = (2 zeta)^(n + 1/2) / sqrt((2n)!)

with `r`, `theta`, `phi` measured from the function's own atom.

**Real spherical harmonics `S_lm`** are orthonormal on the sphere and carry **no Condon–Shortley
phase**:

    S_l0  = K_l0 P_l(cos theta)
    S_lm  = sqrt(2) K_lm P_l^m(cos theta) cos(m phi)       m > 0
    S_l-m = sqrt(2) K_lm P_l^m(cos theta) sin(m phi)       m > 0
    K_lm  = sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!)

where `P_l^m(x) = (1-x²)^(m/2) d^m P_l/dx^m` (no `(-1)^m`). So every harmonic is a polynomial in
x, y, z with the sign you would write down by hand:

| l | m = −l … l |
|---|---|
| 1 | y, z, x |
| 2 | xy, yz, 3z²−r², xz, x²−y² (each times its positive normalization) |
| 3 | y(3x²−y²), xyz, y(5z²−r²), z(5z²−3r²), x(5z²−r²), z(x²−y²), x(x²−3y²) |

Programs that number Gaussian functions differently (PySCF, for example, orders p as x, y, z)
need no reordering to run SCF on these integrals, since S, H and the ERIs come from the same
basis; reorder only when mixing with integrals or orbitals from another program.

## Orbital order

Basis functions are numbered 0 … N−1:

1. atoms in input order;
2. within an atom, shells sorted ascending by `(n, l, zeta)`;
3. within a shell, `m = −l, …, l`.

`/basis` in the result file lists every function with its atom, n, l, m, zeta and normalization,
so a reader never has to recompute the order.

## Matrices

`S`, `T`, `V` (nuclear attraction, sum over all nuclei of `-Z_A/|r - R_A|`), `H = T + V` and the
dipole matrices `<mu|x_k|nu>` (origin at (0, 0, 0), no nuclear part) are full `N x N` symmetric
arrays in this order. With `run --x2c` there are also `W = <grad mu|V|grad nu>` (the sum over x, y and z, with
the sign of V, so its diagonal is negative) and `H_x2c`.

## Two-electron integrals

Chemists' notation, `(mu nu|lam sig) = ∫∫ phi_mu(1) phi_nu(1) r12⁻¹ phi_lam(2) phi_sig(2)`.
All functions are real, so the 8-fold symmetry holds and only unique values are stored:

    pair_index(a, b) = max(a,b) (max(a,b) + 1) / 2 + min(a,b)
    slot_index(i, j, k, l) = pair_index(pair_index(i, j), pair_index(k, l))

`/eri` has `T = M(M+1)/2` values, `M = N(N+1)/2`, and `(i j|k l)` is `eri[slot_index(i, j, k, l)]`
for any order of the indices. This is the layout PySCF calls 8-fold packed (`ao2mo` "s8").
