# Scalar X2C: relativity in the one-electron matrix

`qe-sto-integrals run --x2c` adds two matrices to the result file: `/H_x2c`, the scalar relativistic
Hamiltonian that replaces `/H`, and `/W`, the one new integral it needs. Everything else, the ERIs included, is
used as before.

## What it is

Electrons near a heavy nucleus move at a good fraction of the speed of light. That pulls s and p shells in,
pushes d and f shells out, and lowers the total energy by thousands of hartree at radon. X2C ("exact
two-component") starts from the one-electron Dirac equation and removes its positron-like half exactly, within
the basis. What is left has the size and the use of T + V. This is the spin-free, one-electron form
(sf-X2C-1e; PySCF's `sfx2c1e`), with point nuclei. It leaves out:

- spin-orbit coupling, which matters most for the heaviest elements and for open p, d and f shells;
- the relativistic correction to the electron repulsion.

## The matrix W

    W = <grad mu| V |grad nu> = sum_k int V (d_k mu) (d_k nu)

Integrating by parts twice, with lap(V) = 4 pi sum_A Z_A delta(r - R_A):

    W = 2 pi sum_A Z_A mu(R_A) nu(R_A) - 1/2 int V (mu lap(nu) + nu lap(mu))

For a Slater function lap(nu) = [ (n(n-1) - l(l+1)) / r^2 - 2 n zeta / r + zeta^2 ] nu, with r measured from the
function's own atom. So W takes one more matrix product on the grid of V, and no gradients. The two terms cancel by
less than a factor of 5 for a 1s function. A grid point is skipped only if it is negligible for
W / 4c^2 as well, the size in which W enters.

## The Hamiltonian

In the basis {mu} for the large and {sigma.p mu} for the small component, the spin-free Dirac equation is

    | V   T              | |A|     | S   0          | |A|
    | T   W / 4c^2 - T   | |B|  =  | 0   T / 2c^2   | |B| E

Its N upper solutions are the electronic ones. Written in the basis orthonormalized with S^(-1/2), their large
components A are not orthonormal. The usual formulas form X = B A^(-1) and renormalize. They are
equal to replacing A by U, the orthogonal matrix closest to it (from the singular value decomposition):

    H_x2c = S^(1/2) U E U^T S^(1/2)

That needs no inverse, and the eigenvalues of H_x2c are the Dirac energies E by construction. c =
137.03599967994, PySCF's value, is stored with the matrix. The step runs on the CPU
(`python/src/qe_sto_integrals/x2c.py`).

## Using it

Give the SCF program `/H_x2c` where it takes the core Hamiltonian; with PySCF `mf.get_hcore = lambda *a: H_x2c`.
To check the matrix with PySCF: `pyscf.x2c.x2c._x2c1e_get_hcore(T, V, W, S, 137.03599967994)`.

- The best exponents differ between the two Hamiltonians, so heavy atoms need a basis optimized for X2C.
- **Optimizing exponents:** the derivative of a Slater function with respect to ζ needs its partner with n + 1. Add
  the partners to the basis, take the blocks of S, T, V and W that belong to the basis itself, and form H_x2c from
  those. The block of the enlarged basis's H_x2c is a different matrix. The derivative of H_x2c then follows from
  those of S, T, V and W, for example by a central difference of `x2c_hamiltonian`, which takes milliseconds.
- Energies with `/H` and `/H_x2c` cannot be mixed, not even for light atoms (water: 0.05 Eh apart).
- **Kohn-Sham calculations**: `sto-dft-matrices` takes its forces, `energy_total` and starting density from the relativistic Hamiltonian
  whenever the result file has `/H_x2c`, so use that matrix in the self-consistency cycle too (`../kohn-sham-forces.md`).
- Properties near a nucleus (densities, field gradients) computed from the orbitals lack the picture-change
  correction. For dipole moments it is small.

## Range

Elements up to radon, n up to 7 and exponents up to 50000 (`../input-format.md`). The ERIs of one or two atoms are all
exact (`one-centre-closed-form.md`, `two-centre-exact.md`); from three atoms on, an exponent above 50 or n above 5
switches the 3- and 4-centre ones to a finer radial grid and a wider momentum band (`../options.md`). The long-range
ERIs have no exact passes; the same exponents give them the finer radial grid with any number of atoms.
Accuracy: `../accuracy.md`.
