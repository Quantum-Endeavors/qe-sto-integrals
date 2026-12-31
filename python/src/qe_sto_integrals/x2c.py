"""The scalar X2C one-electron Hamiltonian (docs/methods/scalar-x2c.md): the spin-free one-electron
"X2C-1e" form, with point nuclei, from S, T, V and W = <grad mu| V |grad nu>.

``x2c_hamiltonian`` gives the matrix PySCF's ``sfx2c1e`` builds from the same four matrices."""

from __future__ import annotations

import numpy as np

__all__ = ["SPEED_OF_LIGHT", "x2c_hamiltonian"]

#: Atomic units; PySCF's value, so that the two Hamiltonians can be compared to the last digits.
SPEED_OF_LIGHT = 137.03599967994


def x2c_hamiltonian(S: np.ndarray, T: np.ndarray, V: np.ndarray, W: np.ndarray, c: float = SPEED_OF_LIGHT) -> np.ndarray:
    """The relativistic replacement for T + V, in the same basis and with the same overlap S.

    Solves the spin-free Dirac equation in the basis {mu} for the large and {sigma.p mu} for the small
    component, and keeps its N electronic solutions. Their large components A, in the basis
    orthonormalized with S^(-1/2), are not orthonormal; U, the orthogonal matrix closest to A, is
    what the usual renormalization turns them into. So H = S^(1/2) U E U^T S^(1/2), without inverting
    A or forming the small/large ratio X."""
    n = len(S)
    s, vectors = np.linalg.eigh(S)
    if s[0] <= 1e-14 * s[-1]:
        raise ValueError("the basis is linearly dependent (S is not positive definite)")
    s_half = (vectors * np.sqrt(s)) @ vectors.T
    s_inverse_half = (vectors / np.sqrt(s)) @ vectors.T
    try:
        # small-component metric T / (2 c^2) = L L^T
        small = np.linalg.inv(np.linalg.cholesky(T / (2.0 * c * c))).T
    except np.linalg.LinAlgError:
        raise ValueError("the basis is linearly dependent (T is not positive definite)") from None

    dirac = np.empty((2 * n, 2 * n))
    dirac[:n, :n] = s_inverse_half @ V @ s_inverse_half
    dirac[n:, :n] = small.T @ T @ s_inverse_half
    dirac[:n, n:] = dirac[n:, :n].T
    dirac[n:, n:] = small.T @ (W / (4.0 * c * c)) @ small - 2.0 * c * c * np.eye(n)  # T is 2 c^2 times the metric
    energies, solutions = np.linalg.eigh(0.5 * (dirac + dirac.T))
    left, _, right = np.linalg.svd(solutions[:n, n:])
    u = s_half @ (left @ right)
    h = (u * energies[n:]) @ u.T
    return 0.5 * (h + h.T)
