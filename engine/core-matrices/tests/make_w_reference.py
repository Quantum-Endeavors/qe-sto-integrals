#!/usr/bin/env python3
"""Reference values of W = <grad mu| V |grad nu> and of the X2C Hamiltonian, from PySCF.

    python make_w_reference.py            print the W table of test_grid.cpp (three_atoms)
    python make_w_reference.py OUT.json   write python/tests/x2c_pyscf_case.json

A Slater function r^(n-1) exp(-zeta r) is k = n - 1 - l derivatives with respect to -zeta of
exp(-zeta r) = zeta / (2 sqrt(pi)) int s^(-3/2) exp(-zeta^2 / 4s - s r^2) ds, times r^l. The trapezoid
rule in ln s turns that into a sum of Gaussians with no fit; it converges exponentially with the step.
W needs Gaussians up to about 1e17 zeta^2: what is left out changes it by zeta^2 / s_max, relatively."""

import json
import sys
from math import lgamma, log, pi, sqrt

import numpy as np
from numpy.polynomial import polynomial as P
from pyscf import gto
from pyscf.x2c import sfx2c1e


def gaussians(n, l, zeta, step=0.16, largest=1e17):
    k = n - 1 - l
    s = np.exp(np.arange(log(zeta**2 / 4 / (60 + 15 * k)), log(largest * zeta**2), step))
    coefficients = []
    for si in s:
        p = np.array([0.0, 1.0])  # the polynomial in zeta before exp(-zeta^2 / 4s)
        for _ in range(k):
            p = P.polysub(P.polymul(p, [0, 1 / (2 * si)]), P.polyder(p))
        coefficients.append(P.polyval(zeta, p) * np.exp(-zeta**2 / 4 / si) * si**-0.5 * step / (2 * sqrt(pi)))
    norm = np.exp(0.5 * ((2 * n + 1) * log(2 * zeta) - lgamma(2 * n + 1)))
    return [[a, norm * c / gto.gto_norm(l, a)] for a, c in zip(s, coefficients, strict=True)]


def three_atoms():
    basis = {"O": [(1, 0, 31.7), (2, 0, 2.2), (2, 1, 2.0)], "H": [(1, 0, 1.2)]}
    mol = gto.M(atom=[("O", (0, 0, 0.2211)), ("H", (0.1, 1.4305, -0.8825)), ("H", (0, -1.4305, -0.8825))], unit="B",
                basis={el: [[l, *gaussians(n, l, z)] for n, l, z in shells] for el, shells in basis.items()})
    order = [0, 1, 3, 4, 2, 5, 6]  # p as y, z, x
    w = mol.intor("int1e_pnucp")[np.ix_(order, order)]
    for i in range(7):
        print(", ".join(f"{x:.13f}" for x in w[i, : i + 1]) + ",")


def x2c_case(path):
    s = lambda *exponents: [[0, [a, 1.0]] for a in exponents]  # noqa: E731
    mol = gto.M(atom="I 0 0 0; H 0.5 0.6 2.9", unit="B", verbose=0,
                basis={"I": [*s(3e6, 9e4, 5e3, 400.0, 30.0, 2.0), [1, [2e3, 1.0]], [1, [40.0, 1.0]]], "H": s(3.0, 0.4)})
    names = {"S": "int1e_ovlp", "T": "int1e_kin", "V": "int1e_nuc", "W": "int1e_pnucp"}
    case = {key: mol.intor(name).tolist() for key, name in names.items()}
    case["H_x2c"] = sfx2c1e.SpinFreeX2CHelper(mol).get_hcore().tolist()
    with open(path, "w") as f:
        json.dump(case, f)


if __name__ == "__main__":
    x2c_case(sys.argv[1]) if len(sys.argv) > 1 else three_atoms()
