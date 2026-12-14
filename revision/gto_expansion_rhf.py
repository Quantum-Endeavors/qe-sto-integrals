"""Independent RHF reference (reviewer 1, Q4): every STO expanded in N Gaussians, RHF in PySCF.

Each radial shape r^k e^{-r} (k = n-1-l, zeta = 1) is fitted with N Gaussians in the 3-D norm of its
angular momentum (weight r^(2l+2)): exponents optimised (log-parametrised), coefficients by linear
least squares; a shell with exponent zeta uses the exponents scaled by zeta^2. The RHF energy is
reported for several N to show convergence towards the STO energy.

    python gto_expansion_rhf.py input.json [N ...]
"""

import json
import sys
import time

import numpy as np
from pyscf import gto, scf
from scipy.optimize import minimize

R = np.geomspace(1e-6, 60.0, 6000)
W = np.gradient(R)


def fit(k, l, N):
    f = R**k * np.exp(-R)
    w = W * R ** (2 * l + 2)
    norm_f = np.sqrt(np.sum(w * f * f))

    def solve(logs):
        G = np.exp(-np.exp(logs)[None, :] * R[:, None] ** 2)
        A = G.T @ (w[:, None] * G)
        b = G.T @ (w * f)
        c = np.linalg.lstsq(A, b, rcond=None)[0]
        resid = np.sqrt(max(np.sum(w * (f - G @ c) ** 2), 0.0)) / norm_f
        return resid, c

    def even(p):  # even-tempered: alpha_i = alpha0 * beta^i
        return p[0] + np.arange(N) * np.exp(p[1])

    best = None
    for a0 in (1e-3, 1e-2, 5e-2):
        for b in (1.6, 2.2, 3.0):
            res = minimize(lambda p: solve(even(p))[0], [np.log(a0), np.log(np.log(b))], method="Nelder-Mead",
                           options={"xatol": 1e-10, "fatol": 1e-16, "maxiter": 4000})
            if best is None or res.fun < best.fun:
                best = res
    best.x = even(best.x)
    resid, c = solve(best.x)
    return np.exp(best.x), c, resid


def main(path, Ns):
    doc = json.load(open(path))
    atoms = [(a["element"], (a["x"], a["y"], a["z"])) for a in doc["geometry"]["atoms"]]
    unit = {"angstrom": "Angstrom", "bohr": "Bohr"}[doc["geometry"]["units"]]
    out = []
    for N in Ns:
        t0 = time.monotonic()
        fits = {}
        for shells in doc["basis"]["shells"].values():
            for s in shells:
                key = (s["n"] - 1 - s["l"], s["l"])
                if key not in fits:
                    fits[key] = fit(*key, N)
        basis = {}
        for el, shells in doc["basis"]["shells"].items():
            bs = []
            for s in shells:
                a, c, _ = fits[(s["n"] - 1 - s["l"], s["l"])]
                alpha = a * s["zeta"] ** 2
                coef = c / np.array([gto.gto_norm(s["l"], x) for x in alpha])
                bs.append([s["l"]] + [[float(x), float(y)] for x, y in zip(alpha, coef)])
            basis[el] = bs
        mol = gto.M(atom=atoms, unit=unit, basis=basis, cart=False, verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-10
        mf.direct_scf_tol = 1e-14
        e = mf.kernel()
        row = {"N": N, "e_rhf": float(e), "converged": bool(mf.converged), "nao": mol.nao,
               "fit_residuals": {f"k{k}l{l}": float(v[2]) for (k, l), v in fits.items()},
               "seconds": time.monotonic() - t0}
        out.append(row)
        print(json.dumps(row), flush=True)
    return out


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or [6, 10, 15, 20, 25])
