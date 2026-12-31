#!/usr/bin/env python3
"""Write tests/data/water_gaussian_reference.h5: PySCF's matrices and energies for the five functionals.

    python make_reference.py [output.h5]            (needs pyscf and h5py)

A distorted water molecule in a small Cartesian Gaussian basis (s, p, d on O; s, p on H), a density that
is not a converged one, and a coarse grid; then the same with six alpha and four beta electrons. The grid is part of the file, so the comparison is about the
arithmetic and not about how fine the grid is. PySCF's cutoffs are switched off as far as it allows.
"""

import sys
from pathlib import Path

import h5py
import numpy as np
from pyscf import dft, gto
from pyscf.dft import gen_grid
from pyscf.grad import rks as rks_grad
from pyscf.grad import uks as uks_grad

FUNCTIONALS = {"pbe": "pbe", "pbe0": "pbe0", "b3lyp": "b3lyp", "r2scan": "r2scan", "wb97m-v": "wb97m_v"}
OMEGA = 0.3

mol = gto.M(
    atom=[("O", (0.0, 0.05, 0.0)), ("H", (1.4, 1.2, 0.1)), ("H", (-1.5, 1.0, 0.3))],
    unit="bohr", cart=True, verbose=0,
    basis={"O": [[0, [150.0, 0.03], [28.0, 0.2], [7.0, 0.5], [2.0, 0.4]], [0, [0.9, 1.0]], [0, [0.28, 1.0]],
                 [1, [6.0, 0.2], [1.3, 0.6]], [1, [0.32, 1.0]], [2, [1.1, 1.0]]],
           "H": [[0, [4.0, 0.15], [0.7, 0.6]], [0, [0.17, 1.0]], [1, [0.9, 1.0]]]},
)
n = mol.nao


def grid(radial, angular):
    g = gen_grid.Grids(mol)
    g.atom_grid = (radial, angular)
    g.prune = None
    g.build(with_non0tab=False)
    keep = np.abs(g.weights) > 1e-14
    g.coords, g.weights, g.non0tab = g.coords[keep], g.weights[keep], None
    return g


xc_grid, nlc_grid = grid(24, 38), grid(14, 26)

# The start density of a few unconverged cycles, made slightly worse: any symmetric positive one will do.
mf = dft.RKS(mol, xc="pbe")
mf.grids, mf.max_cycle = xc_grid, 2
mf.kernel()


def projector(occupied):
    dm = occupied @ np.linalg.inv(occupied.T @ mol.intor("int1e_ovlp_cart") @ occupied) @ occupied.T
    return 0.5 * (dm + dm.T)


dm = 2.0 * projector(mf.mo_coeff[:, :5] + 0.05 * mf.mo_coeff[:, 5:10])
dm_open = np.array([projector(mf.mo_coeff[:, :6] + 0.05 * mf.mo_coeff[:, 6:12]),
                    projector(mf.mo_coeff[:, :4] + 0.07 * mf.mo_coeff[:, 5:9])])

# Primitive weights with every normalization folded in: read off PySCF's own function values.
atom, powers, primitive, exponent, weight = [], [], [0], [], []
for shell in range(mol.nbas):
    l, a = mol.bas_angular(shell), mol.bas_atom(shell)
    exps, coefficients = mol.bas_exp(shell), mol._libcint_ctr_coeff(shell)
    fac = {0: 0.282094791773878143, 1: 0.488602511902919921}.get(l, 1.0)
    for c in range(coefficients.shape[1]):
        for lx in range(l, -1, -1):
            for ly in range(l - lx, -1, -1):
                atom.append(a)
                powers.append((lx, ly, l - lx - ly))
                exponent.extend(exps)
                weight.extend(coefficients[:, c] * fac)
                primitive.append(len(exponent))
assert len(atom) == n

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "water_gaussian_reference.h5"
with h5py.File(out, "w") as f:
    f.attrs["source"] = f"make_reference.py, PySCF {__import__('pyscf').__version__}, Libxc {dft.libxc.__version__}"
    f["geometry/Z"] = mol.atom_charges().astype("i4")
    f["geometry/coordinates"] = mol.atom_coords()
    f["gaussian/atom"], f["gaussian/powers"] = np.array(atom, "i4"), np.array(powers, "i4")
    f["gaussian/primitive"] = np.array(primitive, "i4")
    f["gaussian/exponent"], f["gaussian/weight"] = np.array(exponent), np.array(weight)
    f["density"], f["open_shell/density"] = dm, dm_open
    f["overlap"], f["kinetic"] = mol.intor("int1e_ovlp_cart"), mol.intor("int1e_kin_cart")
    f["eri"] = mol.intor("int2e_cart", aosym="s8")
    with mol.with_range_coulomb(OMEGA):
        f["eri_lr"] = mol.intor("int2e_cart", aosym="s8")
    for name, g in (("grid", xc_grid), ("nonlocal_grid", nlc_grid)):
        f[f"{name}/points"], f[f"{name}/weights"] = g.coords, g.weights
    for name, xc in FUNCTIONALS.items():
        mf = dft.RKS(mol, xc=xc)
        mf.grids, mf.nlcgrids, mf.small_rho_cutoff = xc_grid, nlc_grid, 0
        mf._numint.cutoff = 0
        assert name != "wb97m-v" or mf._numint.rsh_and_hybrid_coeff(xc)[0] == OMEGA
        v = mf.get_veff(mol, dm)
        electrons = mf._numint.nr_rks(mol, xc_grid, "pbe", dm)[0]
        d = f.create_dataset(f"expected/{name}/veff", data=np.asarray(v))
        d.attrs["coulomb"], d.attrs["exchange_correlation"], d.attrs["grid_electrons"] = v.ecoul, v.exc, electrons
        print(f"{name:8s} E_J {v.ecoul:.10f}  E_xc {v.exc:.10f}  N {electrons:.6f}")
        mf = dft.UKS(mol, xc=xc)
        mf.grids, mf.nlcgrids, mf.small_rho_cutoff = xc_grid, nlc_grid, 0
        mf._numint.cutoff = 0
        v = mf.get_veff(mol, dm_open)
        electrons = np.sum(mf._numint.nr_uks(mol, xc_grid, "pbe", dm_open)[0])
        d = f.create_dataset(f"open_shell/expected/{name}/veff", data=np.asarray(v))
        d.attrs["coulomb"], d.attrs["exchange_correlation"], d.attrs["grid_electrons"] = v.ecoul, v.exc, electrons
        print(f"  open shell E_J {v.ecoul:.10f}  E_xc {v.exc:.10f}  N {electrons:.6f}")
    # derivatives with respect to the atoms at this fixed density, analytic or on a fine grid
    pbe = dft.RKS(mol, xc="pbe")
    pbe.grids = gen_grid.Grids(mol)
    pbe.grids.atom_grid, pbe.grids.prune = (150, 974), None
    pbe.grids.build()
    v_pbe = rks_grad.get_vxc(pbe._numint, mol, pbe.grids, "pbe", dm)[1]
    v_open = uks_grad.get_vxc(pbe._numint, mol, pbe.grids, "pbe", dm_open)[1]
    f["open_shell/gradient/pbe"] = np.array([2 * np.einsum("sxij,sij->x", v_open[:, :, first:last], dm_open[:, first:last])
                                             for _, _, first, last in mol.aoslice_by_atom()])
    v_j = -np.einsum("xijkl,kl->xij", mol.intor("int2e_ip1_cart"), dm)
    electrostatic, functional = np.zeros((mol.natm, 3)), np.zeros((mol.natm, 3))
    for a, (_, _, first, last) in enumerate(mol.aoslice_by_atom()):
        with mol.with_rinv_at_nucleus(a):
            v_a = -mol.atom_charge(a) * mol.intor("int1e_iprinv_cart", comp=3)  # the nucleus moves
        v_a[:, first:last] -= mol.intor("int1e_ipnuc_cart", comp=3)[:, first:last]
        electrostatic[a] = 2 * np.einsum("xij,ij->x", v_a, dm) + 2 * np.einsum("xij,ij->x", v_j[:, first:last], dm[first:last])
        functional[a] = 2 * np.einsum("xij,ij->x", v_pbe[:, first:last], dm[first:last])
    f["gradient/electrostatic"], f["gradient/pbe"] = electrostatic, functional
    for name, omega in (("exchange", 0.0), ("exchange_long", OMEGA)):  # of the whole operator, without a functional's fraction
        with mol.with_range_coulomb(omega):
            v_k = np.einsum("xijkl,jk->xil", mol.intor("int2e_ip1_cart"), dm)
            k = np.einsum("ijkl,jk->il", mol.intor("int2e_cart"), dm)
        g = [np.einsum("xij,ij->x", v_k[:, first:last], dm[first:last]) for _, _, first, last in mol.aoslice_by_atom()]
        f.create_dataset(f"gradient/{name}", data=np.array(g)).attrs["energy"] = -0.25 * np.einsum("ij,ij", k, dm)
print(out, out.stat().st_size, "bytes, N =", n, "points", len(xc_grid.weights), len(nlc_grid.weights))
