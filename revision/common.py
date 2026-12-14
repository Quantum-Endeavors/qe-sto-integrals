"""Shared helpers for the IJQC revision runs: run the engine with chosen options, RHF, error statistics."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import h5py
import numpy as np


def run_engine(inp: str, out: str, eri_mod: dict | None = None, tail: str | None = None,
               core_mod: dict | None = None) -> dict:
    """`qe-sto-integrals run` with the automatic options changed by `eri_mod` / `core_mod` / `tail`;
    returns the summary."""
    from qe_sto_integrals import driver

    original = driver.auto_options

    def patched(doc):
        o = copy.deepcopy(original(doc))
        o["eri"].update(eri_mod or {})
        o["core"].update(core_mod or {})
        if tail is not None:
            o["tail"] = tail
        return o

    driver.auto_options = patched
    t0 = time.monotonic()
    try:
        driver.cmd_run(argparse.Namespace(input=inp, output=out, work_dir=None, keep_work=False))
    finally:
        driver.auto_options = original
    with h5py.File(out, "r") as f:
        timing = json.loads(f["meta"].attrs["timing_json"])
        options = json.loads(f["meta"].attrs["options_json"])
    return {"wall_seconds": time.monotonic() - t0, "timing": timing, "options": options}


def rhf(path: str, conv_tol: float = 1e-11) -> dict:
    """RHF energy from S, H and the 8-fold packed ERIs (PySCF never sees the basis)."""
    from pyscf import gto, scf

    with h5py.File(path, "r") as f:
        S, H, eri = f["S"][...], f["H"][...], f["eri"][...]
        Z, R = f["geometry/Z"][...], f["geometry/coordinates"][...]
    e_nuc = sum(Z[a] * Z[b] / np.linalg.norm(R[a] - R[b]) for a in range(len(Z)) for b in range(a))
    mol = gto.M()
    mol.nelectron = int(Z.sum())
    mol.incore_anyway = True
    mol.energy_nuc = lambda *a: e_nuc
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a: H
    mf.get_ovlp = lambda *a: S
    mf._eri = eri
    mf.conv_tol = conv_tol
    mf.max_cycle = 200
    t0 = time.monotonic()
    e = mf.kernel()
    s_eig = np.linalg.eigvalsh(S)
    return {"e_rhf": float(e), "converged": bool(mf.converged), "e_nuc": float(e_nuc),
            "scf_seconds": time.monotonic() - t0, "min_overlap_eigenvalue": float(s_eig[0]),
            "homo": float(mf.mo_energy[mol.nelectron // 2 - 1]), "lumo": float(mf.mo_energy[mol.nelectron // 2])}


def centre_count(path: str) -> np.ndarray:
    """Number of distinct atoms in each packed slot (aligned with /eri)."""
    with h5py.File(path, "r") as f:
        atom = f["basis/atom"][...].astype(np.int64)
    n = len(atom)
    i, j = np.tril_indices(n)            # pair index p = i(i+1)/2 + j, in increasing order
    order = np.argsort(i * (i + 1) // 2 + j)
    pa, pb = atom[i[order]], atom[j[order]]
    p, q = np.tril_indices(len(pa))
    slot = p * (p + 1) // 2 + q
    a = np.stack([pa[p], pb[p], pa[q], pb[q]], axis=1)
    a.sort(axis=1)
    count = 1 + (a[:, 1] != a[:, 0]) + (a[:, 2] != a[:, 1]) + (a[:, 3] != a[:, 2])
    out = np.empty(len(slot), dtype=np.int8)
    out[slot] = count
    return out


def error_stats(path: str, ref_path: str, classes: np.ndarray) -> dict:
    with h5py.File(path, "r") as f, h5py.File(ref_path, "r") as g:
        d = np.abs(f["eri"][...] - g["eri"][...])
    out = {}
    for c in (1, 2, 3, 4):
        m = classes == c
        if m.any():
            out[f"{c}c"] = {"max_abs": float(d[m].max()), "rms": float(np.sqrt(np.mean(d[m] ** 2))), "count": int(m.sum())}
    out["all"] = {"max_abs": float(d.max()), "rms": float(np.sqrt(np.mean(d ** 2)))}
    return out
