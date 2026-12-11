#!/usr/bin/env python3
"""Rotation and translation invariance with p/d shells: run a plan and a copy
whose CENTRES are rotated by a random proper rotation (orbital orientations
stay in the laboratory frame, so individual fixed-frame p/d integrals change)
plus a translated copy, and compare rotation-invariant shell traces of the
packed ERIs: for shells A, B, C, D (one centre each, all 2l+1 orbitals)

    T1(A,C)     = sum_{m,n} (A_m A_m | C_n C_n)          (Coulomb trace)
    T2(A,B;C,D) = sum_{m,m',n,n'} (A_m B_m' | C_n D_n')^2 ... not used
    T3(A,C)     = sum_{m,n} (A_m C_n | A_m C_n)          (exchange trace)

Both are invariant because sum_m phi_m(r) phi_m(r') of a complete shell is.
Prints the largest relative change of every trace between the original, the
rotated and the translated run.

  tail_rotation_check.py <plan.json> <ft_eri> <coefficients.h5> <work-dir> [--tail-nodes 16] [--seed 7]
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np


def run(binary, plan, coefficients, out, flags):
    cmd = [str(binary), str(plan), "-c", str(coefficients), "-o", str(out), *flags]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")


def random_rotation(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def traces(path, plan):
    with h5py.File(path, "r") as f:
        v = f["eri/values"][...]; lut = f["lookup/pair_index_lut"][...]; M = int(f.attrs["n_pairs"])

    def packed(p, q):
        p, q = min(p, q), max(p, q)
        return p * (2 * M - p + 1) // 2 + (q - p)

    def eri(mu, nu, la, si):
        return float(v[packed(lut[mu, nu], lut[la, si])])

    shells = defaultdict(list)
    for o in plan["orbitals"]:
        shells[(o["center_id"], o["n"], o["l"], o["alpha"])].append(o["orbital_index"])
    keys = sorted(shells)
    complete = [k for k in keys if len(shells[k]) == 2 * k[2] + 1]
    out = {}
    for a, c in itertools.combinations_with_replacement(complete, 2):
        A, C = shells[a], shells[c]
        out[("coulomb", a, c)] = sum(eri(m, m, n, n) for m in A for n in C)
        out[("exchange", a, c)] = sum(eri(m, n, m, n) for m in A for n in C)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan"); parser.add_argument("binary"); parser.add_argument("coefficients"); parser.add_argument("work")
    parser.add_argument("--tail-nodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(args.plan).read_text())
    rng = np.random.default_rng(args.seed)
    R = random_rotation(rng)
    variants = {"original": plan}
    rotated = json.loads(json.dumps(plan)); translated = json.loads(json.dumps(plan))
    for c in rotated["centers"]:
        c["coordinates"] = [float(x) for x in R @ np.array(c["coordinates"])]
    for c in translated["centers"]:
        c["coordinates"] = [float(x) for x in np.array(c["coordinates"]) + np.array([2.1, -0.7, 1.3])]
    variants["rotated"] = rotated; variants["translated"] = translated
    flags = ["--tail-nodes", str(args.tail_nodes)] if args.tail_nodes > 0 else []
    results = {}
    for name, p in variants.items():
        path = work / f"{Path(args.plan).stem}_{name}.json"; path.write_text(json.dumps(p, indent=1))
        out = work / f"{Path(args.plan).stem}_{name}_M{args.tail_nodes}.h5"
        run(args.binary, path, args.coefficients, out, flags)
        results[name] = traces(out, p)
    base = results["original"]
    scale = max(abs(x) for x in base.values())
    for name in ("rotated", "translated"):
        worst = max(abs(results[name][k] - base[k]) for k in base)
        worst_rel = max(abs(results[name][k] - base[k]) / max(abs(base[k]), 1e-300) for k in base if abs(base[k]) > 1e-12 * scale)
        print(f"{Path(args.plan).stem}, M = {args.tail_nodes}: {len(base)} shell traces; {name}: max |Δ| = {worst:.2e} (largest trace {scale:.3f}), max relative Δ on traces > 1e-12 of the largest = {worst_rel:.2e}")
    # individual p/d integrals do change under the rotation (sanity: the test is not vacuous)
    with h5py.File(work / f"{Path(args.plan).stem}_original_M{args.tail_nodes}.h5") as f0, h5py.File(work / f"{Path(args.plan).stem}_rotated_M{args.tail_nodes}.h5") as f1:
        print(f"  (individual fixed-frame integrals change under the rotation by up to {np.abs(f0['eri/values'][...] - f1['eri/values'][...]).max():.3f}, as they must)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
