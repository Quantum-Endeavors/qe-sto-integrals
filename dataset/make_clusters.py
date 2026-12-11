#!/usr/bin/env python3
"""Clusters for the reference-ERI dataset: 3 or 4 centres from real molecules, a few STO
shells per centre.

    make_clusters.py qm7.mat -o clusters.jsonl [--clusters 2500] [--shells-per-centre 2] [--seed 1]

Geometry. Centres are atom tuples of QM7 molecules (7165 molecules, coordinates in bohr):
a random atom plus 2 or 3 atoms within --radius of it. Each tuple is classified by shape --
`line` (every centre within 0.05 bohr of the best-fit line), `plane` (of the best-fit plane;
three centres are always planar, so a 3-centre tuple is a `line` or a `triangle`) or `3d` --
and by its pairwise distances: `equal` (all within --equal-tol), `some_equal` (at least one
pair of distances within it) or `distinct`. Tuples are drawn at random until every possible bucket has
its share. A bucket the random draws leave short (evenly spaced 3-centre lines, regular
tetrahedra) is searched exhaustively over every molecule, and its real tuples are reused
(with new shells) up to --max-reuse times each; the rest is synthetic (`source: synthetic`),
with a spacing drawn from QM7's nearest-neighbour distances (lines) or pairwise distances
(regular triangles and tetrahedra). In practice only regular tetrahedra need it: QM7 has two. --extra adds the service's own geometries to the pool.

Shells. Types (n, l) = (l+1, l) and (l+2, l) for l = 0..3, zeta on 100 log-spaced values in
[0.4, 200]. The 800 (type, zeta) combinations are dealt from a shuffled deck, reshuffled when
it runs out, so every combination appears about equally often in every centre role.

Each output line is the planner's plan document for the cluster (centers + orbitals, in the
planner's orbital order -- what ft_eri reads, given `options`) plus `cluster_id` and `meta`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import scipy.io

from qe_sto_integrals.planner import plan  # pip install ../python

ZETAS = [0.4 * 500.0 ** (i / 99) for i in range(100)]
SHELL_TYPES = [(l + dn, l) for l in range(4) for dn in (1, 2)]
TAYLOR_MAX_ZETA = 16.0

BUCKETS = {
    3: [("line", "some_equal"), ("line", "distinct"), ("triangle", "equal"), ("triangle", "some_equal"), ("triangle", "distinct")],
    4: [
        ("line", "some_equal"),
        ("line", "distinct"),
        ("plane", "some_equal"),
        ("plane", "distinct"),
        ("3d", "equal"),
        ("3d", "some_equal"),
        ("3d", "distinct"),
    ],
}


def shape_of(xyz: np.ndarray, tol: float = 0.05) -> str:
    c = xyz - xyz.mean(axis=0)
    _, s, vt = np.linalg.svd(c)
    # distance of each point from the best-fit line / plane
    line_dev = np.linalg.norm(c - np.outer(c @ vt[0], vt[0]), axis=1).max()
    if line_dev < tol:
        return "line"
    if len(xyz) == 3:
        return "triangle"
    plane_dev = np.abs(c @ vt[2]).max()
    return "plane" if plane_dev < tol else "3d"


def distance_pattern(xyz: np.ndarray, tol: float) -> str:
    d = sorted(float(np.linalg.norm(a - b)) for a, b in itertools.combinations(xyz, 2))
    if d[-1] - d[0] <= tol:
        return "equal"
    if any(b - a <= tol for a, b in zip(d, d[1:])):
        return "some_equal"
    return "distinct"


def load_qm7(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    d = scipy.io.loadmat(path)
    out = []
    for Z, R in zip(d["Z"], d["R"]):
        n = int((Z > 0).sum())
        out.append((Z[:n].astype(int), R[:n].astype(float)))
    return out


def exhaustive(mols, k: int, bucket: tuple[str, str], radius: float, tol: float, limit: int = 5000) -> list[dict]:
    """Every k-tuple (within radius of its first atom) of every molecule that falls in bucket.
    Distance patterns are filtered vectorized first; only survivors get the shape test."""
    shape, pattern = bucket
    pairs = list(itertools.combinations(range(k), 2))
    out = []
    for mi, (Z, R) in enumerate(mols):
        n = len(Z)
        if n < k:
            continue
        D = np.linalg.norm(R[:, None] - R[None], axis=2)
        combos = np.array(list(itertools.combinations(range(n), k)))
        d = np.stack([D[combos[:, a], combos[:, b]] for a, b in pairs], axis=1)
        ok = d.max(axis=1) <= 2 * radius
        ds = np.sort(d, axis=1)
        if pattern == "equal":
            ok &= ds[:, -1] - ds[:, 0] <= tol
        elif pattern == "some_equal":
            ok &= (np.diff(ds, axis=1) <= tol).any(axis=1) & (ds[:, -1] - ds[:, 0] > tol)
        else:
            ok &= (np.diff(ds, axis=1) > tol).all(axis=1)
        for c in combos[ok]:
            xyz = R[c]
            if shape_of(xyz) == shape and distance_pattern(xyz, tol) == pattern:
                out.append({"source": "qm7" if mi < N_QM7[0] else "service", "molecule": mi, "atoms": c.tolist(), "Z": Z[c].tolist(), "xyz": xyz})
                if len(out) >= limit:
                    return out
    return out


N_QM7 = [0]


def synthetic(n_centres: int, shape: str, pattern: str, rng: random.Random, bond: list[float]) -> np.ndarray:
    d = rng.choice(bond)
    if shape == "line":
        if pattern == "some_equal":
            xs = [0.0, d, 2 * d] + ([3 * d] if n_centres == 4 else [])
        else:
            gaps = [d * f for f in (1.0, 1.37, 1.81)][: n_centres - 1]
            xs = list(np.cumsum([0.0, *gaps]))
        return np.array([[x, 0.0, 0.0] for x in xs])
    if shape == "triangle" and pattern == "equal":
        return np.array([[0, 0, 0], [d, 0, 0], [d / 2, d * math.sqrt(3) / 2, 0]])
    if shape == "3d" and pattern == "equal":
        a = d / math.sqrt(8.0)
        return np.array([[a, a, a], [a, -a, -a], [-a, a, -a], [-a, -a, a]])
    if shape == "plane" and pattern == "some_equal":
        return np.array([[0, 0, 0], [d, 0, 0], [d, d, 0], [0, d, 0]])  # square
    raise ValueError(f"no synthetic recipe for {n_centres} {shape} {pattern}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qm7", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--clusters", type=int, default=2500)
    ap.add_argument("--four-centre-fraction", type=float, default=2 / 3)
    ap.add_argument("--shells-per-centre", type=int, default=2)
    ap.add_argument("--radius", type=float, default=6.0, help="bohr; other centres lie within this of the first")
    ap.add_argument("--equal-tol", type=float, default=0.02, help="bohr")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-draws", type=int, default=2_000_000)
    ap.add_argument("--id-prefix", default="c")
    ap.add_argument("--min-centres", type=int, default=3,
                    help="recorded in meta: run gto-eri-gpu with the same --min-centres (4 = ABCD-only supplement)")
    ap.add_argument("--max-reuse", type=int, default=4, help="times a real tuple of a rare bucket may be used")
    ap.add_argument("--extra", type=Path, help="extra geometries (fetch_geometries.py output) added to the pool")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    mols = load_qm7(args.qm7)
    N_QM7[0] = len(mols)
    if args.extra:
        for g in json.loads(args.extra.read_text()):
            if len(g["Z"]) >= 3:
                mols.append((np.array(g["Z"], dtype=int), np.array(g["xyz"], dtype=float)))
    bond, pair = [], []  # QM7 nearest-neighbour and all pairwise distances (<= radius)
    for _, R in mols[:500]:
        D = np.linalg.norm(R[:, None] - R[None], axis=2)
        bond.extend((D + np.eye(len(R)) * 1e9).min(axis=1).tolist())
        pair.extend(D[np.triu_indices(len(R), 1)][D[np.triu_indices(len(R), 1)] <= args.radius].tolist())

    n4 = round(args.clusters * args.four_centre_fraction)
    want = {3: args.clusters - n4, 4: n4}
    quota = {(k, b): want[k] // len(BUCKETS[k]) + (1 if i < want[k] % len(BUCKETS[k]) else 0) for k in BUCKETS for i, b in enumerate(BUCKETS[k])}
    found: dict[tuple, list] = {key: [] for key in quota}

    draws = 0
    uses: dict[tuple, int] = {}
    while any(len(found[k]) < q for k, q in quota.items()) and draws < args.max_draws:
        draws += 1
        mi = rng.randrange(len(mols))
        Z, R = mols[mi]
        k = 3 if rng.random() < want[3] / args.clusters else 4
        if len(Z) < k:
            continue
        a0 = rng.randrange(len(Z))
        near = [j for j in range(len(Z)) if j != a0 and np.linalg.norm(R[j] - R[a0]) <= args.radius]
        if len(near) < k - 1:
            continue
        atoms = [a0, *rng.sample(near, k - 1)]
        xyz = R[atoms]
        key = (k, (shape_of(xyz), distance_pattern(xyz, args.equal_tol)))
        tkey = (mi, tuple(sorted(atoms)))
        if key in found and len(found[key]) < quota[key] and uses.get(tkey, 0) < args.max_reuse:
            uses[tkey] = uses.get(tkey, 0) + 1
            found[key].append({"source": "qm7" if mi < N_QM7[0] else "service", "molecule": mi, "atoms": atoms, "Z": Z[atoms].tolist(), "xyz": xyz})

    for key, q in quota.items():
        k, (shape, pattern) = key
        if len(found[key]) < q:
            # Rare bucket: search every tuple, then reuse the real ones (new shells each time).
            pool = exhaustive(mols, k, (shape, pattern), args.radius, args.equal_tol)
            rng.shuffle(pool)
            for rnd in range(args.max_reuse):
                for t in pool:
                    tkey = (t["molecule"], tuple(sorted(t["atoms"])))
                    if len(found[key]) >= q:
                        break
                    if uses.get(tkey, 0) <= rnd:
                        uses[tkey] = uses.get(tkey, 0) + 1
                        found[key].append(dict(t, reused=uses[tkey] > 1))
        n_synth = q - len(found[key])
        for _ in range(n_synth):
            xyz = synthetic(k, shape, pattern, rng, bond if shape == "line" else pair)
            found[key].append({"source": "synthetic", "molecule": None, "atoms": None, "Z": [6] * k, "xyz": xyz})
        n_real = len({(t["molecule"], tuple(sorted(t["atoms"]))) for t in found[key] if t["atoms"] is not None})
        print(f"{k} centres {shape:9s} {pattern:11s}: {q - n_synth} real ({n_real} distinct tuples), {n_synth} synthetic", file=sys.stderr)

    deck: list[tuple[int, int, int]] = []

    def deal() -> tuple[int, int, float]:
        if not deck:
            deck.extend((n, l, zi) for (n, l) in SHELL_TYPES for zi in range(len(ZETAS)))
            rng.shuffle(deck)
        n, l, zi = deck.pop()
        return n, l, ZETAS[zi]

    tuples = [(key, t) for key, ts in found.items() for t in ts]
    rng.shuffle(tuples)
    with args.output.open("w") as out:
        for ci, ((k, (shape, pattern)), t) in enumerate(tuples):
            basis = []
            for _ in range(k):
                shells = []
                while len(shells) < args.shells_per_centre:
                    n, l, z = deal()
                    if (n, l, z) not in shells:
                        shells.append((n, l, z))
                basis.append([{"n": n, "l": l, "zeta": z} for n, l, z in shells])
            geometry = [{"x": float(x), "y": float(y), "z": float(zc), "element": int(e)} for (x, y, zc), e in zip(t["xyz"], t["Z"])]
            doc = plan({"geometry": geometry, "basis_set": basis}).document()
            meta = {
                "n_centres": k,
                "min_centres": args.min_centres,
                "shape": shape,
                "distances": pattern,
                "source": t["source"],
                "qm7_molecule": t["molecule"],
                "qm7_atoms": t["atoms"],
                "pair_distances": [float(np.linalg.norm(a - b)) for a, b in itertools.combinations(t["xyz"], 2)],
            }
            out.write(json.dumps({"cluster_id": f"{args.id_prefix}{ci:05d}", "meta": meta, **doc}) + "\n")
    print(f"{len(tuples)} clusters -> {args.output} ({draws} draws)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
