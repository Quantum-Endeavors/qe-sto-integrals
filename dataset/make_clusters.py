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

Dataset v3 (--envelope v3): the 13 shell types of the supported envelope (l <= 3,
l + 1 <= n <= min(5, l + 4)), zeta on 100 log-spaced values in [0.45, 50]; --edge adds
tight-diffuse or diffuse-f cases; --basis puts real basis-set shells on each centre (by element,
or with --elements uniform on substituted elements); --no-buckets drops the shape quotas for small
pools. With its defaults the script still produces dataset v2 exactly.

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

# Dataset v3: exactly the supported envelope (docs/input-format.md): l <= 3,
# l + 1 <= n <= min(5, l + 4), 0.45 <= zeta <= 50.
V3_ZETA_MIN, V3_ZETA_MAX = 0.45, 50.0
V3_ZETAS = [V3_ZETA_MIN * (V3_ZETA_MAX / V3_ZETA_MIN) ** (i / 99) for i in range(100)]
V3_SHELL_TYPES = [(n, l) for l in range(4) for n in range(l + 1, min(5, l + 4) + 1)]
DIFFUSE_F_ZETA = 1.0
# Single-bond covalent radii (bohr, Pyykko & Atsumi 2009, rounded) for rescaling
# element-substituted tuples so no pair is closer than the sum of its radii.
COVALENT_RADIUS = {1: 0.60, 2: 0.87, 3: 2.42, 4: 1.93, 5: 1.61, 6: 1.42, 7: 1.34, 8: 1.19, 9: 1.21, 10: 1.13,
                   11: 2.93, 12: 2.65, 13: 2.38, 14: 2.19, 15: 2.08, 16: 1.95, 17: 1.87, 18: 1.81, 19: 3.70, 20: 3.27}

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
                out.append({"source": SOURCES[mi], "molecule": mi, "atoms": c.tolist(), "Z": Z[c].tolist(), "xyz": xyz})
                if len(out) >= limit:
                    return out
    return out


N_QM7 = [0]
SOURCES: list[str] = []  # per molecule: "qm7" or the --extra file's stem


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
    ap.add_argument("--extra", type=Path, action="append", default=[],
                    help="extra geometries ({Z, xyz} list, bohr) added to the pool; repeatable")
    ap.add_argument("--no-qm7", action="store_true", help="use only the --extra geometries (qm7 is still read for distances)")
    ap.add_argument("--envelope", choices=("v2", "v3"), default="v2",
                    help="synthetic shells: v2 = (l+1,l),(l+2,l), zeta 0.4-200; v3 = the supported envelope")
    ap.add_argument("--basis", type=Path,
                    help="real shells: each centre gets --shells-per-centre distinct shells of its element from this "
                         "basis-set file ({shells: [{element, n, l, zeta}]}) instead of synthetic ones")
    ap.add_argument("--elements", choices=("keep", "uniform"), default="keep",
                    help="with --basis: keep the molecule's elements, or give each centre a uniformly drawn element "
                         "of the basis set (the tuple is then scaled up, if needed, so no pair is closer than the sum "
                         "of its covalent radii)")
    ap.add_argument("--element-min", type=int, default=1,
                    help="with --elements uniform: draw only elements with Z >= this (11 = Na-Ca, whose 3s/4s/4p "
                         "shells are the n - l = 3, 4 cases)")
    ap.add_argument("--no-buckets", action="store_true",
                    help="draw tuples at random without shape/distance quotas (for small pools such as "
                         "small_molecules.json, which cannot fill every bucket)")
    ap.add_argument("--edge", choices=("none", "tight-diffuse", "diffuse-f"), default="none",
                    help="tight-diffuse: the first centre gets one shell at the lowest and one at the highest zeta; "
                         "diffuse-f: every centre gets an f shell with zeta < 1.0")
    args = ap.parse_args()
    if args.edge != "none" and args.basis:
        ap.error("--edge applies to synthetic shells only")
    if args.edge != "none" and args.envelope != "v3":
        ap.error("--edge needs --envelope v3")
    if args.edge == "tight-diffuse" and args.shells_per_centre < 2:
        ap.error("--edge tight-diffuse needs --shells-per-centre >= 2")

    rng = random.Random(args.seed)
    qm7 = load_qm7(args.qm7)
    mols = [] if args.no_qm7 else qm7
    N_QM7[0] = len(mols)
    SOURCES[:] = ["qm7"] * len(mols)
    names: dict[int, str] = {}
    for extra in args.extra:
        for g in json.loads(extra.read_text()):
            if len(g["Z"]) >= 3:
                if "name" in g:
                    names[len(mols)] = g["name"]
                SOURCES.append("service" if extra.stem == "extra_geometries" else extra.stem)
                mols.append((np.array(g["Z"], dtype=int), np.array(g["xyz"], dtype=float)))
    bond, pair = [], []  # QM7 nearest-neighbour and all pairwise distances (<= radius)
    for _, R in qm7[:500]:
        D = np.linalg.norm(R[:, None] - R[None], axis=2)
        bond.extend((D + np.eye(len(R)) * 1e9).min(axis=1).tolist())
        pair.extend(D[np.triu_indices(len(R), 1)][D[np.triu_indices(len(R), 1)] <= args.radius].tolist())

    n4 = round(args.clusters * args.four_centre_fraction)
    want = {3: args.clusters - n4, 4: n4}
    buckets = {3: [("any", "any")], 4: [("any", "any")]} if args.no_buckets else BUCKETS
    quota = {(k, b): want[k] // len(buckets[k]) + (1 if i < want[k] % len(buckets[k]) else 0) for k in buckets for i, b in enumerate(buckets[k])}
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
        key = (k, ("any", "any") if args.no_buckets else (shape_of(xyz), distance_pattern(xyz, args.equal_tol)))
        tkey = (mi, tuple(sorted(atoms)))
        if key in found and len(found[key]) < quota[key] and uses.get(tkey, 0) < args.max_reuse:
            uses[tkey] = uses.get(tkey, 0) + 1
            found[key].append({"source": SOURCES[mi], "molecule": mi, "atoms": atoms, "Z": Z[atoms].tolist(), "xyz": xyz})

    for key, q in quota.items():
        k, (shape, pattern) = key
        if len(found[key]) < q and args.no_buckets:
            raise SystemExit(f"only {len(found[key])} of {q} {k}-centre tuples found in {draws} draws")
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

    zetas, shell_types = (V3_ZETAS, V3_SHELL_TYPES) if args.envelope == "v3" else (ZETAS, SHELL_TYPES)
    deck: list[tuple[int, int, int]] = []

    def deal() -> tuple[int, int, float]:
        if not deck:
            deck.extend((n, l, zi) for (n, l) in shell_types for zi in range(len(zetas)))
            rng.shuffle(deck)
        n, l, zi = deck.pop()
        return n, l, zetas[zi]

    real: dict[int, list[tuple[int, int, float]]] = {}
    basis_name = None
    if args.basis:
        bdoc = json.loads(args.basis.read_text())
        basis_name = bdoc.get("name")
        if isinstance(bdoc["shells"], dict):  # basis-sets/*.json: {"shells": {"H": [{n, l, zeta}], ...}}
            symbols = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca"]
            for sym, shells in bdoc["shells"].items():
                if sym not in symbols:  # the dataset is H-Ca; the set goes on to radon
                    continue
                z = symbols.index(sym) + 1
                real[z] = [(int(sh["n"]), int(sh["l"]), float(sh["zeta"])) for sh in shells]
        else:  # the backend's flat list: {"shells": [{element, n, l, zeta}, ...]}
            for sh in bdoc["shells"]:
                real.setdefault(int(sh["element"]), []).append((int(sh["n"]), int(sh["l"]), float(sh["zeta"])))
    real_elements = [z for z in sorted(real) if z >= args.element_min]
    element_deck: list[int] = []

    def deal_element() -> int:
        if not element_deck:
            element_deck.extend(real_elements)
            rng.shuffle(element_deck)
        return element_deck.pop()

    def synthetic_shells(centre: int) -> list[tuple[int, int, float]]:
        shells: list[tuple[int, int, float]] = []
        if args.edge == "tight-diffuse" and centre == 0:
            for z in (zetas[0], zetas[-1]):
                n, l, _ = deal()
                shells.append((n, l, z))
        elif args.edge == "diffuse-f":
            n = rng.choice([t[0] for t in shell_types if t[1] == 3])
            shells.append((n, 3, rng.choice([z for z in zetas if z < DIFFUSE_F_ZETA])))
        while len(shells) < args.shells_per_centre:
            n, l, z = deal()
            if (n, l, z) not in shells:
                shells.append((n, l, z))
        return shells

    def real_shells(element: int) -> list[tuple[int, int, float]]:
        pool = real[element]
        return rng.sample(pool, min(args.shells_per_centre, len(pool)))

    tuples = [(key, t) for key, ts in found.items() for t in ts]
    rng.shuffle(tuples)
    with args.output.open("w") as out:
        for ci, ((k, (shape, pattern)), t) in enumerate(tuples):
            elements = [int(e) for e in t["Z"]]
            xyz = np.array(t["xyz"], dtype=float)
            scale = 1.0
            if args.basis and args.elements == "uniform":
                elements = [deal_element() for _ in range(k)]
                need = max((COVALENT_RADIUS[elements[i]] + COVALENT_RADIUS[elements[j]]) / float(np.linalg.norm(xyz[i] - xyz[j]))
                           for i, j in itertools.combinations(range(k), 2))
                scale = max(1.0, need)
                xyz = xyz * scale
            elif args.basis:
                missing = sorted(set(elements) - set(real))
                if missing:
                    raise SystemExit(f"basis set has no shells for elements {missing}")
            basis = []
            for c in range(k):
                shells = real_shells(elements[c]) if args.basis else synthetic_shells(c)
                basis.append([{"n": n, "l": l, "zeta": z} for n, l, z in shells])
            if args.no_buckets:
                shape, pattern = shape_of(xyz), distance_pattern(xyz, args.equal_tol)
            geometry = [{"x": float(x), "y": float(y), "z": float(zc), "element": e} for (x, y, zc), e in zip(xyz, elements)]
            doc = plan({"geometry": geometry, "basis_set": basis}).document()
            meta = {
                "n_centres": k,
                "min_centres": args.min_centres,
                "shape": shape,
                "distances": pattern,
                "source": t["source"],
                "qm7_molecule": t["molecule"],
                "qm7_atoms": t["atoms"],
                "pair_distances": [float(np.linalg.norm(a - b)) for a, b in itertools.combinations(xyz, 2)],
                "envelope": args.envelope,
                "shells": basis_name or f"synthetic-{args.envelope}",
            }
            if t["molecule"] is not None and t["molecule"] in names:
                meta["molecule_name"] = names[t["molecule"]]
            if args.edge != "none":
                meta["edge"] = args.edge
            if args.basis and args.elements == "uniform":
                meta["elements_substituted"] = True
                meta["scaled_by"] = scale
            out.write(json.dumps({"cluster_id": f"{args.id_prefix}{ci:05d}", "meta": meta, **doc}) + "\n")
    print(f"{len(tuples)} clusters -> {args.output} ({draws} draws)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
