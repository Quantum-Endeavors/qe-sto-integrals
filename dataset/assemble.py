#!/usr/bin/env python3
"""Pack gto-eri-gpu's per-cluster outputs into one HDF5 file.

    assemble.py clusters.jsonl out_dir [out_dir ...] -o gto_eri_reference.h5 [--engine engine_dir] [--attr key=value ...]

Layout (column store, one entry per integral, ordered by cluster then packed slot):

    /integrals/cluster  uint32   row in /clusters
    /integrals/orbitals uint16 (n, 4)  mu, nu, lam, sig: the cluster's planner orbital indices,
                                       canonical (mu >= nu, lam >= sig, pair(mu,nu) >= pair(lam,sig))
    /integrals/value    float64  hartree, (mu nu | lam sig) in chemists' notation
    /integrals/error    float32  |I_k - I_(k-1)| at the returned level (a bound on the previous
                                 level's error; the value itself is typically far better)
    /integrals/level    uint8    gto_eri::kSteps level of the value
    /integrals/engine   float64  (with --engine, dataset v3) the engine's value of the same entry at its
                                 automatic options (engine_compare.py); engine - value is its error
    /integrals/flags    uint8    bit 0 converged; bit 1 all four zeta <= 16 (Taylor-tail domain);
                                 bits 2-3 centre pattern (0 ABCD, 1 AA|BC, 2 AB|CC, 3 AB|AC);
                                 bit 4 four distinct centres
    /clusters/{cluster_id, n_centres, shape, distances, source, shells, edge, first, count, n_zero, min_centres}
                        shells: "synthetic-v2", "synthetic-v3" or a basis-set name (dataset v3); edge: "",
                        "tight-diffuse" or "diffuse-f"
                        n_zero: entries that came out exactly 0 (every primitive quartet below
                        the Schwarz cut-off) -- not stored; min_centres 4 = an ABCD-only cluster
    /clusters/plan      the cluster's JSON line (planner document + meta) -- feed it to ft_eri
                        as a plan with the desired `options`

Root attributes record the conventions and provenance (--attr adds more).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_io import PATTERNS, classify, load_clusters, read_bin, slot_orbitals  # noqa: E402

CHUNK = 1 << 20


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clusters", type=Path)
    ap.add_argument("out_dirs", type=Path, nargs="+")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--engine", type=Path, help="engine_compare.py output directory (adds /integrals/engine)")
    ap.add_argument("--attr", action="append", default=[], help="extra root attribute key=value")
    args = ap.parse_args()

    clusters = load_clusters(args.clusters)
    bins = {}
    for d in args.out_dirs:
        for p in d.glob("*.bin"):
            bins[p.stem] = p
    if args.engine:  # only clusters the engine ran too
        engine_done = {p.stem for p in args.engine.glob("*.npy")}
        bins = {k: v for k, v in bins.items() if k in engine_done}
    missing = [c["cluster_id"] for c in clusters if c["cluster_id"] not in bins]
    if missing:
        print(f"warning: {len(missing)} clusters have no output (first: {missing[:5]})", file=sys.stderr)

    with h5py.File(args.output, "w") as h5:
        g = h5.create_group("integrals")
        cols = {
            "cluster": g.create_dataset("cluster", (0,), "u4", maxshape=(None,), chunks=(CHUNK,)),
            "orbitals": g.create_dataset("orbitals", (0, 4), "u2", maxshape=(None, 4), chunks=(CHUNK // 4, 4)),
            "value": g.create_dataset("value", (0,), "f8", maxshape=(None,), chunks=(CHUNK,)),
            "error": g.create_dataset("error", (0,), "f4", maxshape=(None,), chunks=(CHUNK,)),
            "level": g.create_dataset("level", (0,), "u1", maxshape=(None,), chunks=(CHUNK,)),
            "flags": g.create_dataset("flags", (0,), "u1", maxshape=(None,), chunks=(CHUNK,)),
        }
        if args.engine:
            cols["engine"] = g.create_dataset("engine", (0,), "f8", maxshape=(None,), chunks=(CHUNK,))
        rows = {k: [] for k in ("cluster_id", "n_centres", "shape", "distances", "source", "shells", "edge", "first", "count", "n_zero", "min_centres", "plan")}
        total = 0
        stats = {"dropped_zeros": 0, "not_converged": 0, "taylor": 0, "four_centre": 0, **{p: 0 for p in PATTERNS.values()}}
        for ci, c in enumerate(cl for cl in clusters if cl["cluster_id"] in bins):
            d = read_bin(bins[c["cluster_id"]])
            if args.engine:
                d["engine"] = np.load(args.engine / f"{c['cluster_id']}.npy")
            keep = d["value"] != 0.0  # fully screened entries: counted, not stored
            n_zero = int((~keep).sum())
            d = {k: v[keep] for k, v in d.items()}
            n = len(d["slot"])
            orbs = slot_orbitals(d["slot"])
            cls = classify(c, orbs)
            flags = (
                d["converged"].astype(np.uint8)
                | (cls["taylor"].astype(np.uint8) << 1)
                | (cls["pattern"] << 2)
                | ((cls["n_centres"] == 4).astype(np.uint8) << 4)
            )
            for k, v in (
                ("cluster", np.full(n, ci, dtype=np.uint32)),
                ("orbitals", orbs.astype(np.uint16)),
                ("value", d["value"]),
                ("error", d["error"].astype(np.float32)),
                ("level", d["level"]),
                ("flags", flags),
                *((("engine", d["engine"]),) if args.engine else ()),
            ):
                ds = cols[k]
                ds.resize(total + n, axis=0)
                ds[total : total + n] = v
            m = c.get("meta", {})
            for k, v in (
                ("cluster_id", c["cluster_id"]),
                ("n_centres", m.get("n_centres", len(c["centers"]))),
                ("shape", m.get("shape", "")),
                ("distances", m.get("distances", "")),
                ("source", m.get("source", "")),
                ("shells", m.get("shells", "synthetic-v2")),
                ("edge", m.get("edge", "")),
                ("first", total),
                ("count", n),
                ("n_zero", n_zero),
                ("min_centres", m.get("min_centres", 3)),
                ("plan", json.dumps(c)),
            ):
                rows[k].append(v)
            total += n
            stats["dropped_zeros"] += n_zero
            stats["not_converged"] += int((d["converged"] == 0).sum())
            stats["taylor"] += int(cls["taylor"].sum())
            stats["four_centre"] += int((cls["n_centres"] == 4).sum())
            for code, name in PATTERNS.items():
                stats[name] += int((cls["pattern"] == code).sum())
        cg = h5.create_group("clusters")
        s = h5py.string_dtype()
        for k in ("cluster_id", "shape", "distances", "source", "shells", "edge", "plan"):
            cg.create_dataset(k, data=np.array(rows[k], dtype=object), dtype=s)
        cg.create_dataset("n_centres", data=np.array(rows["n_centres"], dtype=np.uint8))
        cg.create_dataset("first", data=np.array(rows["first"], dtype=np.uint64))
        cg.create_dataset("count", data=np.array(rows["count"], dtype=np.uint64))
        cg.create_dataset("n_zero", data=np.array(rows["n_zero"], dtype=np.uint64))
        cg.create_dataset("min_centres", data=np.array(rows["min_centres"], dtype=np.uint8))

        h5.attrs["format"] = "gto-eri-reference-dataset v2" if args.engine else "gto-eri-reference-dataset v1"
        h5.attrs["method"] = "gto-eri-gpu: converged trapezoid Gaussian expansion + McMurchie-Davidson"
        h5.attrs["conventions"] = (
            "normalized STOs N r^(n-1) e^(-zeta r) S_lm, real harmonics (m=+1 x, m=-1 y, m=0 z, Condon-Shortley "
            "phase cancelled), zeta in bohr^-1, centres in bohr, (12|34) chemists' notation, hartree"
        )
        h5.attrs["n_integrals"] = total
        h5.attrs["n_clusters"] = len(rows["cluster_id"])
        h5.attrs["stats"] = json.dumps(stats)
        for kv in args.attr:
            k, _, v = kv.partition("=")
            h5.attrs[k] = v
    print(f"{total} integrals from {len(rows['cluster_id'])} clusters -> {args.output}: {json.dumps(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
