#!/usr/bin/env python3
"""Compare engine_rerun.py output with an assembled dataset file; optionally replace its engine column.

    engine_merge.py DATASET.h5 RERUN_DIR [RERUN_DIR ...] [--labels a,b,...] [--write OUT.h5]

Prints, per rerun directory, the worst |engine - reference| per cluster pattern and the clusters
that got better or worse than the file's own engine column. With --write (one rerun directory),
copies DATASET.h5 to OUT.h5 and replaces /integrals/engine for every cluster the rerun covers,
recording the options in the attribute `engine_rerun`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_io import ft_eri_positions  # noqa: E402


def cluster_rows(h5: h5py.File) -> dict[str, tuple[int, int]]:
    ids = [s.decode() if isinstance(s, bytes) else s for s in h5["clusters/cluster_id"][()]]
    return dict(zip(ids, zip(h5["clusters/first"][()].tolist(), h5["clusters/count"][()].tolist())))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("reruns", type=Path, nargs="+")
    ap.add_argument("--labels")
    ap.add_argument("--write", type=Path)
    args = ap.parse_args()
    labels = args.labels.split(",") if args.labels else [p.name for p in args.reruns]
    if args.write and len(args.reruns) != 1:
        sys.exit("--write takes one rerun directory")

    with h5py.File(args.dataset, "r") as h5:
        rows = cluster_rows(h5)
        g = h5["integrals"]
        results = {lab: {} for lab in labels}
        old = {}
        for lab, d in zip(labels, args.reruns):
            for npz in sorted(d.glob("*.npz")):
                cid = npz.stem
                if cid not in rows:
                    continue
                first, count = rows[cid]
                sl = slice(first, first + count)
                ref, flags = g["value"][sl], g["flags"][sl]
                z = np.load(npz)
                eng = z["values"][ft_eri_positions(g["orbitals"][sl].astype(np.int64), z["lut"])]
                ok = (flags & 1) == 1
                results[lab][cid] = float(np.abs(eng - ref)[ok].max()) if ok.any() else 0.0
                if cid not in old:
                    old[cid] = float(np.abs(g["engine"][sl] - ref)[ok].max()) if ok.any() else 0.0
                if args.write:
                    results[lab].setdefault("_values", {})[cid] = eng

    for lab in labels:
        r = {k: v for k, v in results[lab].items() if not k.startswith("_")}
        if not r:
            print(f"{lab}: no clusters")
            continue
        new, was = np.array(list(r.values())), np.array([old[c] for c in r])
        print(f"{lab}: {len(r)} clusters  worst {new.max():.1e} (was {was.max():.1e})  "
              f">1e-11: {(new > 1e-11).sum()} (was {(was > 1e-11).sum()})  "
              f"better {(new < 0.5 * was).sum()}  worse {(new > 2 * was).sum()}")
        for c in sorted(r, key=lambda c: -r[c])[:5]:
            print(f"   {c} {r[c]:.1e} (was {old[c]:.1e})")

    if args.write:
        shutil.copyfile(args.dataset, args.write)
        vals = results[labels[0]].get("_values", {})
        done = [json.loads(l) for l in (args.reruns[0] / "done.jsonl").read_text().splitlines() if l.strip()]
        with h5py.File(args.write, "r+") as h5:
            for cid, eng in vals.items():
                first, count = rows[cid]
                h5["integrals/engine"][first:first + count] = eng
            h5.attrs["engine_rerun"] = json.dumps({
                "clusters": len(vals),
                "options": sorted({(d.get("three_centre"), d.get("tail"), d.get("lmax"), d.get("engine_version"))
                                   for d in done if d.get("ok")}),
            })
        print(f"wrote {args.write}: engine column replaced for {len(vals)} clusters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
