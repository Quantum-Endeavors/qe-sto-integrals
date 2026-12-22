#!/usr/bin/env python3
"""Run the engine on dataset clusters with option overrides, keeping ft_eri's packed output.

    engine_rerun.py CLUSTERS.jsonl [...] -o OUT_DIR [--only IDS.txt] [--three-centre auto|exact|off]
                    [--tail auto|taylor_model|rational_filon] [--lmax N] [--jobs 4]

For each cluster it writes OUT_DIR/<cluster_id>.npz with the packed values (`values`) and the pair
lookup (`lut`) and appends a line to OUT_DIR/done.jsonl with the options used. No reference values
are needed here: engine_merge.py compares (and optionally replaces the engine column) against the
assembled dataset file, which stores each entry's orbitals and reference value.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_io import load_clusters  # noqa: E402
from engine_compare import PLAN_KEYS  # noqa: E402

from qe_sto_integrals import __version__  # noqa: E402
from qe_sto_integrals.driver import _binary, _data_dir, _tail_tables  # noqa: E402
from qe_sto_integrals.options import TAIL_NODES, auto_options, ft_eri_flags, legendre_file_name  # noqa: E402


def options_for(doc: dict, args: argparse.Namespace) -> dict:
    options = auto_options(doc)
    if args.three_centre != "auto":
        options["three_centre"] = args.three_centre
    if args.tail != "auto":
        options["tail"] = args.tail
        options["tail_nodes"] = TAIL_NODES if args.tail == "rational_filon" else 0
    if args.lmax:
        options["eri"]["lmax"] = args.lmax
    return options


def run_one(cluster: dict, args: argparse.Namespace, eri_bin: str, data: Path, tables: str) -> dict:
    cid = cluster["cluster_id"]
    doc = {k: cluster[k] for k in PLAN_KEYS if k in cluster}
    options = options_for(doc, args)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"eng-{cid}-", dir=args.output) as tmp:
        work = Path(tmp)
        plan_path = work / "plan.json"
        plan_path.write_text(json.dumps({**doc, "options": options["eri"]}))
        cmd = [eri_bin, str(plan_path), "-c", str(data / "legendre" / legendre_file_name(options["eri"]["lmax"])),
               "-o", str(work / "eri.h5"),
               *ft_eri_flags(options, tables if options["tail"] == "taylor_model" else None)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return {"cluster_id": cid, "ok": False, "error": proc.stderr[-2000:]}
        with h5py.File(work / "eri.h5", "r") as h5:
            values, lut = h5["eri/values"][()], h5["lookup/pair_index_lut"][()]
    tmp_npz = args.output / f"{cid}.tmp.npz"
    np.savez(tmp_npz, values=values.astype(np.float64), lut=lut.astype(np.int32))
    tmp_npz.rename(args.output / f"{cid}.npz")
    return {"cluster_id": cid, "ok": True, "seconds": round(time.monotonic() - t0, 3), "tail": options["tail"],
            "three_centre": options["three_centre"], "lmax": options["eri"]["lmax"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clusters", type=Path, nargs="+")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--only", type=Path, help="file with one cluster id per line")
    ap.add_argument("--three-centre", choices=("auto", "exact", "off"), default="auto")
    ap.add_argument("--tail", choices=("auto", "taylor_model", "rational_filon"), default="auto")
    ap.add_argument("--lmax", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    only = set(args.only.read_text().split()) if args.only else None
    todo = [c for p in args.clusters for c in load_clusters(p)
            if (only is None or c["cluster_id"] in only) and not (args.output / f"{c['cluster_id']}.npz").exists()]
    eri_bin, data = _binary("FT_ERI_BINARY", "ft_eri"), _data_dir()
    probe = subprocess.run([eri_bin, "--help"], capture_output=True, text=True)
    if "error while loading shared libraries" in probe.stderr:
        print(f"{eri_bin} cannot start: {probe.stderr.strip()}", file=sys.stderr)
        return 2
    tables = str(_tail_tables(data, args.output))
    print(f"engine {__version__}: {len(todo)} clusters, three_centre={args.three_centre} tail={args.tail} "
          f"lmax={args.lmax or 'auto'}", file=sys.stderr)
    failed = 0
    with (args.output / "done.jsonl").open("a") as done, cf.ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_one, c, args, eri_bin, data, tables) for c in todo]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            r = fut.result()
            r["engine_version"] = __version__
            failed += not r["ok"]
            done.write(json.dumps(r) + "\n")
            done.flush()
            if i % 100 == 0 or not r["ok"]:
                print(f"{i}/{len(todo)} {r['cluster_id']} {'ok' if r['ok'] else 'FAILED'}", file=sys.stderr)
            if i == 20 and failed == 20:
                print(f"the first 20 clusters all failed, stopping: {r.get('error', '')[:500]}", file=sys.stderr)
                pool.shutdown(wait=False, cancel_futures=True)
                return 2
    print(f"done, {failed} failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
