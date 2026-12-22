#!/usr/bin/env python3
"""Run the engine (ft_eri at its automatic options) on every dataset cluster and store its value
for each reference entry.

    engine_compare.py clusters.jsonl ref_dir [ref_dir ...] -o engine_dir [--jobs 4]

For each cluster with a gto-eri-gpu output (<cluster_id>.bin in one of the ref_dirs) this writes
<engine_dir>/<cluster_id>.npy: float64, the engine's value of every entry of the .bin, in the
.bin's order, and appends a line to <engine_dir>/done.jsonl with the options used and the time.
Clusters whose .npy exists are skipped, so an interrupted run resumes.

The options are exactly what `qe-sto-integrals run` would pick for the cluster
(qe_sto_integrals.options.auto_options: lmax, momentum tail, exact passes), and ft_eri is found
the same way (FT_ERI_BINARY or PATH; data from QE_STO_DATA_DIR).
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
from dataset_io import ft_eri_positions, load_clusters, read_bin, slot_orbitals  # noqa: E402

from qe_sto_integrals import __version__  # noqa: E402
from qe_sto_integrals.driver import _binary, _data_dir, _tail_tables  # noqa: E402
from qe_sto_integrals.options import auto_options, ft_eri_flags, legendre_file_name  # noqa: E402

PLAN_KEYS = ("n_basis_functions", "n_pairs", "n_slots", "packing", "centers", "orbitals")


def run_one(cluster: dict, ref: Path, out_dir: Path, eri_bin: str, data: Path, tables: str) -> dict:
    cid = cluster["cluster_id"]
    doc = {k: cluster[k] for k in PLAN_KEYS if k in cluster}
    options = auto_options(doc)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"eng-{cid}-", dir=out_dir) as tmp:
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
            values = h5["eri/values"][()]
            lut = h5["lookup/pair_index_lut"][()]
    b = read_bin(ref)
    engine = values[ft_eri_positions(slot_orbitals(b["slot"]), lut)]
    tmp_npy = out_dir / f"{cid}.npy.tmp"
    with tmp_npy.open("wb") as f:
        np.save(f, engine.astype(np.float64))
    tmp_npy.rename(out_dir / f"{cid}.npy")
    err = np.abs(engine - b["value"])
    return {"cluster_id": cid, "ok": True, "seconds": round(time.monotonic() - t0, 3), "n": int(len(engine)),
            "max_abs_diff": float(err.max()) if len(err) else 0.0, "tail": options["tail"],
            "three_centre": options["three_centre"], "lmax": options["eri"]["lmax"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clusters", type=Path)
    ap.add_argument("ref_dirs", type=Path, nargs="+")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4, help="ft_eri processes at once on the GPU")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    refs = {p.stem: p for d in args.ref_dirs for p in d.glob("*.bin")}
    todo = [c for c in load_clusters(args.clusters)
            if c["cluster_id"] in refs and not (args.output / f"{c['cluster_id']}.npy").exists()]
    eri_bin, data = _binary("FT_ERI_BINARY", "ft_eri"), _data_dir()
    tables = str(_tail_tables(data, args.output))
    # Fail fast when the binary cannot start at all (a missing shared library made every one of
    # 2935 clusters fail in 7 s, and assemble then wrote an empty file).
    probe = subprocess.run([eri_bin, "--help"], capture_output=True, text=True)
    if "error while loading shared libraries" in probe.stderr:
        print(f"{eri_bin} cannot start: {probe.stderr.strip()}", file=sys.stderr)
        return 2
    print(f"engine {__version__}: {len(todo)} clusters to run", file=sys.stderr)
    failed = 0
    with (args.output / "done.jsonl").open("a") as done, cf.ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_one, c, refs[c["cluster_id"]], args.output, eri_bin, data, tables) for c in todo]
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
