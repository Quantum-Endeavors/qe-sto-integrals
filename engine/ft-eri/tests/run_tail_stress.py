#!/usr/bin/env python3
"""Run the infinite-tail stress plans (make_tail_plans.py) through ft_eri and
compare every anchored packed entry with its exact analytic value.

  run_tail_stress.py <plan-dir> <ft_eri binary> <coefficients.h5> <work-dir> [--nodes 0,8,12,16,24,32] [--flags "..."]

For each plan and node count: the full-ERI error of every anchored entry, and
for entries with an exact finite-band value also the error of the ADDED TAIL
alone (ours(M) - ours(0)) against the exact tail (full - band) — the number the
brief's 1e-9 target applies to — and the low band's own error (ours(0) - band).
Also runs an axial copy of the plan (the bond along z) and a translated copy
and reports the largest change (rotation/translation invariance). Writes
<work-dir>/tail_stress_results.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

PAIRS = {"AA": (0, 0), "AB": (0, 1), "BB": (1, 1)}


def run(binary, plan, coefficients, out, flags):
    cmd = [str(binary), str(plan), "-c", str(coefficients), "-o", str(out), *flags]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def entries(path):
    with h5py.File(path, "r") as f:
        values = f["eri/values"][...]
        lut = f["lookup/pair_index_lut"][...]
        M = int(f.attrs["n_pairs"])

    def packed(p, q):
        p, q = min(p, q), max(p, q)
        return p * (2 * M - p + 1) // 2 + (q - p)

    out = {}
    for left, (mu, nu) in PAIRS.items():
        for right, (la, si) in PAIRS.items():
            key = f"{left}|{right}"
            out[key] = float(values[packed(lut[mu, nu], lut[la, si])])
    out["AB|BB"] = out["BB|AB"]
    return out


def variant(plan_path, work, kind):
    plan = json.loads(Path(plan_path).read_text())
    a = np.array(plan["centers"][0]["coordinates"]); b = np.array(plan["centers"][1]["coordinates"])
    d = float(np.linalg.norm(b - a))
    if kind == "axial":
        plan["centers"][1]["coordinates"] = [0.0, 0.0, d]
    elif kind == "translated":
        for c in plan["centers"]:
            c["coordinates"] = [float(x) for x in np.array(c["coordinates"]) + np.array([1.7, -2.3, 0.9])]
    path = work / f"{Path(plan_path).stem}_{kind}.json"
    path.write_text(json.dumps(plan, indent=1))
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan_dir"); parser.add_argument("binary"); parser.add_argument("coefficients"); parser.add_argument("work")
    parser.add_argument("--nodes", default="0,8,12,16,24,32")
    parser.add_argument("--flags", default="")
    args = parser.parse_args()
    plan_dir, work = Path(args.plan_dir), Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    refs = json.loads((plan_dir / "tail_anchor_references.json").read_text())
    node_counts = [int(x) for x in args.nodes.split(",")]
    extra = args.flags.split()
    results = {}
    rows = []
    for name, ref in refs.items():
        plan = plan_dir / f"{name}.json"
        ours = {}
        for M in node_counts:
            flags = (["--tail-nodes", str(M)] if M > 0 else []) + extra
            log = run(args.binary, plan, args.coefficients, work / f"{name}_M{M}.h5", flags)
            (work / f"{name}_M{M}.log").write_text(log)
            ours[M] = entries(work / f"{name}_M{M}.h5")
        # invariance at M = 16 (or the largest requested)
        M_inv = 16 if 16 in node_counts else max(node_counts)
        inv = {}
        for kind in ("axial", "translated"):
            vplan = variant(plan, work, kind)
            flags = (["--tail-nodes", str(M_inv)] if M_inv > 0 else []) + extra
            run(args.binary, vplan, args.coefficients, work / f"{name}_{kind}_M{M_inv}.h5", flags)
            other = entries(work / f"{name}_{kind}_M{M_inv}.h5")
            inv[kind] = max(abs(other[k] - ours[M_inv][k]) for k in other)
        result = {"zeta_A": ref["zeta_A"], "zeta_B": ref["zeta_B"], "distance": ref["distance"], "invariance": inv, "entries": {}}
        for key, anchor in ref["entries"].items():
            e = {"exact_full": anchor["full"], "ours": {str(M): ours[M][key] for M in node_counts},
                 "full_error": {str(M): ours[M][key] - anchor["full"] for M in node_counts}}
            if "band" in anchor and 0 in node_counts:
                e["exact_tail"] = anchor["tail"]
                e["low_band_error"] = ours[0][key] - anchor["band"]
                e["tail_error"] = {str(M): (ours[M][key] - ours[0][key]) - anchor["tail"] for M in node_counts if M > 0}
            result["entries"][key] = e
            tail_err = " ".join(f"M{M}:{e['tail_error'][str(M)]:+.1e}" for M in node_counts if M > 0) if "tail_error" in e else "-"
            rows.append(f"| {name} | {key} | {anchor['full']:.12f} | {ours[node_counts[0]][key] - anchor['full']:+.2e} | "
                        f"{' '.join(f'M{M}:{ours[M][key] - anchor['full']:+.1e}' for M in node_counts if M > 0)} | "
                        f"{e.get('low_band_error', float('nan')):+.1e} | {tail_err} |")
        results[name] = result
        print(f"{name}: invariance axial {inv['axial']:.1e}, translated {inv['translated']:.1e}", flush=True)
    (work / "tail_stress_results.json").write_text(json.dumps(results, indent=1))
    header = ["| plan | entry | exact full | error M=0 | full error per M | low-band error | tail error per M (ours(M)-ours(0) vs exact tail) |",
              "|---|---|---|---|---|---|---|"]
    print("\n".join(header + rows))
    (work / "tail_stress_results.md").write_text("\n".join(header + rows) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
