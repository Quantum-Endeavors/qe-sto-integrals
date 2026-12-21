#!/usr/bin/env python3
"""Engine error against the reference, by class, for a dataset file with /integrals/engine.

    summary.py gto_eri_reference_v3.h5 [--max-zeta 50] [--json]

Classes: centre pattern (ABCD, AA|BC, AB|CC, AB|AC), the largest n - l in the entry, the largest
zeta in the entry, the largest l, and the cluster's shell set and edge case. For each: entries,
max |engine - reference|, its 99.9th percentile, entries above 1e-11 and the largest reference
`error` (the reference's own convergence estimate) in that class. Only converged entries count.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_io import PATTERNS  # noqa: E402

CLAIM = 1e-11


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    with h5py.File(args.dataset, "r") as h5:
        g = h5["integrals"]
        value, engine, ref_err = g["value"][()], g["engine"][()], g["error"][()].astype(np.float64)
        flags, cluster, orbs = g["flags"][()], g["cluster"][()], g["orbitals"][()].astype(np.int64)
        plans = [json.loads(p) for p in h5["clusters/plan"][()]]
        shells = [s.decode() for s in h5["clusters/shells"][()]]
        edge = [s.decode() for s in h5["clusters/edge"][()]]

    # per-entry n - l, l and zeta maxima from each cluster's orbital table
    nl_max = np.zeros(len(value), np.int8)
    l_max = np.zeros(len(value), np.int8)
    z_max = np.zeros(len(value))
    starts = np.flatnonzero(np.r_[True, cluster[1:] != cluster[:-1]])
    ends = np.r_[starts[1:], len(cluster)]
    for a, b in zip(starts, ends):
        o = plans[cluster[a]]["orbitals"]
        nl = np.array([x["n"] - x["l"] for x in o]); ll = np.array([x["l"] for x in o]); zz = np.array([x["zeta"] for x in o])
        idx = orbs[a:b]
        nl_max[a:b], l_max[a:b], z_max[a:b] = nl[idx].max(1), ll[idx].max(1), zz[idx].max(1)

    ok = (flags & 1).astype(bool)
    diff = np.abs(engine - value)
    pattern = (flags >> 2) & 3
    shell_of = np.array(shells, dtype=object)[cluster]
    edge_of = np.array(edge, dtype=object)[cluster]

    groups: list[tuple[str, str, np.ndarray]] = [("all", "all", ok)]
    groups += [("pattern", PATTERNS[c], ok & (pattern == c)) for c in sorted(PATTERNS)]
    groups += [("max n-l", str(v), ok & (nl_max == v)) for v in sorted(set(nl_max.tolist()))]
    groups += [("max l", str(v), ok & (l_max == v)) for v in sorted(set(l_max.tolist()))]
    bins = [0, 1, 5, 16, 25, 50.0000001]
    groups += [("max zeta", f"{lo:g}-{hi:.0f}", ok & (z_max > lo) & (z_max <= hi)) for lo, hi in zip(bins, bins[1:])]
    groups += [("shells", s, ok & (shell_of == s)) for s in sorted(set(shells))]
    groups += [("edge", e, ok & (edge_of == e)) for e in sorted(set(edge)) if e]

    rows = []
    for kind, name, m in groups:
        d = diff[m]
        rows.append({"class": kind, "name": name, "entries": int(m.sum()),
                     "max": float(d.max()) if d.size else None,
                     "p999": float(np.quantile(d, 0.999)) if d.size else None,
                     "above_1e-11": int((d > CLAIM).sum()),
                     "max_reference_error": float(ref_err[m].max()) if d.size else None})
    worst = np.argsort(np.where(ok, diff, -1))[::-1][:10]
    tops = [{"cluster": plans[cluster[i]]["cluster_id"], "orbitals": orbs[i].tolist(), "reference": float(value[i]),
             "engine": float(engine[i]), "diff": float(diff[i]), "reference_error": float(ref_err[i]),
             "pattern": PATTERNS[int(pattern[i])], "max_zeta": float(z_max[i]), "max_n_minus_l": int(nl_max[i])}
            for i in worst]
    summary = {"entries": int(len(value)), "not_converged": int((~ok).sum()), "classes": rows, "worst": tops}
    if args.json:
        print(json.dumps(summary, indent=1))
        return 0
    print(f"{summary['entries']} entries, {summary['not_converged']} not converged (excluded)")
    print(f"{'class':10s} {'':16s} {'entries':>11s} {'max':>9s} {'p99.9':>9s} {'>1e-11':>7s} {'ref err':>9s}")
    for r in rows:
        f = lambda v: f"{v:9.1e}" if v is not None else f"{'-':>9s}"
        print(f"{r['class']:10s} {r['name']:16s} {r['entries']:11d} {f(r['max'])} {f(r['p999'])} {r['above_1e-11']:7d} {f(r['max_reference_error'])}")
    print("worst entries:")
    for t in tops:
        print(f"  {t['cluster']} {t['orbitals']} {t['pattern']:6s} diff {t['diff']:.2e} ref {t['reference']: .6e} "
              f"ref_err {t['reference_error']:.1e} zeta_max {t['max_zeta']:.3g} n-l {t['max_n_minus_l']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
