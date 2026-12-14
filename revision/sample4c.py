"""Paper sample of individual ERIs checked against gto-eri-gpu (independent Gaussian-expansion reference).

Shell quartets are chosen per angular-momentum class, so the sample covers every class with the
tightest, most diffuse, nearest and farthest four-centre quartets plus random ones, and a smaller
three-centre sample. Writes every component: orbitals, this engine's value, the reference, its
error estimate and the difference.

    python sample4c.py result.h5 out.json [--per-class-random 3]
"""

import argparse
import itertools
import json
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from qe_sto_integrals.result import eri_positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("out")
    ap.add_argument("--per-class-random", type=int, default=3)
    ap.add_argument("--three-centre", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--all", action="store_true", help="every shell quartet (small molecules only)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    with h5py.File(a.result, "r") as f:
        basis = {k: f["basis"][k][...] for k in ("atom", "n", "l", "m", "zeta")}
        Z, R = f["geometry/Z"][...], f["geometry/coordinates"][...]
        eri = f["eri"][...]
    n = len(basis["n"])
    first = [i for i in range(n) if basis["m"][i] == -basis["l"][i]]
    sh = [{"first": i, "atom": int(basis["atom"][i]), "n": int(basis["n"][i]), "l": int(basis["l"][i]),
           "zeta": float(basis["zeta"][i])} for i in first]
    ns = len(sh)

    # canonical unique shell quartets (ab|cd): a>=b, c>=d, pair(ab)>=pair(cd)
    pairs = [(x, y) for x in range(ns) for y in range(x + 1)]
    by_class = defaultdict(list)
    three = []
    for P in range(len(pairs)):
        for Q in range(P + 1):
            (s1, s2), (s3, s4) = pairs[P], pairs[Q]
            atoms = {sh[s]["atom"] for s in (s1, s2, s3, s4)}
            if len(atoms) == 4 or a.all:
                key = "".join("spdf"[l] for l in sorted(sh[s]["l"] for s in (s1, s2, s3, s4)))
                by_class[key].append((s1, s2, s3, s4))
            elif len(atoms) == 3:
                three.append((s1, s2, s3, s4))

    def zsum(q):
        return sum(sh[s]["zeta"] for s in q)

    def spread(q):
        pts = [R[sh[s]["atom"]] for s in q]
        return sum(np.linalg.norm(p - r) for p, r in itertools.combinations(pts, 2))

    chosen = {}
    for key, qs in sorted(by_class.items()):
        if a.all:
            for q in qs:
                chosen[q] = key
            continue
        picks = {"tightest": max(qs, key=zsum), "most_diffuse": min(qs, key=zsum),
                 "nearest": min(qs, key=spread), "farthest": max(qs, key=spread)}
        for i in rng.choice(len(qs), size=min(a.per_class_random, len(qs)), replace=False):
            picks[f"random{i}"] = qs[i]
        for why, q in picks.items():
            chosen.setdefault(q, f"{key}:{why}")
    for i in rng.choice(len(three), size=min(a.three_centre, len(three)), replace=False) if three else []:
        chosen.setdefault(three[i], "3c:random")

    centers = [{"center_id": i, "element": int(z), "coordinates": [float(c) for c in xyz]} for i, (z, xyz) in enumerate(zip(Z, R))]
    orbitals = [{"orbital_index": i, "center_id": int(basis["atom"][i]), "n": int(basis["n"][i]), "l": int(basis["l"][i]),
                 "m": int(basis["m"][i]), "zeta": float(basis["zeta"][i])} for i in range(n)]
    quartets = sorted(chosen)
    with tempfile.TemporaryDirectory() as tmp:
        plan, qf, out = Path(tmp, "plan.json"), Path(tmp, "q.json"), Path(tmp, "out.json")
        plan.write_text(json.dumps({"centers": centers, "orbitals": orbitals}))
        qf.write_text(json.dumps({"shell_quartets": [list(q) for q in quartets]}))
        t0 = time.monotonic()
        subprocess.run(["gto-eri-gpu", "blocks", str(plan), str(qf), "-o", str(out)], check=False)
        ref_seconds = time.monotonic() - t0
        reference = json.loads(out.read_text())

    rows = []
    for block in reference["blocks"]:
        s = tuple(block["shells"])
        dims = [2 * sh[x]["l"] + 1 for x in s]
        idx = [list(range(sh[x]["first"], sh[x]["first"] + d)) for x, d in zip(s, dims)]
        quads = np.array(list(itertools.product(*idx)))
        mine = eri[eri_positions(quads)]
        for k, (q, v, ref, err) in enumerate(zip(quads, mine, block["values"], block["errors"])):
            rows.append({"orbitals": [int(x) for x in q], "label": chosen.get(s, ""),
                         "functions": [[int(basis["atom"][x]), int(basis["n"][x]), int(basis["l"][x]), int(basis["m"][x]),
                                        float(basis["zeta"][x])] for x in q],
                         "value": float(v), "reference": float(ref), "reference_error": float(err),
                         "diff": float(v - ref), "converged": block["converged"], "ref_block_seconds": block["seconds"]})
    d = np.array([abs(r["diff"]) for r in rows])
    big = np.array([abs(r["reference"]) > 1e-10 for r in rows])
    summary = {"shell_quartets": len(quartets), "components": len(rows), "max_abs_diff": float(d.max()),
               "rms_diff": float(np.sqrt(np.mean(d ** 2))), "components_above_1e-10": int(big.sum()),
               "not_converged_blocks": reference.get("not_converged"), "gto_eri_gpu_seconds": ref_seconds,
               "per_class_max": {}}
    for r in rows:
        c = r["label"].split(":")[0]
        summary["per_class_max"][c] = max(summary["per_class_max"].get(c, 0.0), abs(r["diff"]))
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=0))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
