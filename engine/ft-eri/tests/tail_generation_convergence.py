#!/usr/bin/env python3
"""Second convergence study of the brief (section 7): FIX THE RULE (M nodes) and
converge the generation of the tail samples. For every plan the added tail
ours(M) - ours(0) is computed under the production generation settings and
under refinements of each independent ingredient:

  * tail radial panels: Bessel phase per 16-point panel 2 pi (default) vs pi
    vs 4 pi (--tail-phase);
  * real-space extent: tail_exponent + 6 (plan option; changes r_max of every
    block, so the low band changes too — only the ADDED TAIL is compared);
  * polar projection: projection_n_u 48 -> 96 (plan option; same remark);
  * same-centre rows numerical instead of exact (--tail-numeric-same-center),
    which tests the exact evaluator against the refined-grid generator on the
    same-centre blocks inside a complete contraction.

Reports max |delta(added tail)| over the whole packed matrix for each
refinement relative to the production generation.

  tail_generation_convergence.py <ft_eri> <coefficients.h5> <work-dir> <plan.json>... [--nodes 16]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np


def run(binary, plan, coefficients, out, flags):
    cmd = [str(binary), str(plan), "-c", str(coefficients), "-o", str(out), *flags]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def values(path):
    with h5py.File(path, "r") as f:
        return f["eri/values"][...]


def variant_plan(plan_path, work, label, **options):
    plan = json.loads(Path(plan_path).read_text())
    plan["options"].update(options)
    path = work / f"{Path(plan_path).stem}_{label}.json"
    path.write_text(json.dumps(plan, indent=1))
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary"); parser.add_argument("coefficients"); parser.add_argument("work"); parser.add_argument("plans", nargs="+")
    parser.add_argument("--nodes", type=int, default=16)
    args = parser.parse_args()
    work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
    M = args.nodes
    results = {}
    for plan in args.plans:
        name = Path(plan).stem
        plan = Path(plan)
        base_options = json.loads(plan.read_text())["options"]

        def added_tail(plan_file, label, extra):
            off = work / f"{name}_{label}_M0.h5"; on = work / f"{name}_{label}_M{M}.h5"
            run(args.binary, plan_file, args.coefficients, off, [])
            log = run(args.binary, plan_file, args.coefficients, on, ["--tail-nodes", str(M), *extra])
            (work / f"{name}_{label}_M{M}.log").write_text(log)
            return values(on) - values(off)

        reference = added_tail(plan, "production", [])
        scale = float(np.abs(reference).max())
        row = {"plan": name, "max_added_tail": scale, "refinements": {}}
        for label, plan_file, extra in [
            ("tail_phase_pi", plan, ["--tail-phase", "3.141592653589793"]),
            ("tail_phase_4pi", plan, ["--tail-phase", "12.566370614359172"]),
            ("numeric_same_center", plan, ["--tail-numeric-same-center"]),
            ("tail_exponent_plus6", variant_plan(plan, work, "tail_exponent_plus6", tail_exponent=base_options["tail_exponent"] + 6.0), []),
            ("projection_n_u_96", variant_plan(plan, work, "projection_n_u_96", projection_n_u=96), []),
            ("radial_panels_x2", variant_plan(plan, work, "radial_panels_x2", radial_panels=2 * base_options["radial_panels"]), []),
        ]:
            tail = added_tail(plan_file, label, extra)
            delta = float(np.abs(tail - reference).max())
            row["refinements"][label] = {"max_abs_delta": delta, "relative_to_max_tail": delta / max(scale, 1e-300)}
            print(f"{name:28s} {label:22s} max |delta added tail| = {delta:.2e} (max tail {scale:.2e})", flush=True)
        results[name] = row
    (work / "tail_generation_convergence.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
