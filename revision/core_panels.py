"""RHF energy of ethylene oxide against the number of radial panels in the core-matrix grid.

The paper's RHF energies were computed with 16 panels, the default before commit e517706 (64 now).
For each geometry this runs the whole engine with 16, 64 and 256 panels (the ERIs do not depend on
it) and reports the RHF energy and max |dS|, |dT|, |dV|, |dH| against 256 panels.

    python core_panels.py out.json inputs/eo_dzp_eq.json inputs/eo_dzp_stretched.json
"""

import json
import sys
from pathlib import Path

import h5py
import numpy as np

import common

PANELS = (16, 64, 256)


def main(out: str, inputs: list[str]) -> None:
    work = Path(out).with_suffix("")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    report = {}
    for inp in inputs:
        name = Path(inp).stem
        rows = {}
        mats = {}
        for p in PANELS:
            h5 = str(work / f"{name}_p{p}.h5")
            summary = common.run_engine(inp, h5, core_mod={"radial_panels": p})
            r = common.rhf(h5)
            with h5py.File(h5, "r") as f:
                mats[p] = {k: f[k][...] for k in ("S", "T", "V", "H")}
            r["core_options"] = summary["options"]["core"]
            r["core_seconds"] = summary["timing"].get("core_seconds")
            rows[p] = r
            print(name, p, f"{r['e_rhf']:.10f}", flush=True)
        ref = PANELS[-1]
        for p in PANELS:
            d = {k: float(np.abs(mats[p][k] - mats[ref][k]).max()) for k in ("S", "T", "V", "H")}
            rows[p]["max_abs_diff_vs_ref"] = d
            rows[p]["e_minus_ref"] = rows[p]["e_rhf"] - rows[ref]["e_rhf"]
        report[name] = {str(p): rows[p] for p in PANELS}
    Path(out).write_text(json.dumps(report, indent=1))
    for name, rows in report.items():
        for p, r in rows.items():
            print(f"{name:20s} panels {p:>4s}  E = {r['e_rhf']:.10f}  E - E(256) = {r['e_minus_ref']:+.2e}  "
                  f"max|dV| = {r['max_abs_diff_vs_ref']['V']:.1e}  max|dS| = {r['max_abs_diff_vs_ref']['S']:.1e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
