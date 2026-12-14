"""Convergence sweep (reviewer 1, Q5): one parameter at a time from the automatic options, against a
tightened reference run. Records ERI errors per centre class, the RHF energy and the timings.

    python sweep.py input.json outdir
"""

import json
import sys
import traceback
from pathlib import Path

from common import centre_count, error_stats, rhf, run_engine

REFERENCE = {"lmax": 38, "k_nodes": 128, "radial_panels": 128}
CASES = [
    ("default", {}, None),
    ("paper_settings", {"lmax": 22, "radial_panels": 24}, "none"),
    ("lmax22", {"lmax": 22}, None), ("lmax26", {"lmax": 26}, None), ("lmax30", {"lmax": 30}, None),
    ("radial24", {"radial_panels": 24}, None), ("radial48", {"radial_panels": 48}, None),
    ("knodes48", {"k_nodes": 48}, None), ("knodes64", {"k_nodes": 64}, None),
    ("kmax30", {"k_max": 30.0}, None), ("kmax50", {"k_max": 50.0}, None),
    ("notail_kmax40", {}, "none"), ("notail_kmax60", {"k_max": 60.0}, "none"), ("notail_kmax80", {"k_max": 80.0}, "none"),
]


def main(inp, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary_path = outdir / "sweep.json"
    results = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    ref = outdir / "reference.h5"
    if "reference" not in results:
        results["reference"] = {"eri_mod": REFERENCE, **run_engine(inp, str(ref), REFERENCE), **rhf(str(ref))}
        summary_path.write_text(json.dumps(results, indent=1))
    classes = centre_count(str(ref))
    for name, mod, tail in CASES:
        if name in results:
            continue
        out = outdir / f"{name}.h5"
        try:
            r = run_engine(inp, str(out), mod, tail)
            r.update(rhf(str(out)))
            r["errors_vs_reference"] = error_stats(str(out), str(ref), classes)
            r["delta_e_rhf"] = r["e_rhf"] - results["reference"]["e_rhf"]
        except Exception:
            r = {"failed": traceback.format_exc()[-3000:]}
        r.update({"eri_mod": mod, "tail_override": tail})
        results[name] = r
        summary_path.write_text(json.dumps(results, indent=1))
        if out.exists() and name != "default":
            out.unlink()
        print(f"sweep {name}: done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
