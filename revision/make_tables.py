"""LaTeX tables for the IJQC revision, generated from revision/results (no hand-copied numbers).

    python make_tables.py results/run2 results/cpu/gto_expansion_rhf_eo_dzp_eq.jsonl out_dir
"""

import csv
import json
import sys
from pathlib import Path

ATOMS = [r"\mathrm{O}", r"\mathrm{C}_1", r"\mathrm{C}_2", r"\mathrm{H}_1", r"\mathrm{H}_2", r"\mathrm{H}_3", r"\mathrm{H}_4"]
PLAIN_ATOMS = ["O", "C1", "C2", "H1", "H2", "H3", "H4"]
CLASSES = ["ssss", "sssp", "sssd", "sspp", "sspd", "ssdd", "sppp", "sppd", "spdd", "sddd",
           "pppp", "pppd", "ppdd", "pddd"]
P = {-1: "y", 0: "z", 1: "x"}
D = {-2: "xy", -1: "yz", 0: "z^2", 1: "xz", 2: "x^2-y^2"}


def sci(x, digits=1):
    if x == 0:
        return "0"
    m, e = f"{x:.{digits}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def fn(f):
    atom, n, l, m, z = f
    sub = "s" if l == 0 else ("p_{" + P[m] + "}" if l == 1 else "d_{" + D[m] + "}")
    return rf"{ATOMS[atom]}\,{n}{sub}({z:g})"


def main(run, rhf_series, out):
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    eq = json.load(open(run / "eo_dzp_eq.sample.json"))
    st = json.load(open(run / "eo_dzp_stretched.sample.json"))

    # representative integrals: per class, the largest-magnitude component among those that contain the class's tightest function
    lines = []
    for c in CLASSES:
        rows = [r for r in eq["rows"] if r["label"].split(":")[0] == c]
        zmax = max(max(f[4] for f in r["functions"]) for r in rows)
        rows = [r for r in rows if max(f[4] for f in r["functions"]) == zmax]
        r = max(rows, key=lambda r: abs(r["reference"]))
        f = r["functions"]
        lines.append(rf"        $({fn(f[0])}\,{fn(f[1])}\mid {fn(f[2])}\,{fn(f[3])})$ & ${sci(r['value'], 11)}$ & ${sci(abs(r['diff']))}$ \\")
    (out / "tab_eo_examples.tex").write_text("\n".join(lines) + "\n")

    # per-class maxima, both geometries
    def per_class(d):
        res = {}
        for r in d["rows"]:
            c = r["label"].split(":")[0]
            res.setdefault(c, []).append(abs(r["diff"]))
        return {c: (len(v), max(v)) for c, v in res.items()}
    a, b = per_class(eq), per_class(st)
    lines = [rf"        {c} & {a[c][0]} & ${sci(a[c][1])}$ & {b[c][0]} & ${sci(b[c][1])}$ \\" for c in CLASSES + ["3c"]]
    (out / "tab_eo_classes.tex").write_text("\n".join(lines).replace("        3c &", r"        three-center &") + "\n")

    # Table 1 (complex m), this work vs Ref. [9]
    t1 = json.load(open(run / "table1_zeta1_complex.json"))
    lines = []
    for r in t1["rows"]:
        bra, ket = r["integral"].strip("()").split("|")
        sub = lambda t: t[:2] + (f"_{{{t[2:]}}}" if len(t) > 2 else "")
        lab = r"\,".join(sub(t) for t in bra.split()) + r"\mid " + r"\,".join(sub(t) for t in ket.split())
        lines.append(rf"        $({lab})$ & ${r['fortran_ref']:.10f}$ & ${sci(abs(r['ref9'] - r['fortran_ref']))}$ & ${r['engine'][0]:.10f}$ & ${sci(abs(r['engine'][0] - r['fortran_ref']))}$ \\")
    (out / "tab_table1.tex").write_text("\n".join(lines) + "\n")

    # convergence sweep
    s = json.load(open(run / "sweep.json"))
    order = [("default", r"defaults ($L_{\max}=34$, $N_k=96$, 96 panels, tail)"),
             ("paper_settings", r"submitted version ($L_{\max}=22$, 24 panels, no tail)"),
             ("lmax22", r"$L_{\max}=22$"), ("lmax26", r"$L_{\max}=26$"), ("lmax30", r"$L_{\max}=30$"),
             ("radial24", "24 radial panels"), ("radial48", "48 radial panels"),
             ("knodes48", r"$N_k=48$"), ("knodes64", r"$N_k=64$"),
             ("kmax30", r"$K_{\max}=30$"), ("kmax50", r"$K_{\max}=50$"),
             ("notail_kmax40", r"no tail, $K_{\max}=40$"), ("notail_kmax60", r"no tail, $K_{\max}=60$"),
             ("notail_kmax80", r"no tail, $K_{\max}=80$")]
    lines = []
    for key, label in order:
        v = s[key]
        e = v["errors_vs_reference"]
        lines.append(rf"        {label} & ${sci(e['3c']['max_abs'])}$ & ${sci(e['4c']['max_abs'])}$ & ${sci(e['4c']['rms'])}$ & ${sci(abs(v['delta_e_rhf']))}$ & {v['timing']['eri_seconds']:.2f} \\")
    (out / "tab_convergence.tex").write_text("\n".join(lines) + "\n")
    ref = s["reference"]
    (out / "convergence_reference.txt").write_text(json.dumps({"eri_mod": ref["eri_mod"], "e_rhf": ref["e_rhf"],
                                                                "eri_seconds": ref["timing"]["eri_seconds"]}))

    # RHF: STO vs Gaussian expansions
    log = (run / "rhf_eo_dzp_eq.log").read_text()
    e_sto = json.loads(log[log.index("{"):])["e_rhf"]
    series = [json.loads(l) for l in open(rhf_series)]
    lines = [rf"        {d['N']} & ${d['e_rhf']:.8f}$ & ${sci(d['e_rhf'] - e_sto)}$ & {d['seconds']:.0f} \\" for d in series]
    (out / "tab_rhf.tex").write_text("\n".join(lines) + "\n")

    # supplementary data: every sampled component
    with open(out / "eo_dzp_eri_sample.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["geometry", "label", "i", "j", "k", "l",
                    *[f"{x}{q}" for q in range(1, 5) for x in ("atom", "n", "l", "m", "zeta")],
                    "this_work", "gto_reference", "reference_error_estimate", "difference"])
        for name, d in (("equilibrium", eq), ("stretched_CO", st)):
            for r in d["rows"]:
                w.writerow([name, r["label"], *r["orbitals"],
                            *[x if k != 0 else PLAIN_ATOMS[x] for f in r["functions"] for k, x in enumerate(f)],
                            repr(r["value"]), repr(r["reference"]), repr(r["reference_error"]), repr(r["diff"])])
    print("tables written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
