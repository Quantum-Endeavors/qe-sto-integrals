"""Figure 1 of the revision: end-to-end time per molecule, by stage, and throughput, from results/run3.

    python make_figure1.py results/run3 figure1_runtime.pdf
"""

import glob
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"water_dzp": "water", "alkane_C1H4_dzp": "CH$_4$", "alkane_C2H6_dzp": "C$_2$H$_6$",
         "ethylene_oxide_dzp": "ethylene oxide", "alkane_C4H10_dzp": "C$_4$H$_{10}$",
         "benzene_dzp": "benzene", "alkane_C6H14_dzp": "C$_6$H$_{14}$",
         "alkane_C8H18_dzp": "C$_8$H$_{18}$", "caffeine_dzp": "caffeine"}
STAGES = [("core_seconds", "one-electron integrals", "#257de0"),
          ("eri_seconds", "two-electron integrals", "#f47230"),
          ("write_seconds", "output and overhead", "#00b894")]


def main(run, out):
    rows = []
    for f in glob.glob(f"{run}/*.run.json"):
        d = json.load(open(f))
        key = f.split("/")[-1][:-len(".run.json")]
        t = d["timing"]
        rest = t["total_seconds"] - t["core_seconds"] - t["eri_seconds"]
        rows.append((d["n_unique_eris"], NAMES[key], d["n_basis_functions"], t, rest))
    rows.sort()

    plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 4.0), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    y = range(len(rows))
    labels = [f"{name} ({nbf})" for n, name, nbf, _, _ in rows]
    left = [0.0] * len(rows)
    for key, label, color in STAGES:
        w = [r[3][key] if key != "write_seconds" else r[4] for r in rows]
        a1.barh(y, w, left=left, color=color, height=0.7, label=label, edgecolor="white", linewidth=1)
        left = [a + b for a, b in zip(left, w)]
    for i, r in enumerate(rows):
        a1.text(r[3]["total_seconds"] + 3, i, f"{r[3]['total_seconds']:.1f} s", va="center", fontsize=9)
    a1.set_yticks(list(y), labels)
    a1.set_xlabel("wall-clock time (s)")
    a1.set_xlim(0, max(r[3]["total_seconds"] for r in rows) * 1.18)
    a1.legend(loc="lower right", frameon=False, fontsize=9)
    a1.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    a1.set_axisbelow(True)

    eri_rate = [r[0] / r[3]["eri_seconds"] for r in rows]
    total_rate = [r[0] / r[3]["total_seconds"] for r in rows]
    a2.plot(eri_rate, list(y), "o-", color="#f47230", lw=2, ms=7, label="two-electron stage")
    a2.plot(total_rate, list(y), "s-", color="#257de0", lw=2, ms=7, label="end to end")
    a2.set_xscale("log")
    a2.set_xlabel("unique ERIs per second")
    a2.set_ylim(-0.6, len(rows) + 0.9)
    a2.legend(loc="upper left", frameon=False, fontsize=9)
    a2.grid(axis="x", which="major", color="#e5e5e5", linewidth=0.8)
    a2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out)
    for r, e, t in zip(rows, eri_rate, total_rate):
        print(f"{r[1]:18s} nbf {r[2]:4d} ERIs {r[0]:>12,} total {r[3]['total_seconds']:7.2f} s  ERI {e:.3g}/s  end-to-end {t:.3g}/s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
