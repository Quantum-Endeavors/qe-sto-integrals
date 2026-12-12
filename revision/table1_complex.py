"""Table 1 of the paper (complex-m labels) rebuilt from the engine's real-harmonic ERIs.

    python table1_complex.py results/run2/table1_zeta1.h5
"""
import itertools, json, sys
import h5py, numpy as np

S2 = 1 / np.sqrt(2)
OFF = {"1s": 0, "2s": 1, "2p": 2, "3d": 5}   # per atom: 1s, 2s, 2p(m=-1,0,1), 3d(m=-2..2); 10 functions per atom
TABLE = [("1s 1s|1s 1s", 0.3111837840), ("1s 1s|2s 1s", 0.2622985772), ("2s 2s|2s 2s", 0.2849043960),
         ("1s 1s|2s 2p-1", -0.1226144752), ("1s 2s|2s 2p-1", -0.1006677390), ("2s 2p-1|1s 1s", -0.0038018631),
         ("3d-1 3d-1|3d-1 3d-1", 0.1740122896), ("3d+2 3d+1|3d+2 3d+1", 0.0026966172),
         ("3d+1 3d+1|3d+2 3d+2", 0.1531260163), ("3d+1 3d+1|3d+1 3d+1", 0.1740122896)]
REF9 = [0.3111833868, 0.2622982796, 0.2849033657, -0.1226143244, -0.1006677105, -0.0038019086,
        0.1740055577, 0.0026966033, 0.1531198704, 0.1740055577]
PAPER = [0.3111837840, 0.2622985772, 0.2849043959, -0.1226144752, -0.1006677390, -0.0038018631,
         0.1740122879, 0.0026966172, 0.1531260148, 0.1740122879]


def complex_function(atom, label, cs):
    """{orbital index: coefficient} of the complex STO Y_l^m on `atom`."""
    shell, m = label[:2], int(label[2:]) if len(label) > 2 else 0
    l = {"s": 0, "p": 1, "d": 2}[shell[1]]
    base = 10 * atom + OFF[shell]
    idx = lambda mm: base + mm + l        # real S_{l,mm}
    if m == 0:
        return {idx(0): 1.0}
    a = abs(m)
    phase = (-1) ** a if (cs and m > 0) else 1
    if m > 0:
        return {idx(a): phase * S2, idx(-a): phase * 1j * S2}
    return {idx(a): S2, idx(-a): -1j * S2}


def main(path):
    with h5py.File(path) as f:
        eri = f["eri"][...]

    def real_eri(i, j, k, l):
        p = lambda a, b: max(a, b) * (max(a, b) + 1) // 2 + min(a, b)
        return eri[p(p(i, j), p(k, l))]

    best = None
    for cs, conj in itertools.product((False, True), ("none", "1,3")):
        rows = []
        for (label, ref), r9, paper in zip(TABLE, REF9, PAPER):
            fns = label.replace("|", " ").split()
            cf = [complex_function(a, t, cs) for a, t in enumerate(fns)]
            if conj == "1,3":
                cf[0] = {k: np.conj(v) for k, v in cf[0].items()}
                cf[2] = {k: np.conj(v) for k, v in cf[2].items()}
            v = sum(c0 * c1 * c2 * c3 * real_eri(i0, i1, i2, i3)
                    for (i0, c0), (i1, c1), (i2, c2), (i3, c3) in itertools.product(*[d.items() for d in cf]))
            rows.append({"integral": f"({label})", "engine": complex(v), "fortran_ref": ref, "ref9": r9, "paper_v1": paper})
        worst = max(abs(r["engine"].real - r["fortran_ref"]) for r in rows)
        print(f"CS phase {cs!s:5s} conjugate {conj:5s}: max |engine - Fortran| = {worst:.2e}")
        if best is None or worst < best[0]:
            best = (worst, cs, conj, rows)
    worst, cs, conj, rows = best
    print(f"\nbest: CS phase {cs}, conjugate {conj}\n")
    print(f"{'integral':26s} {'this work':>14s} {'Fortran [27]':>14s} {'|diff|':>8s} {'Ref.[9] |diff|':>14s} {'arXiv v1 |diff|':>15s} {'Im':>8s}")
    for r in rows:
        e = r["engine"]
        print(f"{r['integral']:26s} {e.real:14.10f} {r['fortran_ref']:14.10f} {abs(e.real - r['fortran_ref']):8.1e} "
              f"{abs(r['ref9'] - r['fortran_ref']):14.1e} {abs(r['paper_v1'] - r['fortran_ref']):15.1e} {e.imag:8.1e}")
    json.dump({"cs_phase": cs, "conjugate": conj,
               "rows": [{**r, "engine": [r["engine"].real, r["engine"].imag]} for r in rows]},
              open(path.replace(".h5", "_complex.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
