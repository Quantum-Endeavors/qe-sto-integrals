"""Table 1 of the paper, from the engine's real-harmonic ERIs.

The engine works with real harmonics S_lm (no Condon-Shortley phase; m = -l..l, with S_l,|m| ~ cos(|m| phi)
and S_l,-|m| ~ sin(|m| phi)). Table 1 (from Ref. [10] and the Berlu-Safouhi FORTRAN code) uses complex
harmonics, converted here exactly as in Eq. (7) of the paper:

    Y_l^0 = S_l0,    Y_l^m = (S_l,|m| + i sgn(m) S_l,-|m|) / sqrt(2)   (m != 0),

i.e. Y_l^m ~ P_l^|m|(cos theta) e^{i m phi} with no (-1)^m, and each integral is

    (Phi_1^* Phi_2 | Phi_3^* Phi_4)       (the first function of each electron conjugated).

Reproduce:

    qe-sto-integrals run revision/inputs/table1_zeta1.json -o table1_zeta1.h5
    python revision/table1_complex.py table1_zeta1.h5 [--check-conventions]

--check-conventions also evaluates the three other choices (with a Condon-Shortley factor (-1)^m for m > 0,
and/or without conjugation) and prints their largest difference from the reference: conjugation is
required, and the Condon-Shortley factor changes none of the ten values (the m = +1 functions occur in pairs).
"""
import itertools
import json
import sys

import h5py
import numpy as np

S2 = 1 / np.sqrt(2)
# Basis order on every atom of inputs/table1_zeta1.json: 1s, 2s, 2p (m = -1, 0, 1), 3d (m = -2..2).
FUNCTIONS_PER_ATOM = 10
OFFSET = {"1s": 0, "2s": 1, "2p": 2, "3d": 5}
# (Phi_1 Phi_2 | Phi_3 Phi_4), Phi_i on centre i; reference = Berlu-Safouhi FORTRAN, ten decimal places.
TABLE = [("1s 1s|1s 1s", 0.3111837840), ("1s 1s|2s 1s", 0.2622985772), ("2s 2s|2s 2s", 0.2849043960),
         ("1s 1s|2s 2p-1", -0.1226144752), ("1s 2s|2s 2p-1", -0.1006677390), ("2s 2p-1|1s 1s", -0.0038018631),
         ("3d-1 3d-1|3d-1 3d-1", 0.1740122896), ("3d+2 3d+1|3d+2 3d+1", 0.0026966172),
         ("3d+1 3d+1|3d+2 3d+2", 0.1531260163), ("3d+1 3d+1|3d+1 3d+1", 0.1740122896)]
# Values published in Ref. [10] (Kaur et al., J. Comput. Chem. 2026) and in the submitted version of this paper.
REF10 = [0.3111833868, 0.2622982796, 0.2849033657, -0.1226143244, -0.1006677105, -0.0038019086,
         0.1740055577, 0.0026966033, 0.1531198704, 0.1740055577]
SUBMITTED = [0.3111837840, 0.2622985772, 0.2849043959, -0.1226144752, -0.1006677390, -0.0038018631,
             0.1740122879, 0.0026966172, 0.1531260148, 0.1740122879]


def complex_function(atom, label, cs_phase=False):
    """{real-orbital index: coefficient} of the complex STO with Y_l^m of Eq. (7) on `atom`."""
    shell, m = label[:2], int(label[2:]) if len(label) > 2 else 0
    l = {"s": 0, "p": 1, "d": 2}[shell[1]]
    index = lambda mm: FUNCTIONS_PER_ATOM * atom + OFFSET[shell] + mm + l  # real S_{l,mm}
    if m == 0:
        return {index(0): 1.0}
    a = abs(m)
    phase = (-1) ** a if (cs_phase and m > 0) else 1
    return {index(a): phase * S2, index(-a): phase * np.sign(m) * 1j * S2}


def table(eri, cs_phase=False, conjugate=True):
    def real_eri(i, j, k, l):
        p = lambda a, b: max(a, b) * (max(a, b) + 1) // 2 + min(a, b)
        return eri[p(p(i, j), p(k, l))]

    values = []
    for label, _ in TABLE:
        cf = [complex_function(a, t, cs_phase) for a, t in enumerate(label.replace("|", " ").split())]
        if conjugate:
            cf[0] = {k: np.conj(v) for k, v in cf[0].items()}
            cf[2] = {k: np.conj(v) for k, v in cf[2].items()}
        values.append(complex(sum(c0 * c1 * c2 * c3 * real_eri(i0, i1, i2, i3)
                                  for (i0, c0), (i1, c1), (i2, c2), (i3, c3)
                                  in itertools.product(*[d.items() for d in cf]))))
    return values


def main(path, check=False):
    with h5py.File(path) as f:
        eri = f["eri"][...]
        assert f["basis/l"].shape[0] == 4 * FUNCTIONS_PER_ATOM, "expects the output of inputs/table1_zeta1.json"
    values = table(eri)
    print(f"{'integral':24s} {'reference':>14s} {'Ref.[10] err':>12s} {'this work':>14s} {'error':>8s} {'Im':>8s}")
    for (label, ref), r10, v in zip(TABLE, REF10, values):
        print(f"({label:22s}) {ref:14.10f} {abs(r10 - ref):12.1e} {v.real:14.10f} {abs(v.real - ref):8.1e} {v.imag:8.1e}")
    print(f"max |this work - reference| = {max(abs(v.real - r) for v, (_, r) in zip(values, TABLE)):.2e}")
    if check:
        print("\nother conventions (max |value - reference|):")
        for cs, conj in itertools.product((False, True), (True, False)):
            worst = max(abs(v.real - r) for v, (_, r) in zip(table(eri, cs, conj), TABLE))
            print(f"  Condon-Shortley (-1)^m for m>0: {cs!s:5s}  conjugate Phi_1, Phi_3: {conj!s:5s}  {worst:.2e}")
    out = path[:-3] + "_complex.json" if path.endswith(".h5") else path + "_complex.json"
    json.dump({"convention": "Eq. (7): Y_l^m = (S_l|m| + i sgn(m) S_l,-|m|)/sqrt(2), no Condon-Shortley factor; "
                             "Phi_1 and Phi_3 conjugated",
               "cs_phase": False, "conjugate": "1,3",
               "rows": [{"integral": f"({label})", "engine": [v.real, v.imag], "fortran_ref": ref, "ref9": r10,
                         "paper_v1": sub}
                        for (label, ref), r10, sub, v in zip(TABLE, REF10, SUBMITTED, values)]},
              open(out, "w"), indent=1)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main(sys.argv[1], "--check-conventions" in sys.argv[2:])
