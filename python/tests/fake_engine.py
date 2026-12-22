"""Stand-ins for sto-build-core-matrices and ft_eri (no GPU): same files, synthetic values.

ERIs are ``value(mu, nu, lam, sig)``, invariant under the 8-fold symmetry, and ft_eri's pair
numbering is a random permutation, so a test can check the reordering exactly."""

from __future__ import annotations

import json
import sys

import h5py
import numpy as np


def value(mu, nu, lam, sig):
    a, b = sorted((mu, nu)), sorted((lam, sig))
    p, q = sorted((tuple(a), tuple(b)))
    return 1.0 + p[0] * 1e-3 + p[1] * 1e-5 + q[0] * 1e-7 + q[1] * 1e-9


def core(plan_path, out_path):
    plan = json.load(open(plan_path))
    n = plan["n_basis_functions"]
    rng = np.random.default_rng(n)
    with h5py.File(out_path, "w") as f:
        for name in ("S", "T", "V_ne", "dipole_x", "dipole_y", "dipole_z"):
            m = rng.standard_normal((n, n))
            f[name] = m + m.T
        f["H_core"] = f["T"][...] + f["V_ne"][...]
        f["orbital_alphas"] = np.array([o["zeta"] for o in plan["orbitals"]])
        f["orbital_norms"] = np.ones(n)
    print(f"backend=cuda n_atoms={len(plan['centers'])} N={n} wall_time=0.001s")


def ft_eri(argv):
    plan = json.load(open(argv[0]))
    out = argv[argv.index("-o") + 1]
    assert "--progress" in argv and "-c" in argv
    if "--tail-model" in argv and len(plan["centers"]) < 2:
        sys.exit("ft_eri: tail: needs at least two atoms")  # as the real one does
    n = plan["n_basis_functions"]
    m = n * (n + 1) // 2
    perm = np.random.default_rng(7).permutation(m)
    lut = np.zeros((n, n), dtype=np.int32)
    pairs = [(a, b) for a in range(n) for b in range(a + 1)]
    orb = [None] * m
    for k, (a, b) in enumerate(pairs):
        lut[a, b] = lut[b, a] = perm[k]
        orb[perm[k]] = (a, b)
    values = np.empty(m * (m + 1) // 2)
    for p in range(m):
        for q in range(p, m):
            values[p * (2 * m - p + 1) // 2 + (q - p)] = value(*orb[p], *orb[q])
    with h5py.File(out, "w") as f:
        f["eri/values"] = values
        f["lookup/pair_index_lut"] = lut
        f.attrs["one_centre"] = "closed_form"
        f.attrs["n_one_centre"] = 3
    print("ONE_CENTRE mode=exact count=3 evaluate_ms=0.1 apply_ms=0.1 max_abs_correction=1e-9")
    print("TWO_CENTRE mode=exact count=40 atom_pairs=3 skipped_pairs=0 evaluate_ms=300.0 wait_ms=20.0 "
          "apply_ms=5.0 max_abs_correction=1e-12")
    print("THREE_CENTRE mode=exact count=120 triples=1 skipped_triples=0 unselected_triples=0 shell_pairs=2/4 "
          "grid_points=1000 evaluate_ms=1500.0 wait_ms=250.0 max_abs_correction=3e-12 device=cuda")
    print("progress: 1/1 tasks", file=sys.stderr)


def gto_blocks(argv):
    """``gto-eri-gpu blocks plan.json quartets.json -o out.json`` with the same synthetic values."""
    assert argv[0] == "blocks"
    plan = json.load(open(argv[1]))
    quartets = json.load(open(argv[2]))["shell_quartets"]
    out = argv[argv.index("-o") + 1]
    orbitals = plan["orbitals"]
    first = [o["orbital_index"] for o in orbitals if o["m"] == -o["l"]]
    blocks = []
    for quartet in quartets:
        f = [first[s] for s in quartet]
        ls = [orbitals[i]["l"] for i in f]
        values = [value(f[0] + i, f[1] + j, f[2] + k, f[3] + m)
                  for i in range(2 * ls[0] + 1) for j in range(2 * ls[1] + 1)
                  for k in range(2 * ls[2] + 1) for m in range(2 * ls[3] + 1)]
        blocks.append({"shells": quartet, "first_orbitals": f, "l": ls, "level": 3, "converged": True,
                       "seconds": 0.0, "values": values, "errors": [0.0] * len(values)})
    json.dump({"blocks": blocks, "not_converged": 0}, open(out, "w"))


if __name__ == "__main__":
    if sys.argv[1] == "core":
        core(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "gto":
        gto_blocks(sys.argv[2:])
    else:
        ft_eri(sys.argv[2:])
