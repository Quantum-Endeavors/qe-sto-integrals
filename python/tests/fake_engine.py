"""Stand-ins for sto-build-core-matrices and ft_eri (no GPU): same files, synthetic values.

ERIs are ``value(mu, nu, lam, sig)``, invariant under the 8-fold symmetry."""

from __future__ import annotations

import json
import sys

import h5py
import numpy as np


def value(mu, nu, lam, sig):
    a, b = sorted((mu, nu)), sorted((lam, sig))
    p, q = sorted((tuple(a), tuple(b)))
    return 1.0 + p[0] * 1e-3 + p[1] * 1e-5 + q[0] * 1e-7 + q[1] * 1e-9


def long_range_value(mu, nu, lam, sig, omega):
    return omega * value(mu, nu, lam, sig)


def core(plan_path, out_path):
    plan = json.load(open(plan_path))
    n = plan["n_basis_functions"]
    rng = np.random.default_rng(n)
    with h5py.File(out_path, "w") as f:
        for name in ("S", "T", "V_ne", "dipole_x", "dipole_y", "dipole_z"):
            m = rng.standard_normal((n, n))
            f[name] = m + m.T
        if plan["options"].get("x2c"):  # a hydrogen-like toy: S = 1, T and W positive and negative definite
            f["S"][...] = np.eye(n)
            f["T"][...] = np.diag(1.0 + np.arange(n))
            f["W"] = -np.diag(1.0 + np.arange(n)) ** 2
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
    omega = plan["options"].get("omega", 0.0)
    if omega > 0 and ("--tail-model" in argv or "--tail-nodes" in argv or "exact" in argv):
        sys.exit("ft_eri: no tail and no exact pass with omega > 0")  # as the real one does
    n = plan["n_basis_functions"]
    target, _, dataset = argv[argv.index("--values-into") + 1].rpartition(":")
    pairs = [(a, b) for a in range(n) for b in range(a + 1)]
    values = [value(*bra, *ket) * (omega or 1.0) for p, bra in enumerate(pairs) for ket in pairs[: p + 1]]
    with h5py.File(target, "a") as f:
        f[dataset] = np.array(values)
    with h5py.File(out, "w") as f:
        f.attrs["one_centre"] = "closed_form"
        f.attrs["n_one_centre"] = 3
        if omega > 0:
            f.attrs["omega"] = omega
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
    factor = float(argv[argv.index("--omega") + 1]) if "--omega" in argv else 1.0
    orbitals = plan["orbitals"]
    first = [o["orbital_index"] for o in orbitals if o["m"] == -o["l"]]
    blocks = []
    for quartet in quartets:
        f = [first[s] for s in quartet]
        ls = [orbitals[i]["l"] for i in f]
        values = [factor * value(f[0] + i, f[1] + j, f[2] + k, f[3] + m)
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
