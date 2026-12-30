"""The result file: one HDF5 file per calculation (docs/result-format.md).

```
/meta      attributes: format, format_version, engine_version, convention_version, units,
           eri_index, n_basis_functions, n_unique_eris, options_json, timing_json, ...
/geometry  Z [n_atoms] int32, coordinates [n_atoms, 3] float64 (bohr)
/basis     index, atom, n, l, m [N] int32; zeta, norm [N] float64
/S /T /V /H        [N, N] float64 (V = V_ne, H = T + V)
/W /H_x2c          only with `run --x2c`: <grad mu|V|grad nu> and the scalar X2C Hamiltonian that
                   replaces H; attribute speed_of_light on /H_x2c
/dipole            [3, N, N] float64, <mu|x_k|nu>, origin (0, 0, 0)
/eri               [T] float64, T = M(M+1)/2, M = N(N+1)/2, position = slot_index(i, j, k, l);
                   contiguous, written by ft_eri; absent with `run --no-eri`
/eri_lr            only with `run --long-range`: the same for erf(omega r12)/r12, attribute omega
```
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .planner import n_pairs, n_slots
from .x2c import SPEED_OF_LIGHT, x2c_hamiltonian

__all__ = [
    "CONVENTION_VERSION",
    "FORMAT",
    "FORMAT_VERSION",
    "eri_positions",
    "partial_path",
    "read_eri",
    "unpair",
    "write_result",
]

FORMAT = "qe-sto-integrals-result"
FORMAT_VERSION = 1
CONVENTION_VERSION = 1


def unpair(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``pair_index``: ``k = a(a+1)/2 + b`` with ``a >= b``; exact for k < 2^52."""
    k = np.asarray(k, dtype=np.int64)
    a = ((np.sqrt(8.0 * k.astype(np.float64) + 1.0) - 1.0) // 2).astype(np.int64)
    a = np.where(a * (a + 1) // 2 > k, a - 1, a)
    a = np.where((a + 1) * (a + 2) // 2 <= k, a + 1, a)
    return a, k - a * (a + 1) // 2


def eri_positions(quartets: np.ndarray) -> np.ndarray:
    """``slot_index`` of each row ``(i, j, k, l)`` of an integer array."""
    q = np.asarray(quartets, dtype=np.int64).reshape(-1, 4)

    def pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        hi, lo = np.maximum(a, b), np.minimum(a, b)
        return hi * (hi + 1) // 2 + lo

    return pair(pair(q[:, 0], q[:, 1]), pair(q[:, 2], q[:, 3]))


def read_eri(path: str | Path, quartets: Iterable[Iterable[int]]) -> np.ndarray:
    """Values of the given ``(i, j, k, l)`` from a result file (reads only those)."""
    q = np.asarray(list(quartets), dtype=np.int64).reshape(-1, 4)
    pos = eri_positions(q)
    unique, inverse = np.unique(pos, return_inverse=True)
    with h5py.File(path, "r") as f:
        values = f["eri"][unique] if len(unique) else np.empty(0)
    return np.asarray(values)[inverse]


def partial_path(path: str | Path) -> Path:
    """Where a result is assembled before it is renamed to ``path``."""
    path = Path(path)
    return path.with_name(path.name + ".partial")


def _check_values(values: h5py.Dataset, n: int) -> None:
    if values.shape != (n_slots(n),) or values.dtype != np.float64:
        raise ValueError(f"{values.name} does not match the plan")


def write_result(
    path: str | Path,
    *,
    document: dict[str, Any],
    core_path: str | Path,
    eri_path: str | Path | None,
    meta: dict[str, Any],
    long_range: tuple[float, str | Path] | None = None,
    x2c: bool = False,
) -> None:
    """Complete the result file from the plan document, the core-matrix file and what ft_eri reports.

    ft_eri has already written the ERIs into ``partial_path(path)``, as ``/eri`` and, with
    ``long_range`` = (omega, ERI report file) of the erf(omega r)/r integrals, ``/eri_lr``. The rest
    is added to that file, which is then renamed to ``path``. ``eri_path`` None: a result without ERIs.
    ``x2c``: the core-matrix file holds W; store it and the scalar X2C Hamiltonian."""
    path = Path(path)
    tmp = partial_path(path)
    n = int(document["n_basis_functions"])
    centers, orbitals = document["centers"], document["orbitals"]
    eri_file = contextlib.nullcontext() if eri_path is None else h5py.File(eri_path, "r")
    with h5py.File(core_path, "r") as core, eri_file as eri, h5py.File(tmp, "w" if eri_path is None else "r+") as out:
        g = out.create_group("meta")
        for key, value in meta.items():
            g.attrs[key] = json.dumps(value) if isinstance(value, (dict, list)) else value
        g.attrs["format"] = FORMAT
        g.attrs["format_version"] = FORMAT_VERSION
        g.attrs["convention_version"] = CONVENTION_VERSION
        g.attrs["units"] = "bohr, hartree"
        g.attrs["eri_index"] = "slot_index"
        g.attrs["n_basis_functions"] = n
        g.attrs["n_unique_eris"] = n_slots(n)
        for key in ("definition_sha256", "one_centre", "n_one_centre", "two_centre", "n_two_centre",
                    "three_centre", "n_three_centre", "tail_nodes"):
            if eri is not None and key in eri.attrs:
                value = eri.attrs[key]
                g.attrs[f"eri_{key}"] = value.decode() if isinstance(value, bytes) else value

        geo = out.create_group("geometry")
        geo.create_dataset("Z", data=np.array([c["element"] for c in centers], dtype=np.int32))
        geo.create_dataset("coordinates", data=np.array([c["coordinates"] for c in centers], dtype=np.float64))

        basis = out.create_group("basis")
        basis.create_dataset("index", data=np.arange(n, dtype=np.int32))
        for key, src in (("atom", "center_id"), ("n", "n"), ("l", "l"), ("m", "m")):
            basis.create_dataset(key, data=np.array([o[src] for o in orbitals], dtype=np.int32))
        basis.create_dataset("zeta", data=np.array([o["zeta"] for o in orbitals], dtype=np.float64))
        norms = np.asarray(core["orbital_norms"], dtype=np.float64)
        if norms.shape != (n,) or not np.allclose(np.asarray(core["orbital_alphas"]), basis["zeta"][...], rtol=0, atol=0):
            raise ValueError("the core-matrix file does not match the plan")
        basis.create_dataset("norm", data=norms)

        matrices = {"S": "S", "T": "T", "V": "V_ne", "H": "H_core"}
        if x2c:
            matrices["W"] = "W"
        for name, src in matrices.items():
            if src not in core:
                raise ValueError(f"core-matrix {src} is missing")
            matrix = np.asarray(core[src], dtype=np.float64)
            if matrix.shape != (n, n) or not np.all(np.isfinite(matrix)):
                raise ValueError(f"core-matrix {src} is missing, misshapen or not finite")
            out.create_dataset(name, data=matrix)
        if x2c:
            hamiltonian = out.create_dataset("H_x2c", data=x2c_hamiltonian(*(out[k][...] for k in "STVW")))
            hamiltonian.attrs["speed_of_light"] = SPEED_OF_LIGHT
            hamiltonian.attrs["method"] = "spin-free X2C-1e, point nuclei"
        out.create_dataset("dipole", data=np.stack([np.asarray(core[f"dipole_{k}"], dtype=np.float64) for k in "xyz"]))

        if eri_path is not None:
            _check_values(out["eri"], n)
        if long_range is not None:
            omega, lr_path = long_range
            with h5py.File(lr_path, "r") as lr:
                if "omega" not in lr.attrs or float(lr.attrs["omega"]) != omega:
                    raise ValueError(f"the long-range ERIs were not computed with omega = {omega}")
                values = out["eri_lr"]
                _check_values(values, n)
                values.attrs["omega"] = omega
                values.attrs["operator"] = "erf(omega*r12)/r12"
                if "definition_sha256" in lr.attrs:
                    value = lr.attrs["definition_sha256"]
                    values.attrs["definition_sha256"] = value.decode() if isinstance(value, bytes) else value
    tmp.replace(path)
