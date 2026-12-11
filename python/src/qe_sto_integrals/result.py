"""The result file: one HDF5 file per calculation (docs/result-format.md).

```
/meta      attributes: format, format_version, engine_version, convention_version, units,
           eri_index, n_basis_functions, n_unique_eris, options_json, timing_json, ...
/geometry  Z [n_atoms] int32, coordinates [n_atoms, 3] float64 (bohr)
/basis     index, atom, n, l, m [N] int32; zeta, norm [N] float64
/S /T /V /H        [N, N] float64 (V = V_ne, H = T + V)
/dipole            [3, N, N] float64, <mu|x_k|nu>, origin (0, 0, 0)
/eri               [T] float64, T = M(M+1)/2, M = N(N+1)/2, position = slot_index(i, j, k, l),
                   1-D chunks of ERI_CHUNK values
```
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .planner import n_pairs, n_slots

__all__ = [
    "CONVENTION_VERSION",
    "ERI_CHUNK",
    "FORMAT",
    "FORMAT_VERSION",
    "eri_positions",
    "read_eri",
    "unpair",
    "write_result",
]

FORMAT = "qe-sto-integrals-result"
FORMAT_VERSION = 1
CONVENTION_VERSION = 1
#: Values per /eri chunk (8 MiB): one partial read touches few chunks.
ERI_CHUNK = 1 << 20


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
    """Values of the given ``(i, j, k, l)`` from a result file (reads only the chunks needed)."""
    q = np.asarray(list(quartets), dtype=np.int64).reshape(-1, 4)
    pos = eri_positions(q)
    unique, inverse = np.unique(pos, return_inverse=True)
    with h5py.File(path, "r") as f:
        values = f["eri"][unique] if len(unique) else np.empty(0)
    return np.asarray(values)[inverse]


def _ft_positions(lo: np.ndarray, hi: np.ndarray, m: int) -> np.ndarray:
    return lo * (2 * m - lo + 1) // 2 + (hi - lo)


def _reorder_eri(src: h5py.Dataset, lut: np.ndarray, dst: h5py.Dataset, progress=None) -> None:
    """Copy ft_eri's ``eri/values`` (its own pair numbering, via ``pair_index_lut``) into ``dst``
    in ``slot_index`` order. Holds the source in memory (host RAM >= the tensor).

    ``slot_index`` is row-major over bra pairs P >= Q, so a block of rows [P0, P1) is one
    contiguous output range. Each row is gathered from the source with precomputed per-pair
    offsets (no square roots), in blocks of about ``ERI_CHUNK`` values."""
    n = lut.shape[0]
    m = n_pairs(n)
    total = n_slots(n)
    if int(lut.max()) + 1 != m or src.shape != (total,):
        raise ValueError("the ERI file does not match the plan")
    a, b = unpair(np.arange(m, dtype=np.int64))
    ft_pair = lut[a, b].astype(np.int64)  # planner pair -> ft pair id
    if len(np.unique(ft_pair)) != m:
        raise ValueError("pair_index_lut is not a bijection on pairs")
    values = src[...]
    bad = int(np.count_nonzero(~np.isfinite(values)))
    if bad:
        raise ValueError(f"the ERI file holds {bad} non-finite values")
    # ft position of (lo, hi), lo <= hi: row_start[lo] + hi - lo.
    row_start = np.arange(m, dtype=np.int64)
    row_start = row_start * (2 * m - row_start + 1) // 2 - row_start
    target = max(dst.chunks[0] if dst.chunks else ERI_CHUNK, 4 * ERI_CHUNK)
    p0 = 0
    while p0 < m:
        # rows [p0, p1) hold sum(p + 1) values; take as many as fit in ``target``.
        s0 = p0 * (p0 + 1) // 2
        p1 = p0 + 1
        while p1 < m and (p1 + 1) * (p1 + 2) // 2 - s0 <= target:
            p1 += 1
        s1 = p1 * (p1 + 1) // 2
        lengths = np.arange(p0 + 1, p1 + 1, dtype=np.int64)
        fp = np.repeat(ft_pair[p0:p1], lengths)
        starts = np.cumsum(lengths) - lengths
        q = np.arange(s1 - s0, dtype=np.int64) - np.repeat(starts, lengths)
        fq = ft_pair[q]
        lo = np.minimum(fp, fq)
        hi = np.maximum(fp, fq)
        dst[s0:s1] = values[row_start[lo] + hi]
        if progress is not None:
            progress(s1, total)
        p0 = p1


def write_result(
    path: str | Path,
    *,
    document: dict[str, Any],
    core_path: str | Path,
    eri_path: str | Path,
    meta: dict[str, Any],
    progress=None,
) -> None:
    """Assemble the result file from the plan document, the core-matrix file and the ERI file.
    Written to ``path + '.partial'`` and renamed when complete."""
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    n = int(document["n_basis_functions"])
    centers, orbitals = document["centers"], document["orbitals"]
    with h5py.File(core_path, "r") as core, h5py.File(eri_path, "r") as eri, h5py.File(tmp, "w") as out:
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
            if key in eri.attrs:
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

        for name, src in (("S", "S"), ("T", "T"), ("V", "V_ne"), ("H", "H_core")):
            matrix = np.asarray(core[src], dtype=np.float64)
            if matrix.shape != (n, n) or not np.all(np.isfinite(matrix)):
                raise ValueError(f"core-matrix {src} is missing, misshapen or not finite")
            out.create_dataset(name, data=matrix)
        out.create_dataset("dipole", data=np.stack([np.asarray(core[f"dipole_{k}"], dtype=np.float64) for k in "xyz"]))

        total = n_slots(n)
        dst = out.create_dataset("eri", shape=(total,), dtype=np.float64, chunks=(min(ERI_CHUNK, total),))
        _reorder_eri(eri["eri/values"], np.asarray(eri["lookup/pair_index_lut"]), dst, progress)
    tmp.replace(path)
