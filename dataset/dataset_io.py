"""Shared helpers: read gto-eri-gpu's per-cluster .bin files, invert packed slots, classify
entries by centre pattern."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAGIC = b"GTOGPU1\0"

# Centre pattern of an entry (mu nu | lam sig) with centres (a b | c d), 8-fold canonical.
PATTERNS = {0: "ABCD", 1: "AA|BC", 2: "AB|CC", 3: "AB|AC"}
TAYLOR_MAX_ZETA = 16.0


def read_bin(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path}: not a gto-eri-gpu output")
        n = int(np.frombuffer(f.read(8), dtype="<u8")[0])
        out = {
            "slot": np.frombuffer(f.read(8 * n), dtype="<u8"),
            "value": np.frombuffer(f.read(8 * n), dtype="<f8"),
            "error": np.frombuffer(f.read(8 * n), dtype="<f8"),
            "level": np.frombuffer(f.read(n), dtype="u1"),
            "converged": np.frombuffer(f.read(n), dtype="u1"),
        }
    return out


def unpair(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of pair_index: k = a(a+1)/2 + b, a >= b."""
    k = np.asarray(k, dtype=np.uint64)
    a = ((np.sqrt(8.0 * k.astype(np.float64) + 1.0) - 1.0) // 2).astype(np.uint64)
    # float rounding near triangular numbers
    a = np.where(a * (a + 1) // 2 > k, a - 1, a)
    a = np.where((a + 1) * (a + 2) // 2 <= k, a + 1, a)
    return a, k - a * (a + 1) // 2


def slot_orbitals(slot: np.ndarray) -> np.ndarray:
    """(n, 4) orbital indices (mu, nu, lam, sig), mu >= nu, lam >= sig, pair(mu,nu) >= pair(lam,sig)."""
    P, Q = unpair(slot)
    mu, nu = unpair(P)
    lam, sig = unpair(Q)
    return np.stack([mu, nu, lam, sig], axis=1).astype(np.int64)


def ft_eri_positions(orbs: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Positions of (mu, nu, lam, sig) rows in an ft_eri `eri/values` array, via the file's
    `lookup/pair_index_lut` (engine/eri/include/fourier_sto/eri_output.hpp). Not the planner slot."""
    lut = np.asarray(lut, dtype=np.int64)
    p, q = lut[orbs[:, 0], orbs[:, 1]], lut[orbs[:, 2], orbs[:, 3]]
    p, q = np.minimum(p, q), np.maximum(p, q)
    m = int(lut.max()) + 1
    return p * (2 * m - p + 1) // 2 + (q - p)


def load_clusters(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def classify(cluster: dict, orbs: np.ndarray) -> dict[str, np.ndarray]:
    """Per entry: n_centres, pattern code (PATTERNS), taylor-domain flag."""
    centre = np.array([o["center_id"] for o in cluster["orbitals"]])
    zeta = np.array([o["zeta"] for o in cluster["orbitals"]])
    c = centre[orbs]
    n_centres = np.array([len(set(r)) for r in c.tolist()], dtype=np.uint8)
    pattern = np.zeros(len(orbs), dtype=np.uint8)
    pattern[(n_centres == 3) & (c[:, 0] == c[:, 1])] = 1
    pattern[(n_centres == 3) & (c[:, 2] == c[:, 3])] = 2
    pattern[(n_centres == 3) & (c[:, 0] != c[:, 1]) & (c[:, 2] != c[:, 3])] = 3
    taylor = (zeta[orbs] <= TAYLOR_MAX_ZETA).all(axis=1)
    return {"n_centres": n_centres, "pattern": pattern, "taylor": taylor}
