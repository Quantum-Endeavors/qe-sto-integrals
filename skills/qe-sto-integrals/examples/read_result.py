"""Read a qe-sto-integrals result file (an example to adapt, not a supported API)."""

import sys

import h5py
import numpy as np


def pair(a, b):
    a, b = np.maximum(a, b), np.minimum(a, b)
    return a * (a + 1) // 2 + b


def slot_index(i, j, k, l):
    return pair(pair(i, j), pair(k, l))


def dense_eri(path):
    """The full (N, N, N, N) tensor. Only for small N: it holds N^4 doubles."""
    with h5py.File(path, "r") as f:
        n = int(f["meta"].attrs["n_basis_functions"])
        packed = f["eri"][...]
    idx = np.arange(n)
    i, j, k, l = np.meshgrid(idx, idx, idx, idx, indexing="ij")
    return packed[slot_index(i, j, k, l)]


def entries(path, quartets):
    """Values of a few (i, j, k, l), reading only the chunks needed."""
    q = np.asarray(quartets, dtype=np.int64)
    pos = slot_index(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    unique, inverse = np.unique(pos, return_inverse=True)
    with h5py.File(path, "r") as f:
        return f["eri"][unique][inverse]


if __name__ == "__main__":
    path = sys.argv[1]
    with h5py.File(path, "r") as f:
        print("N =", f["meta"].attrs["n_basis_functions"], " engine", f["meta"].attrs["engine_version"])
        print("trace S =", np.trace(f["S"][...]))
    print("(00|00) =", entries(path, [(0, 0, 0, 0)])[0])
