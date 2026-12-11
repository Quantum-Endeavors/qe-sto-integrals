"""qe-sto-integrals: exact and near-exact integrals over Slater-type orbitals on the GPU.

The engine is the C++/CUDA programs ``sto-build-core-matrices`` and ``ft_eri``; this package is
the driver around them (``qe-sto-integrals run input.json -o result.h5``), the input rules, the
automatic options, the orbital enumeration and the result-file layout.
"""

__version__ = "0.1.0"
