# dft-matrices

The library `sto_dft` and the program `sto-dft-matrices`: for one density over Slater functions, or one each for alpha and beta electrons, the
Coulomb, exact-exchange and exchange-correlation matrices and energies. Use, files, method and accuracy:
`docs/kohn-sham-matrices.md`.

| file | what |
|---|---|
| `include/sto_dft/matrix_builder.hpp` | `MatrixBuilder`: set up once per molecule, `build(density)` per iteration |
| `matrix_store.hpp`, `src/matrix_store.cpp` | `MatrixStore`: several molecules sharing one GPU; the least recently used gives way |
| `serve.hpp`, `src/serve.cpp` | `--serve`: requests and replies as JSON lines |
| `basis_math.hpp`, `grid_math.hpp`, `vv10_math.hpp` | the formulas for single points, shared by host and GPU code |
| `spin_density.hpp` | how the matrices of one spin or two are laid out: [N, N] or [2, N, N] |
| `src/*_host.cpp` | the reference implementation |
| `src/cuda/coulomb_exchange.cu` | J and K from the packed ERIs, resident on the GPU or streamed from host memory |
| `src/cuda/grid_potential.cu` | functions and density on the grid, Libxc on the GPU, the V_xc matrix, VV10, Becke weights |
| `src/starting_density.cpp` | superposition of spherical atoms |
| `tests/make_reference.py` | writes `tests/data/water_gaussian_reference.h5` with PySCF |
| `tests/check_slater_scf.py`, `tests/check_slater_forces.py` | self-consistent energies and forces of closed- and open-shell molecules against PySCF (not part of ctest; needs PySCF) |
| `tests/measure_serve.py` | time and memory per matrix of `--serve` on a GPU |

`basis_math.hpp` evaluates Gaussians too: that is what lets the tests compare matrices with PySCF element by
element.
