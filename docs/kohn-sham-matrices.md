# Kohn-Sham matrices

`sto-dft-matrices` computes the two-electron part of the Kohn-Sham matrix for one density matrix: Coulomb,
exact exchange and exchange-correlation, with their energies. Your quantum-chemistry program keeps the
self-consistency cycle; it sends a density and gets one N × N matrix back. All the work is done on the GPU.
Closed-shell and open-shell molecules (one density, or one each for alpha and beta electrons). Forces and geometry optimization: `kohn-sham-forces.md`.

```sh
qe-sto-integrals run input.json -o result.h5                    # add --long-range 0.3 for wb97m-v;
                                                                # --no-eri is enough for pbe and r2scan
sto-dft-matrices result.h5 --starting-density -o start.h5
sto-dft-matrices result.h5 --functional pbe0 --density start.h5 -o potential.h5
```

## Functionals

| name | kind | exact exchange | needs `/eri_lr` |
|---|---|---|---|
| `pbe` | GGA | – | |
| `pbe0` | hybrid GGA | 25 % | |
| `b3lyp` | hybrid GGA (Gaussian's form, with VWN-RPA) | 20 % | |
| `r2scan` | meta-GGA (r²SCAN) | – | |
| `wb97m-v` | range-separated hybrid meta-GGA (ωB97M-V) with VV10 | 15 %, rising to 100 % at long range | ω = 0.3 |

The semilocal parts are evaluated by [Libxc](https://libxc.gitlab.io) 7.

## Files

The first argument is the result file of `qe-sto-integrals run` (`result-format.md`). The density file holds
`/density`, [N, N] float64, symmetric: `D = 2 C Cᵀ` over the occupied orbitals, in the order of the result
file's `/basis`. `--starting-density` writes such a file: a sum of spherical atoms, projected on the basis
and scaled to the number of electrons of the neutral molecule. Each atom is solved in its own basis functions with the electrons of its
ground state, spread evenly over the orbitals of a shell, and with the relativistic Hamiltonian if the file has `/H_x2c`.

**Open shells** (radicals, triplets; transition metals need a result file of `run --x2c`, see `input-format.md`): make `/density` [2, N, N], the density of the alpha electrons
first, then that of the beta electrons: `D_s = C_s C_sᵀ`. The matrices then have the same shape, and everything else stays the
same. The starting density remains the total [N, N]; share it out in proportion to the number of alpha and beta electrons.

The output:

| path | content |
|---|---|
| `/veff` | [N, N]: J − ½ (a K + b K_long) + V_xc. The Kohn-Sham matrix is `/H` of the result file plus this, or `/H_x2c` plus this after `run --x2c` |
| `/veff`, open shell | [2, N, N]: J − (a K_s + b K_long,s) + V_xc,s for each spin s, with J from both densities |
| `/J`, `/K`, `/K_long`, `/vxc` | with `--parts`; for open shells all but `/J` are [2, N, N]; the exchange matrices only where the functional has them |
| attribute `energy_coulomb` | ½ tr D J, D being the density of all electrons |
| attribute `energy_xc` | everything else: `energy_semilocal` + `energy_nonlocal` + `energy_exact_exchange` |
| attribute `grid_electrons` | the density integrated on the grid: how far it is from the electron count shows the grid's quality |
| attributes `functional`, `grid`, `libxc_version` | what was used |

After `run --x2c` use `/H_x2c` wherever this page says H. The file decides: forces, total energies and starting densities of a file
with `/H_x2c` are always the relativistic ones.

The total energy is `tr D H + energy_coulomb + energy_xc` + nuclear repulsion. The same numbers, with
timings, are printed as one JSON line.

## Options

| option | meaning |
|---|---|
| `--grid` | `coarse`, `small`, `medium` (default), `heavy`, `fine`, `ultrafine`; see "Accuracy" |
| `--parts` | also write the separate matrices |
| `--grid-check` | also print the largest error of S and T integrated on the grid, against the result file's |
| `--eri-memory-gb X` | device memory for the integrals, both sets together; by default what is free. What does not fit is streamed from host memory for every matrix |
| `--backend host` | a slow reference implementation on the CPU, for checking |

## Long-running mode

`sto-dft-matrices --serve` keeps running and keeps the integrals and the grid on the GPU between matrices, so only
the first matrix of a molecule pays for the setup. It reads one JSON object per line from standard input and answers
each, in order, with one line on standard output. It ends when standard input is closed.

```
{"command": "open", "molecule": "a", "result": "result.h5"}
{"command": "starting_density", "molecule": "a", "output": "start.h5"}
{"command": "build", "molecule": "a", "functional": "pbe0", "density": "start.h5", "output": "potential.h5"}
{"command": "close", "molecule": "a"}
```

| command | fields | what it does |
|---|---|---|
| `open` | `molecule` (any name), `result` | registers a result file under that name; loads nothing yet |
| `starting_density` | `molecule`, `output` | writes the starting density |
| `build` | `molecule`, `functional`, `density`, `output`; optional `grid` (`medium`), `parts` (false) | writes one output file as described under "Files". Functional and grid may change from one request to the next; the integrals stay |
| `forces` | `molecule`, `functional`, `density`; optional `grid` | the forces on the atoms, in the reply (`kohn-sham-forces.md`) |
| `status` | | what is open and what is on the GPU |
| `release` | | frees the GPU's memory for another program. Everything stays open and is loaded again when it is needed |
| `close` | `molecule` | forgets the molecule |

Every reply has `ok`. When it is false, `error` says why and `kind` is `request` (the request is wrong), `failed`
(it may work if repeated) or `gpu_lost` (the program ends; start it again). A failed request changes nothing for the
other molecules. An `id` in a request comes back in its reply.

The reply to `build` has the energies, and the time spent in seconds: `load_seconds` for bringing the molecule onto the
GPU (almost nothing when it was there), `exchange_seconds` for J and K, `grid_seconds` for the rest. `device_bytes` is the
GPU memory the molecule now holds and `integrals_on_device` the fraction of its integrals that is there.

**Several molecules** can be open at once; they share the GPU and matrices are built one at a time. When there is no room
for the next one, the molecule used longest ago gives way. Nothing has to be written back, because integrals do not
change: the molecule is read again from its result file, which the operating system usually still holds in main memory.
Do not change or remove a result file while it is open. `--gpu-memory-gb X` limits the memory for all molecules
together, apart from up to about 1 GB of scratch space; by default it is what is free, less 1 GiB.

If the integrals of one molecule are larger than that, the part that does not fit is kept in page-locked host memory
and streamed through the GPU for every matrix.

Memory is overwritten with zeros before it is freed, so that one molecule's data does not remain on the GPU for the next.

**A new geometry** of the same molecule has new integrals, hence a new result file: open it, then close the old one. The
density of the old geometry, orthonormalized again, is usually a better start than `starting_density`.

## In PySCF

One override is enough. PySCF then needs no atoms, basis or grid of its own:

```python
import json, subprocess
import h5py, numpy as np
from pyscf import dft, gto, lib

program = subprocess.Popen(["sto-dft-matrices", "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

def request(command, **fields):
    program.stdin.write(json.dumps({"command": command, "molecule": "mol", **fields}) + "\n")
    program.stdin.flush()
    reply = json.loads(program.stdout.readline())
    if not reply["ok"]:
        raise RuntimeError(reply["error"])
    return reply

request("open", result="result.h5")
with h5py.File("result.h5") as f:
    S, H = f["S"][...], f["H"][...]
    Z, R = f["geometry/Z"][...], f["geometry/coordinates"][...]
e_nuc = sum(Z[i] * Z[j] / np.linalg.norm(R[i] - R[j]) for i in range(len(Z)) for j in range(i))

mol = gto.M()                        # no atoms
mol.nelectron = int(Z.sum())         # minus the charge
mol.incore_anyway = True
mf = dft.RKS(mol, xc="pbe0")
mf.energy_nuc = lambda *a: e_nuc     # on mf, not on mol (result-format.md)
mf.get_hcore = lambda *a: H
mf.get_ovlp = lambda *a: S

def get_veff(mol=None, dm=None, *args, **kwargs):
    with h5py.File("density.h5", "w") as f:
        f["density"] = mf.make_rdm1() if dm is None else np.asarray(dm)
    v = request("build", functional="pbe0", density="density.h5", output="potential.h5")
    with h5py.File("potential.h5") as f:
        return lib.tag_array(f["veff"][...], ecoul=v["energy_coulomb"], exc=v["energy_xc"], vj=None, vk=None)

mf.get_veff = get_veff
request("starting_density", output="start.h5")
with h5py.File("start.h5") as f:
    start = f["density"][...]
mf.kernel(dm0=start)
program.stdin.close()                # ends it
```

The functional is the one in the `build` request; the `xc` of `RKS` only labels PySCF's output.

For an open-shell molecule set `mol.spin` to the number of unpaired electrons, use `dft.UKS`, and start from two densities. The
override stays as it is:

```python
mol.spin = 1                         # alpha minus beta electrons
mf = dft.UKS(mol, xc="pbe0")
alpha = (mol.nelectron + mol.spin) / (2 * mol.nelectron)
mf.kernel(dm0=np.array([alpha * start, (1 - alpha) * start]))
```

`mf.spin_square()` then tells how pure the spin state is. The calculation stays in the spin state that `mol.spin` sets, so compare
several when it is not obvious which is lowest.

## Method

**Coulomb and exchange** are sums over the packed ERIs of the result file, in double precision. There is no
density fitting and no grid in them.

Without `/eri` in the result file (`run --no-eri`, only for functionals without exact exchange) the Coulomb matrix
comes from the density on the grid instead (`kohn-sham-forces.md`). The grid then has to resolve more. Caffeine's
self-consistent PBE energy minus the one with `/eri` on `ultrafine`, in Eh: `small` 1.2e-4, `medium` 1.3e-5, `fine` 1.8e-7,
`ultrafine` 6e-8. The forces stay as accurate as with `/eri`.

**Exchange-correlation** is integrated on a molecular grid: for each atom a Mura-Knowles radial grid times
Lebedev-Laikov angular grids, joined with Becke's partition and his atomic size adjustment. Shells within one
Bragg radius of the nucleus, where the density is nearly spherical, use smaller angular grids (30, 50 and 75 %
of the full degree). Functions are left out of a batch of points they do not reach. For meta-GGAs
τ = ½ Σ |∇φ_i|² is computed from the density matrix. For open shells the functions are evaluated once for both spins, and
Libxc's spin-polarized functionals take both densities, the three products of their gradients and both τ. VV10 depends on the total
density only.

**VV10** is the double sum over the points of a second grid with half as many radial points and half the angular
degree. Its error is in the table below. Pairs of 256-point tiles more than 4 bohr apart are summed in single
precision; for benzene that changes the energy by 1·10⁻¹¹ Eh.

The matrices are reproducible to rounding, not bit for bit: the GPU adds contributions in no fixed order.

## Accuracy

**The same problem in PySCF.** For water in a Gaussian basis, with PySCF's own integrals, grid and density,
all five functionals agree with PySCF 2.15 on the GPU: matrix elements to 3·10⁻¹⁴, energies to 2·10⁻¹³ Eh. The same test has
a density with two unpaired electrons, against UKS
(`engine/dft-matrices/tests/test_gaussian_reference.cpp`, also part of `selftest`).

**The grid**, for water with Slater functions at the starting density; energies in Eh:

| grid | radial × angular points per atom | points for water | PBE: E − E(ultrafine) | r²SCAN: E − E(ultrafine) | ωB97M-V, semilocal part: E − E(fine) | VV10: E − E(fine) |
|---|---|---|---|---|---|---|
| coarse | 50 × 434 | 37,000 | −4.3e-6 | −4.4e-4 | −5.0e-5 | −1.6e-5 |
| small | 75 × 770 | 100,000 | 4.5e-9 | −3.0e-5 | 1.2e-6 | 2.9e-6 |
| medium | 100 × 1202 | 206,000 | −3.2e-9 | −1.4e-6 | 1.5e-8 | 4.2e-7 |
| fine | 150 × 2030 | 522,000 | −6e-10 | 3.0e-7 | | |
| ultrafine | 250 × 3470 | 1,458,000 | | | | |

The angular points are those of the shells outside one Bragg radius.

Self-consistent energies of caffeine (24 atoms), `medium` − `ultrafine`, in Eh: PBE 6.5e-8, PBE0 2.6e-8, B3LYP
1.7e-7, r²SCAN −3.0e-5, ωB97M-V −5.7e-6 (most of it VV10). With another DZP basis an earlier `medium` grid with product
angular grids and 2.6 times the points gave the same to 6e-7 Eh (r²SCAN 5.6e-7, ωB97M-V −4.1e-7, the others 1e-7).

**Heavy atoms**, made-up basis sets and `run --x2c`: self-consistent energies, `medium` − `fine`, in Eh (A100):

| | PBE | r²SCAN | PBE0 | B3LYP | ωB97M-V |
|---|---|---|---|---|---|
| TeH₂ | 2.1e-6 | −4.2e-4 | −1.2e-6 | 2e-7 | 1.4e-5 |
| PbH₄, 1s of ζ = 10000 | 3.0e-5 | 8.3e-3 | −9.4e-6 | −3.1e-6 | −5.6e-5 |
| iodobenzene | −4.0e-6 | −1.2e-4 | 3.8e-6 | −5.7e-6 | 4.9e-6 |

For r²SCAN of heavy atoms take **`heavy`**: 250 × 1202 points per atom, the shells of `ultrafine` with the directions of `medium`. The error
comes from too few shells: the density is nearly spherical near a heavy nucleus, but the functional changes quickly between the
atom's shells. Self-consistent r²SCAN energies minus those of `ultrafine`, in Eh, and seconds of the whole self-consistency cycle on an A100 (Coulomb part on the grid):

| | `medium` | `fine` | `heavy` | seconds: `medium`, `fine`, `heavy`, `ultrafine` |
|---|---|---|---|---|
| TeH₂ | −4.0e-4 | 1.5e-5 | −9.0e-8 | 1.1, 1.7, 1.5, 4.6 |
| PbH₄ | 7.6e-3 | −6.6e-4 | 2.8e-5 | 1.2, 2.2, 1.8, 6.0 |
| iodobenzene | −1.6e-4 | −3.7e-5 | −9.9e-6 | 4.3, 12.9, 9.6, 47.2 |

The 2.8e-5 of PbH₄ is the same with PBE. Free atoms with fixed densities (CPU backend, made-up basis sets, against 1500 shells): from
potassium on, `medium` is off by 1e-4 to 3e-3 Eh for most elements, `heavy` by about 1e-6 and at most 1.2e-5. Europium is an exception, 1e-4 on every grid. Up to argon
`medium` is off by at most 1.4e-4 (fluorine).

Without four-index integrals the Coulomb energy of PBE on `medium` is off by 2.0e-6 (hydrogen iodide) and 5.7e-6 (gold hydride), on `fine` by
1e-7 at most. The error of r²SCAN is mostly that of the heavy atom alone, so it cancels in energy differences and hardly
touches the forces.

r²SCAN is known to need finer grids than the other functionals. The number of points grows with the number of
atoms.

**Self-consistent energies with Slater functions**, against PySCF with every Slater function expanded in 26
Gaussians and with its own grids (water, 17 functions; `tests/check_slater_scf.py` repeats it). Ours are from the
GPU, with the engine's integrals and the `medium` grid:

| functional | ours, Eh | PySCF, Eh | difference |
|---|---|---|---|
| PBE | −76.24631418 | −76.24631358 | −6.0e-7 |
| PBE0 | −76.24827272 | −76.24827218 | −5.4e-7 |
| B3LYP | −76.33403691 | −76.33403629 | −6.2e-7 |
| r²SCAN | −76.29006852 | −76.29005958 | −8.9e-6 |
| ωB97M-V | −76.30124054 | −76.30123995 | −5.9e-7 |

PySCF's grid was 120 × 434 points per atom, and 200 × 974 for r²SCAN. The expansion reproduces the functions to
2·10⁻⁶ (1s) and 1.5·10⁻⁵ (2s, 2p) (rms).

The same comparison for open shells; ours − PySCF, Eh:

| functional | NH₂ (doublet) | O₂ (triplet) | VO (quartet) |
|---|---|---|---|
| PBE | −3.5e-7 | −9.2e-8 | 3.2e-6 |
| PBE0 | −3.2e-7 | −7.9e-8 | 1.8e-6 |
| B3LYP | −3.6e-7 | −1.7e-7 | |
| r²SCAN | 1.4e-6 | −1.4e-5 | |
| ωB97M-V | −5.8e-7 | 5.5e-7 | |

NH₂ and O₂ ran on an A100 with the `medium` grid; VO ran on the CPU backend with the `small` grid and has not been run on a GPU.
Empty cells were not calculated. r²SCAN depends more on the grid than the others: for O₂ the `fine` grid
brings its difference down to −1.8e-6 (CPU backend; PySCF on 300 × 1454 points).

## Speed

Measured on an A100 PCIe 40 GB with the `medium` grid and an earlier DZP basis with as many functions as QE-DZP-V2.

**The whole calculation**, caffeine (260 functions, with the long-range ERIs), seconds for `qe-sto-integrals run`. The
matrices of a self-consistent calculation come on top; it takes about 15 steps:

| | default | `--accuracy geometry-step` |
|---|---|---|
| one-electron matrices | 17.7 | 17.0 |
| 1/r ERIs | 37.8 | 18.2 |
| long-range ERIs | 14.5 | 9.5 |
| total | 70.0 | 44.8 |

**Long-running mode** (`tests/measure_serve.py`), seconds per matrix once caffeine is on the GPU, from sending the
request to reading the reply, and the GPU memory it holds:

| | seconds | GPU memory |
|---|---|---|
| `pbe` | 0.10 | 4.9 GB |
| `pbe0` | 0.10 | 4.9 GB |
| `b3lyp` | 0.10 | 4.9 GB |
| `r2scan` | 0.17 | 4.9 GB |
| `wb97m-v` | 0.29 | 9.6 GB |

J and K take 7 to 12 ms of this; the rest is the grid. An open shell takes 1.5 to 1.8 times as long: caffeine's radical
cation needs 0.17 s with `pbe`, 0.19 s with `pbe0` and `b3lyp`, 0.33 s with `r2scan` and 0.46 s with `wb97m-v`. Bringing the molecule onto the GPU:

| | seconds |
|---|---|
| first matrix (`pbe`), including building the grid | 1.0 |
| another functional with the same integrals | 0.02 to 0.03 |
| `wb97m-v` after another functional (long-range integrals, second grid) | 0.5 |
| everything again for `wb97m-v`, result file in main memory | 1.0 |
| the same, result file only on disk | 3.4 |

Integrals larger than the GPU's memory: 410 functions, 28 GB for each set of integrals (made-up values, for timing only;
measured with an earlier grid that had 2.6 times the points, so the times are upper limits).

| | memory limit | integrals on the GPU | seconds per matrix |
|---|---|---|---|
| `pbe0` | none | 100 % | 0.45 |
| `pbe0` | 20 GB | 66 % | 1.29 |
| `wb97m-v` | none | 69 % | 4.6 |
| `wb97m-v` | 20 GB | 32 % | 6.5 |

The matrices agree to 4e-16 between the two limits. Loading takes 7 to 29 s here.

**One matrix per run**, caffeine, seconds for the matrix alone. Every run adds 3 to 7 s for reading the integrals and
building the grid.

| | `medium`, 1.33 million points | `fine`, 3.37 million |
|---|---|---|
| `pbe` | 0.20 | 0.34 |
| `pbe0` | 0.21 | 0.35 |
| `b3lyp` | 0.21 | 0.36 |
| `r2scan` | 0.28 | 0.52 |
| `wb97m-v` | 0.41 | 1.25 |
