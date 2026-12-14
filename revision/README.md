# IJQC revision runs

Inputs, scripts and results for the response to the IJQC reviewers.

| file | what |
|---|---|
| `inputs/eo_dzp_eq.json` | ethylene oxide, ADF DZP (65 functions), HF/cc-pVTZ geometry (NIST CCCBDB) |
| `inputs/eo_dzp_stretched.json` | the same with r(C–O) stretched from 1.398 Å to 1.600 Å (O moved along z) |
| `inputs/table1_zeta1.json` | the paper's Table 1 functions: 1s, 2s, 2p, 3d with ζ = 1 at x = 0, 1, 2, 3 bohr |
| `gpu_job.sh` | the whole GPU run (build, selftest, runs, RHF, gto-eri-gpu checks, convergence sweep) |
| `onstart.sh` | Vast.ai on-start script: clones this branch with `GH_TOKEN` and starts `gpu_job.sh` |
| `sweep.py` | convergence in lmax, K, momentum and radial grids, tail (reviewer 1 Q5) |
| `sample4c.py` | per-class sample of four-centre ERIs against gto-eri-gpu |
| `table1_complex.py` | converts the engine's real-harmonic Table 1 integrals to the paper's complex convention (Eq. 7) |
| `common.py` | engine runs with chosen options, RHF from a result file, error statistics |
| `results/<run>/` | outputs, `status.log` is the progress |

## Reproducing Table 1

The engine works with real spherical harmonics. Table 1 is in complex
harmonics, `Y_l^m = (S_l|m| + i sgn(m) S_l,-|m|)/sqrt(2)` with no
Condon-Shortley factor (Eq. 7 of the paper), with orbitals 1 and 3 conjugated.
`table1_complex.py` applies this change of basis to the ten rows and compares
them with the Fortran reference:

```
qe-sto-integrals run revision/inputs/table1_zeta1.json -o table1_zeta1.h5
python revision/table1_complex.py table1_zeta1.h5 --check-conventions
```

It prints the table (largest difference 3.6e-11, imaginary parts below 1e-17)
and writes `table1_zeta1_complex.json`. `--check-conventions` also shows the
other three choices: adding the Condon-Shortley factor changes nothing,
because m = +1 functions occur in pairs; dropping the conjugation gives errors
of 1.7e-1. The committed result is `results/run2/table1_zeta1.h5`.
