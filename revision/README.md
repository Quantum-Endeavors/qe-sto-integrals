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
| `common.py` | engine runs with chosen options, RHF from a result file, error statistics |
| `results/<run>/` | outputs, `status.log` is the progress |
