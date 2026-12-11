# qe-sto-integrals (Python driver)

The command `qe-sto-integrals` around the GPU engine: input validation, the automatic options,
the orbital enumeration and the result file. See the repository README and `docs/`.

```sh
pip install ./python
qe-sto-integrals check input.json
qe-sto-integrals run input.json -o result.h5
qe-sto-integrals validate result.h5
python -m pytest python/tests      # no GPU needed (a stand-in engine)
```
