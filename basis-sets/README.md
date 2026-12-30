# Basis sets

| File | What it is |
|---|---|
| `qe-dzp-v2.json` | QE-DZP-V2: an all-electron, uncontracted STO double-zeta-plus-polarization set for H–Rn (Z = 1–86), built from scratch by Quantum Endeavors. **Sc–Rn are temporary.** |

QE-DZP-V2 is provided so the engine and the ERI service can be used without a basis set of your own.
We do not claim it is a particularly good basis set. How it was built, the checks that were run
and its limitations are published through the ERI service's MCP server
(`https://eri.qendeavors.com/mcp`, `get_documentation('basis-set')`, no token needed).
**Scandium to radon are temporary exponents**, there until a better set replaces them. They minimize the nonrelativistic
Hartree–Fock energy of the free atoms (the recipe of C. Roetti and E. Clementi, J. Chem. Phys. 60, 4725 (1974),
doi:10.1063/1.1680973; the numbers are our own), with added p or d functions. They need `--x2c`. Do not trust total energies or
core properties with them. The engine takes at most 64 elements in one input, so send only the elements of your molecule.

Like the rest of the repository, it is licensed under Apache-2.0 (`../LICENSE`).

The JSON's `shells` object is exactly the engine's inline basis format (`docs/input-format.md`):
per element symbol, a list of `{n, l, zeta}` with `zeta` in bohr⁻¹. Pass it as the input's `basis`
(`{"shells": ...}`).
