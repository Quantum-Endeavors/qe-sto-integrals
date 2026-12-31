# Input format

```json
{
  "geometry": {
    "units": "angstrom",
    "atoms": [
      {"element": "O", "x": 0.0, "y": 0.0,    "z": 0.117},
      {"element": "H", "x": 0.0, "y": 0.757,  "z": -0.467},
      {"element": 1,   "x": 0.0, "y": -0.757, "z": -0.467}
    ]
  },
  "basis": {
    "shells": {
      "O": [{"n": 1, "l": 0, "zeta": 7.66}, {"n": 2, "l": 0, "zeta": 2.25}, {"n": 2, "l": 1, "zeta": 2.21}],
      "H": [{"n": 1, "l": 0, "zeta": 1.24}]
    }
  }
}
```

- `geometry.units` is required (`angstrom` | `bohr`); there is no default.
- Atoms are a list of `{element, x, y, z}` (symbol or atomic number), **or** `"xyz": "<XYZ text>"`
  (with or without the count and comment lines). With a count line, a comment line (may be empty)
  must follow and then exactly that many atom lines: a file with more or fewer rows than its count,
  or more than one frame, is refused (`XYZ_COUNT_MISMATCH`, `XYZ_MULTIPLE_FRAMES`).
- `basis.shells` gives each element's shells; every atom of an element gets the same shells. Each
  shell stands for its `2l+1` functions.

## The supported envelope

| | supported |
|---|---|
| elements | Z = 1–20 (H–Ca) |
| angular momentum | l ≤ 3 (s, p, d, f) |
| principal quantum number | l + 1 ≤ n ≤ min(5, l + 4) |
| exponents | 0.45 ≤ ζ ≤ 50 bohr⁻¹ |
| size | N ≤ 1024 basis functions |

`run --x2c` accepts more: Z = 1–86 (H–Rn), n ≤ 7 and
ζ ≤ 50000 (`methods/scalar-x2c.md`).

Inside the envelope every integral class has been measured against independent references
(`accuracy.md`). Anything outside is rejected before any computation, with every problem listed:

```json
{"ok": false, "problems": [
  {"code": "ZETA_OUT_OF_RANGE", "message": "element K (19), shell 4s, zeta 0.38 < 0.45.",
   "fix": "Use exponents in 0.45 <= zeta <= 50 (bohr^-1)."}]}
```

Codes: `INPUT_INVALID`, `GEOMETRY_MISSING`, `GEOMETRY_INVALID`, `GEOMETRY_EMPTY`, `UNITS_MISSING`,
`UNITS_INVALID`, `ELEMENT_UNKNOWN`, `ELEMENT_OUT_OF_RANGE`, `ATOMS_TOO_CLOSE` (< 0.5 bohr),
`BASIS_MISSING`, `BASIS_NAME_UNSUPPORTED`, `BASIS_INVALID`, `BASIS_DUPLICATE_ELEMENT`,
`BASIS_MISSING_ELEMENT`, `L_OUT_OF_RANGE`, `N_OUT_OF_RANGE`, `ZETA_OUT_OF_RANGE`,
`DUPLICATE_SHELL`, `TOO_MANY_BASIS_FUNCTIONS`, `GEOMETRY_TOO_LARGE`, `BASIS_TOO_LARGE`,
`TOO_MANY_PROBLEMS`, `XYZ_COUNT_MISMATCH`, `XYZ_MULTIPLE_FRAMES`.

**Size limits**, checked before anything else so that validating an input stays cheap: at most
1024 atoms (every atom has at least one basis function), an XYZ string of at most 256 KiB, at most
64 `basis.shells` entries and 64 shells per element (unused elements included). At most 50 problems
are listed; the last then says that more were cut. Values quoted in messages are cut to 40
characters.

`qe-sto-integrals check input.json` runs only this validation and prints N, the result size and
the options that would be used.
