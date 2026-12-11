"""Input parsing and the supported envelope.

``validate(document)`` returns every problem with an input document at once, each with a code, a
message and the fix; ``parse(document)`` returns the molecule ready for the planner, or raises
``InputError`` carrying that list. The rules (docs/input-format.md):

- geometry: ``units`` is required (``angstrom`` | ``bohr``); atoms as a list of
  ``{element, x, y, z}`` (symbol or Z) or an XYZ string; no two atoms closer than
  ``MIN_DISTANCE_BOHR``;
- envelope: Z = 1-20, l <= 3, 0.45 <= zeta <= 50, l + 1 <= n <= min(5, l + 4);
- basis: inline shells per element (every atom of an element gets the same shells), each element of
  the geometry covered, no duplicate shells.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "BOHR_PER_ANGSTROM",
    "ENVELOPE",
    "InputError",
    "Problem",
    "SYMBOLS",
    "parse",
    "validate",
]

#: CODATA 2018: 1 bohr = 0.529177210903 angstrom.
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903

ENVELOPE = {
    "z_min": 1,
    "z_max": 20,
    "l_max": 3,
    "zeta_min": 0.45,
    "zeta_max": 50.0,
    "n_max": 5,
    "n_minus_l_max": 4,
    "max_basis_functions": 1024,
}

#: Nuclei closer than this (bohr) are rejected as a geometry error.
MIN_DISTANCE_BOHR = 0.5

SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br "
    "Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho "
    "Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es "
    "Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
_Z_OF = {s.lower(): z for z, s in enumerate(SYMBOLS, start=1)}
_L_LETTER = "spdfghik"


@dataclass(frozen=True)
class Problem:
    code: str
    message: str
    fix: str

    def to_json(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message, "fix": self.fix}

    def __str__(self) -> str:
        return f"{self.code}: {self.message} Fix: {self.fix}"


class InputError(ValueError):
    def __init__(self, problems: list[Problem]):
        super().__init__("; ".join(str(p) for p in problems))
        self.problems = problems


def _symbol(z: int) -> str:
    return SYMBOLS[z - 1] if 1 <= z <= len(SYMBOLS) else f"Z={z}"


def _element(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        return _Z_OF.get(text.lower())
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    x = float(value)
    return x if math.isfinite(x) else None


@dataclass
class _Parsed:
    atoms: list[tuple[int, tuple[float, float, float]]] = field(default_factory=list)  # bohr
    shells: dict[int, list[tuple[int, int, float]]] = field(default_factory=dict)


def _parse_xyz(text: str, problems: list[Problem]) -> list[tuple[Any, list[Any]]]:
    lines = [ln for ln in text.strip().splitlines()]
    if lines and lines[0].strip().isdigit():
        count = int(lines[0].strip())
        lines = lines[2 : 2 + count]
    out = []
    for i, line in enumerate(ln for ln in lines if ln.strip()):
        parts = line.split()
        try:
            out.append((parts[0], [float(v) for v in parts[1:4]]))
            if len(parts) < 4:
                raise ValueError
        except (ValueError, IndexError):
            problems.append(
                Problem("GEOMETRY_INVALID", f"XYZ line {i + 1} is not 'element x y z': {line.strip()!r}.",
                        "Give one atom per line as 'element x y z'.")
            )
    return out


def _check(document: Any) -> tuple[_Parsed, list[Problem]]:
    problems: list[Problem] = []
    parsed = _Parsed()
    if not isinstance(document, dict):
        return parsed, [Problem("INPUT_INVALID", "The input is not a JSON object.",
                                'Send {"geometry": {...}, "basis": {...}}.')]

    # ---- geometry ----
    geometry = document.get("geometry")
    raw_atoms: list[tuple[Any, list[Any]]] = []
    scale = 1.0
    if not isinstance(geometry, dict):
        problems.append(Problem("GEOMETRY_MISSING", "No 'geometry' object.",
                                'Add "geometry": {"units": "angstrom", "atoms": [...]}.'))
    else:
        units = geometry.get("units")
        if units is None:
            problems.append(Problem("UNITS_MISSING", "geometry.units is missing; there is no default.",
                                    'Set "units" to "angstrom" or "bohr".'))
        elif units not in ("angstrom", "bohr"):
            problems.append(Problem("UNITS_INVALID", f"geometry.units is {units!r}.",
                                    'Set "units" to "angstrom" or "bohr".'))
        else:
            scale = BOHR_PER_ANGSTROM if units == "angstrom" else 1.0
        atoms, xyz = geometry.get("atoms"), geometry.get("xyz")
        if (atoms is None) == (xyz is None):
            problems.append(Problem("GEOMETRY_INVALID", "Give exactly one of geometry.atoms and geometry.xyz.",
                                    'Use "atoms": [{"element": "O", "x": 0, "y": 0, "z": 0}, ...] or an XYZ string.'))
        elif xyz is not None:
            if isinstance(xyz, str):
                raw_atoms = _parse_xyz(xyz, problems)
            else:
                problems.append(Problem("GEOMETRY_INVALID", "geometry.xyz is not a string.", "Pass the XYZ text as a string."))
        elif not isinstance(atoms, list):
            problems.append(Problem("GEOMETRY_INVALID", "geometry.atoms is not a list.", "Pass a list of {element, x, y, z}."))
        else:
            for i, atom in enumerate(atoms):
                if not isinstance(atom, dict):
                    problems.append(Problem("GEOMETRY_INVALID", f"Atom {i} is not an object.", "Use {element, x, y, z}."))
                    continue
                raw_atoms.append((atom.get("element"), [atom.get("x"), atom.get("y"), atom.get("z")]))
        if not raw_atoms and not any(p.code == "GEOMETRY_INVALID" for p in problems) and isinstance(geometry, dict):
            problems.append(Problem("GEOMETRY_EMPTY", "The geometry has no atoms.", "Give at least one atom."))

    for i, (element, xyz_values) in enumerate(raw_atoms):
        z = _element(element)
        coords = [_number(v) for v in xyz_values]
        if z is None:
            problems.append(Problem("ELEMENT_UNKNOWN", f"Atom {i}: element {element!r} is not a symbol or atomic number.",
                                    "Use a symbol such as 'O' or an atomic number such as 8."))
            continue
        if not ENVELOPE["z_min"] <= z <= ENVELOPE["z_max"]:
            problems.append(Problem("ELEMENT_OUT_OF_RANGE",
                                    f"Atom {i}: {_symbol(z)} ({z}) is outside the supported elements H-Ca (Z = 1-20).",
                                    "Only Z = 1-20 is supported."))
            continue
        if any(c is None for c in coords):
            problems.append(Problem("GEOMETRY_INVALID", f"Atom {i}: x, y and z must be finite numbers.",
                                    "Give numeric coordinates."))
            continue
        parsed.atoms.append((z, tuple(c * scale for c in coords)))  # type: ignore[misc,operator]

    for i in range(len(parsed.atoms)):
        for j in range(i):
            d = math.dist(parsed.atoms[i][1], parsed.atoms[j][1])
            if d < MIN_DISTANCE_BOHR:
                problems.append(Problem("ATOMS_TOO_CLOSE",
                                        f"Atoms {j} and {i} are {d:.3f} bohr apart (minimum {MIN_DISTANCE_BOHR} bohr).",
                                        "Check the coordinates and their units."))

    # ---- basis ----
    basis = document.get("basis")
    if not isinstance(basis, dict):
        problems.append(Problem("BASIS_MISSING", "No 'basis' object.",
                                'Add "basis": {"shells": {"O": [{"n": 1, "l": 0, "zeta": 7.66}, ...]}}.'))
        return parsed, problems
    if "name" in basis:
        problems.append(Problem("BASIS_NAME_UNSUPPORTED",
                                f"Named basis sets ({basis['name']!r}) are not built into this engine version.",
                                "Give the shells inline under basis.shells."))
        return parsed, problems
    shells = basis.get("shells")
    if not isinstance(shells, dict) or not shells:
        problems.append(Problem("BASIS_MISSING", "basis.shells is missing or empty.",
                                'Give shells per element: {"O": [{"n": 1, "l": 0, "zeta": 7.66}], ...}.'))
        return parsed, problems
    for key, entries in shells.items():
        z = _element(key)
        if z is None:
            problems.append(Problem("ELEMENT_UNKNOWN", f"basis.shells key {key!r} is not an element.",
                                    "Key shells by symbol or atomic number."))
            continue
        if z in parsed.shells:
            problems.append(Problem("BASIS_DUPLICATE_ELEMENT", f"{_symbol(z)} appears twice in basis.shells.",
                                    "Give each element once."))
            continue
        if not isinstance(entries, list) or not entries:
            problems.append(Problem("BASIS_INVALID", f"{_symbol(z)}: shells must be a non-empty list.",
                                    "Give a list of {n, l, zeta}."))
            continue
        out: list[tuple[int, int, float]] = []
        for k, shell in enumerate(entries):
            where = f"{_symbol(z)} ({z}), shell {k}"
            if not isinstance(shell, dict):
                problems.append(Problem("BASIS_INVALID", f"{where} is not an object.", "Use {n, l, zeta}."))
                continue
            n, l, zeta = shell.get("n"), shell.get("l"), _number(shell.get("zeta"))
            if not (isinstance(n, int) and not isinstance(n, bool)) or not (isinstance(l, int) and not isinstance(l, bool)):
                problems.append(Problem("BASIS_INVALID", f"{where}: n and l must be integers.", "Give integer n and l."))
                continue
            if zeta is None:
                problems.append(Problem("BASIS_INVALID", f"{where}: zeta must be a finite number.", "Give zeta in bohr^-1."))
                continue
            label = f"{n}{_L_LETTER[l] if 0 <= l < len(_L_LETTER) else f'l={l}'}"
            where = f"element {_symbol(z)} ({z}), shell {label}"
            ok = True
            if not 0 <= l <= ENVELOPE["l_max"]:
                problems.append(Problem("L_OUT_OF_RANGE", f"{where}: l = {l}; only l <= 3 (s, p, d, f) is supported.",
                                        "Remove g and higher shells."))
                ok = False
            elif not l + 1 <= n <= min(ENVELOPE["n_max"], l + ENVELOPE["n_minus_l_max"]):
                problems.append(Problem("N_OUT_OF_RANGE",
                                        f"{where}: n = {n}; supported is l + 1 <= n <= min(5, l + 4).",
                                        "Use a principal quantum number in that range."))
                ok = False
            if not ENVELOPE["zeta_min"] <= zeta <= ENVELOPE["zeta_max"]:
                side = "<" if zeta < ENVELOPE["zeta_min"] else ">"
                bound = ENVELOPE["zeta_min"] if side == "<" else ENVELOPE["zeta_max"]
                problems.append(Problem("ZETA_OUT_OF_RANGE", f"{where}, zeta {zeta:g} {side} {bound:g}.",
                                        "Use exponents in 0.45 <= zeta <= 50 (bohr^-1)."))
                ok = False
            if ok:
                if (n, l, zeta) in out:
                    problems.append(Problem("DUPLICATE_SHELL", f"{where}, zeta {zeta:g} appears twice.",
                                            "Remove the duplicate."))
                else:
                    out.append((n, l, zeta))
        parsed.shells[z] = out

    missing = sorted({z for z, _ in parsed.atoms} - set(parsed.shells))
    for z in missing:
        problems.append(Problem("BASIS_MISSING_ELEMENT", f"The basis has no shells for {_symbol(z)} ({z}).",
                                f"Add shells for {_symbol(z)} under basis.shells."))
    if not problems:
        n_functions = sum(sum(2 * l + 1 for _n, l, _z in parsed.shells[z]) for z, _ in parsed.atoms)
        if n_functions > ENVELOPE["max_basis_functions"]:
            problems.append(Problem("TOO_MANY_BASIS_FUNCTIONS",
                                    f"The molecule has {n_functions} basis functions (limit {ENVELOPE['max_basis_functions']}).",
                                    "Use a smaller molecule or basis."))
    return parsed, problems


def validate(document: Any) -> list[Problem]:
    """Every problem with an input document; empty when it can be computed."""
    return _check(document)[1]


def parse(document: Any) -> dict[str, Any]:
    """The planner's ``{geometry, basis_set}`` molecule (bohr), or ``InputError``."""
    parsed, problems = _check(document)
    if problems:
        raise InputError(problems)
    return {
        "geometry": [{"element": z, "x": x, "y": y, "z": zc} for z, (x, y, zc) in parsed.atoms],
        "basis_set": [[{"n": n, "l": l, "zeta": zeta} for n, l, zeta in parsed.shells[z]] for z, _ in parsed.atoms],
    }
