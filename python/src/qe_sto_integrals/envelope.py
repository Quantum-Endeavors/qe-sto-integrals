"""Input parsing and the supported envelope.

``validate(document)`` returns every problem with an input document at once, each with a code, a
message and the fix; ``parse(document)`` returns the molecule ready for the planner, or raises
``InputError`` carrying that list. The rules (docs/input-format.md):

- geometry: ``units`` is required (``angstrom`` | ``bohr``); atoms as a list of
  ``{element, x, y, z}`` (symbol or Z) or an XYZ string; no two atoms closer than
  ``MIN_DISTANCE_BOHR``;
- envelope: Z = 1-20, l <= 3, 0.45 <= zeta <= 50, l + 1 <= n <= min(5, l + 4), or the wider
  ``HEAVY_ATOM_ENVELOPE``;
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
    "HEAVY_ATOM_ENVELOPE",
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

#: With ``run --x2c``: the range over which the one-electron matrices and the ERIs were checked (docs/accuracy.md).
HEAVY_ATOM_ENVELOPE = {**ENVELOPE, "z_max": 86, "zeta_max": 50000.0, "n_max": 7, "n_minus_l_max": 7}

#: Nuclei closer than this (bohr) are rejected as a geometry error.
MIN_DISTANCE_BOHR = 0.5

#: Size limits checked before any per-atom or per-pair work, so the cost of validating an input is
#: bounded whatever is sent. Every atom has at least one basis function, so N <= 1024 already
#: implies at most 1024 atoms.
MAX_ATOMS = ENVELOPE["max_basis_functions"]
MAX_XYZ_CHARS = 256 * 1024
MAX_BASIS_ELEMENTS = 64  # basis.shells keys (symbols and atomic numbers both count)
MAX_SHELLS_PER_ELEMENT = 64
#: At most this many problems are reported; the last one then says that more were cut.
MAX_PROBLEMS = 50
_SHOW_CHARS = 40  # user values quoted in messages are cut to this length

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


class _Problems(list):
    """A problem list that stops growing at MAX_PROBLEMS (then says so once)."""

    full = False

    def append(self, problem: Problem) -> None:  # type: ignore[override]
        if self.full:
            return
        if len(self) >= MAX_PROBLEMS - 1:
            super().append(Problem("TOO_MANY_PROBLEMS", f"More than {MAX_PROBLEMS - 1} problems; the rest are not listed.",
                                   "Fix the listed problems and send again."))
            self.full = True
            return
        super().append(problem)


def _show(value: Any) -> str:
    """repr() of a user value, cut to a short length for messages."""
    text = repr(value)
    return text if len(text) <= _SHOW_CHARS else text[: _SHOW_CHARS - 3] + "..."


def _is_small_int(text: str) -> bool:
    """ASCII digits only, at most 9 of them (str.isdigit also accepts e.g. superscripts, which int() rejects)."""
    return 0 < len(text) <= 9 and text.isascii() and text.isdigit()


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
        if _is_small_int(text):
            return int(text)
        return _Z_OF.get(text.lower())
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        x = float(value)
    except OverflowError:  # an int too large for a float
        return None
    return x if math.isfinite(x) else None


@dataclass
class _Parsed:
    atoms: list[tuple[int, tuple[float, float, float]]] = field(default_factory=list)  # bohr
    shells: dict[int, list[tuple[int, int, float]]] = field(default_factory=dict)


def _parse_xyz(text: str, problems: list[Problem]) -> list[tuple[Any, list[Any]]]:
    if len(text) > MAX_XYZ_CHARS:
        problems.append(Problem("GEOMETRY_TOO_LARGE", f"geometry.xyz has {len(text)} characters (limit {MAX_XYZ_CHARS}).",
                                f"Send at most {MAX_ATOMS} atoms."))
        return []
    lines = [ln for ln in text.strip().splitlines()]
    if lines and _is_small_int(lines[0].strip()):
        # Standard XYZ: a count, a comment line (may be blank), then exactly that many atom lines.
        # A file whose rows don't match its count is refused rather than silently cut or padded
        # (security review R07): a subset would be computed and charged as a different molecule.
        count = int(lines[0].strip())
        if len(lines) < 2:
            problems.append(Problem("XYZ_COUNT_MISMATCH", f"The XYZ header says {count} atoms but there is no "
                                    "comment line and no atom lines.",
                                    "Give the count, a comment line (may be empty), then one line per atom."))
            return []
        body, rest = lines[2 : 2 + count], [ln for ln in lines[2 + count :] if ln.strip()]
        blank = sum(1 for ln in body if not ln.strip())
        if len(body) - blank != count or blank:
            problems.append(Problem("XYZ_COUNT_MISMATCH",
                                    f"The XYZ header says {count} atoms but {len(body) - blank} atom lines follow it.",
                                    "Make the count on the first line equal the number of atom lines (one atom "
                                    "per line, no blank lines between them)."))
            return []
        if rest:
            several = _is_small_int(rest[0].strip())
            problems.append(Problem("XYZ_MULTIPLE_FRAMES" if several else "XYZ_COUNT_MISMATCH",
                                    "The XYZ text has more than one frame; send one geometry." if several else
                                    f"The XYZ header says {count} atoms but {count + len(rest)} atom lines follow it.",
                                    "Send a single frame whose count equals its number of atom lines."))
            return []
        lines = body
    lines = [ln for ln in lines if ln.strip()]
    if len(lines) > MAX_ATOMS:
        problems.append(Problem("GEOMETRY_TOO_LARGE", f"The geometry has {len(lines)} atoms (limit {MAX_ATOMS}).",
                                "Use a smaller molecule."))
        return []
    out = []
    for i, line in enumerate(lines):
        parts = line.split()
        try:
            out.append((parts[0], [float(v) for v in parts[1:4]]))
            if len(parts) < 4:
                raise ValueError
        except (ValueError, IndexError):
            problems.append(
                Problem("GEOMETRY_INVALID", f"XYZ line {i + 1} is not 'element x y z': {_show(line.strip())}.",
                        "Give one atom per line as 'element x y z'.")
            )
    return out


def _check(document: Any, envelope: dict[str, Any] = ENVELOPE) -> tuple[_Parsed, list[Problem]]:
    problems: list[Problem] = _Problems()
    parsed = _Parsed()
    elements = f"{_symbol(envelope['z_min'])}-{_symbol(envelope['z_max'])}"
    z_range = f"Z = {envelope['z_min']}-{envelope['z_max']}"
    n_range = f"l + 1 <= n <= min({envelope['n_max']}, l + {envelope['n_minus_l_max']})"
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
            problems.append(Problem("UNITS_INVALID", f"geometry.units is {_show(units)}.",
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
        elif len(atoms) > MAX_ATOMS:
            problems.append(Problem("GEOMETRY_TOO_LARGE", f"The geometry has {len(atoms)} atoms (limit {MAX_ATOMS}).",
                                    "Use a smaller molecule."))
        else:
            for i, atom in enumerate(atoms):
                if not isinstance(atom, dict):
                    problems.append(Problem("GEOMETRY_INVALID", f"Atom {i} is not an object.", "Use {element, x, y, z}."))
                    continue
                raw_atoms.append((atom.get("element"), [atom.get("x"), atom.get("y"), atom.get("z")]))
        if not raw_atoms and not any(p.code in ("GEOMETRY_INVALID", "GEOMETRY_TOO_LARGE", "XYZ_COUNT_MISMATCH", "XYZ_MULTIPLE_FRAMES") for p in problems) \
                and isinstance(geometry, dict):
            problems.append(Problem("GEOMETRY_EMPTY", "The geometry has no atoms.", "Give at least one atom."))

    for i, (element, xyz_values) in enumerate(raw_atoms):
        z = _element(element)
        coords = [_number(v) for v in xyz_values]
        if z is None:
            problems.append(Problem("ELEMENT_UNKNOWN", f"Atom {i}: element {_show(element)} is not a symbol or atomic number.",
                                    "Use a symbol such as 'O' or an atomic number such as 8."))
            continue
        if not envelope["z_min"] <= z <= envelope["z_max"]:
            problems.append(Problem("ELEMENT_OUT_OF_RANGE",
                                    f"Atom {i}: {_symbol(z)} ({z}) is outside the supported elements {elements} ({z_range}).",
                                    f"Only {z_range} is supported."))
            continue
        if any(c is None for c in coords):
            problems.append(Problem("GEOMETRY_INVALID", f"Atom {i}: x, y and z must be finite numbers.",
                                    "Give numeric coordinates."))
            continue
        scaled = tuple(c * scale for c in coords)  # type: ignore[operator]
        if not all(math.isfinite(c) for c in scaled):  # finite in angstrom but not in bohr
            problems.append(Problem("GEOMETRY_INVALID", f"Atom {i}: a coordinate is too large.",
                                    "Give coordinates of a real molecule."))
            continue
        parsed.atoms.append((z, scaled))  # type: ignore[arg-type]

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
                                f"Named basis sets ({_show(basis['name'])}) are not built into this engine version.",
                                "Give the shells inline under basis.shells."))
        return parsed, problems
    shells = basis.get("shells")
    if not isinstance(shells, dict) or not shells:
        problems.append(Problem("BASIS_MISSING", "basis.shells is missing or empty.",
                                'Give shells per element: {"O": [{"n": 1, "l": 0, "zeta": 7.66}], ...}.'))
        return parsed, problems
    if len(shells) > MAX_BASIS_ELEMENTS:
        problems.append(Problem("BASIS_TOO_LARGE", f"basis.shells has {len(shells)} entries (limit {MAX_BASIS_ELEMENTS}).",
                                f"Give shells only for the elements {elements}, each once."))
        return parsed, problems
    for key, entries in shells.items():
        z = _element(key)
        if z is None:
            problems.append(Problem("ELEMENT_UNKNOWN", f"basis.shells key {_show(key)} is not an element.",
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
        if len(entries) > MAX_SHELLS_PER_ELEMENT:
            problems.append(Problem("BASIS_TOO_LARGE",
                                    f"{_symbol(z)}: {len(entries)} shells (limit {MAX_SHELLS_PER_ELEMENT} per element).",
                                    "Use a smaller basis."))
            parsed.shells[z] = []
            continue
        out: list[tuple[int, int, float]] = []
        seen: set[tuple[int, int, float]] = set()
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
            if not 0 <= l <= envelope["l_max"]:
                problems.append(Problem("L_OUT_OF_RANGE", f"{where}: l = {l}; only l <= 3 (s, p, d, f) is supported.",
                                        "Remove g and higher shells."))
                ok = False
            elif not l + 1 <= n <= min(envelope["n_max"], l + envelope["n_minus_l_max"]):
                problems.append(Problem("N_OUT_OF_RANGE",
                                        f"{where}: n = {n}; supported is {n_range}.",
                                        "Use a principal quantum number in that range."))
                ok = False
            if not envelope["zeta_min"] <= zeta <= envelope["zeta_max"]:
                side = "<" if zeta < envelope["zeta_min"] else ">"
                bound = envelope["zeta_min"] if side == "<" else envelope["zeta_max"]
                problems.append(Problem("ZETA_OUT_OF_RANGE", f"{where}, zeta {zeta:g} {side} {bound:g}.",
                                        f"Use exponents in {envelope['zeta_min']:g} <= zeta <= {envelope['zeta_max']:g} (bohr^-1)."))
                ok = False
            if ok:
                if (n, l, zeta) in seen:
                    problems.append(Problem("DUPLICATE_SHELL", f"{where}, zeta {zeta:g} appears twice.",
                                            "Remove the duplicate."))
                else:
                    seen.add((n, l, zeta))
                    out.append((n, l, zeta))
        parsed.shells[z] = out

    missing = sorted({z for z, _ in parsed.atoms} - set(parsed.shells))
    for z in missing:
        problems.append(Problem("BASIS_MISSING_ELEMENT", f"The basis has no shells for {_symbol(z)} ({z}).",
                                f"Add shells for {_symbol(z)} under basis.shells."))
    if not problems:
        n_functions = sum(sum(2 * l + 1 for _n, l, _z in parsed.shells[z]) for z, _ in parsed.atoms)
        if n_functions > envelope["max_basis_functions"]:
            problems.append(Problem("TOO_MANY_BASIS_FUNCTIONS",
                                    f"The molecule has {n_functions} basis functions (limit {ENVELOPE['max_basis_functions']}).",
                                    "Use a smaller molecule or basis."))
    return parsed, problems


def validate(document: Any, envelope: dict[str, Any] = ENVELOPE) -> list[Problem]:
    """Every problem with an input document; empty when it can be computed."""
    return list(_check(document, envelope)[1])


def parse(document: Any, envelope: dict[str, Any] = ENVELOPE) -> dict[str, Any]:
    """The planner's ``{geometry, basis_set}`` molecule (bohr), or ``InputError``."""
    parsed, problems = _check(document, envelope)
    if problems:
        raise InputError(list(problems))
    return {
        "geometry": [{"element": z, "x": x, "y": y, "z": zc} for z, (x, y, zc) in parsed.atoms],
        "basis_set": [[{"n": n, "l": l, "zeta": zeta} for n, l, zeta in parsed.shells[z]] for z, _ in parsed.atoms],
    }
