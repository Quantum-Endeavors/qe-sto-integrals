"""The orbital enumeration and the plan document.

Turns a molecule (atoms with positionally aligned Slater-type shells) into the global orbital
enumeration and the *plan document* that `sto-build-core-matrices` and `ft_eri` read
(docs/plan-format.md). No numerical work happens here.

The enumeration is the currency of every file this package writes: atoms in geometry order, then
the atom's shells ascending ``(n, l, zeta)``, then ``m`` from ``-l`` to ``l``.

Pair space: ``M = N(N+1)/2`` pairs indexed by ``pair_index(a, b) = a(a+1)/2 + b`` for ``a >= b``;
a canonical ERI ``(mu nu|lam sig)`` has ``mu >= nu``, ``lam >= sig``, ``P >= Q`` with
``P = pair_index(mu, nu)``, ``Q = pair_index(lam, sig)``, and lives at
``slot_index = P(P+1)/2 + Q``; there are ``T = M(M+1)/2`` of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Json = dict[str, Any]

__all__ = [
    "PACKING",
    "Atom",
    "Json",
    "Molecule",
    "Orbital",
    "Plan",
    "Shell",
    "n_pairs",
    "n_slots",
    "pair_index",
    "plan",
    "slot_index",
]

#: Layout tag recorded in the plan document and the result file.
PACKING = "canonical-8fold-v1"


def pair_index(a: int, b: int) -> int:
    """Compound index of the unordered pair {a, b}: ``max(max+1)/2 + min``."""
    if a < b:
        a, b = b, a
    return a * (a + 1) // 2 + b


def n_pairs(n_basis_functions: int) -> int:
    """``M``, the number of basis-function pairs."""
    return n_basis_functions * (n_basis_functions + 1) // 2


def n_slots(n_basis_functions: int) -> int:
    """``T``, the number of 8-fold-unique ERIs (the length of ``/eri``)."""
    m = n_pairs(n_basis_functions)
    return m * (m + 1) // 2


def slot_index(mu: int, nu: int, lam: int, sig: int) -> int:
    """Position of ``(mu nu|lam sig)`` in ``/eri``, reduced under the 8-fold symmetry."""
    return pair_index(pair_index(mu, nu), pair_index(lam, sig))


@dataclass(frozen=True, slots=True)
class Shell:
    """One ``(n, l, zeta)`` shell; its ``2l + 1`` substates are implicit."""

    n: int
    l: int  # noqa: E741
    zeta: float

    def __post_init__(self) -> None:
        if self.n < 1 or self.l < 0 or not self.zeta > 0:
            raise ValueError(f"invalid shell (n={self.n}, l={self.l}, zeta={self.zeta})")

    @classmethod
    def from_json(cls, obj: Json) -> Shell:
        return cls(n=int(obj["n"]), l=int(obj["l"]), zeta=float(obj["zeta"]))

    @property
    def sort_key(self) -> tuple[int, int, float]:
        return (self.n, self.l, self.zeta)


@dataclass(frozen=True, slots=True)
class Atom:
    """A nucleus; ``center_id`` is its position in the input geometry. Coordinates in bohr."""

    center_id: int
    element: int
    coordinates: tuple[float, float, float]
    shells: tuple[Shell, ...]

    def to_json(self) -> Json:
        return {"center_id": self.center_id, "element": self.element, "coordinates": list(self.coordinates)}


@dataclass(frozen=True, slots=True)
class Orbital:
    """One basis function: a shell resolved to a single ``m``."""

    orbital_index: int
    center_id: int
    n: int
    l: int  # noqa: E741
    m: int
    zeta: float

    def to_json(self) -> Json:
        return {
            "orbital_index": self.orbital_index,
            "center_id": self.center_id,
            "n": self.n,
            "l": self.l,
            "m": self.m,
            "zeta": self.zeta,
        }


@dataclass(frozen=True, slots=True)
class Plan:
    atoms: tuple[Atom, ...]
    orbitals: tuple[Orbital, ...]

    @property
    def n_basis_functions(self) -> int:
        return len(self.orbitals)

    @property
    def n_pairs(self) -> int:
        return n_pairs(self.n_basis_functions)

    @property
    def n_slots(self) -> int:
        return n_slots(self.n_basis_functions)

    def document(self, options: Json | None = None) -> Json:
        """The plan document (docs/plan-format.md); ``options`` becomes its ``"options"``."""
        doc: Json = {
            "n_basis_functions": self.n_basis_functions,
            "n_pairs": self.n_pairs,
            "n_slots": self.n_slots,
            "packing": PACKING,
            "centers": [a.to_json() for a in self.atoms],
            "orbitals": [o.to_json() for o in self.orbitals],
        }
        if options is not None:
            doc["options"] = dict(options)
        return doc


@dataclass(frozen=True, slots=True)
class Molecule:
    atoms: tuple[Atom, ...]

    @classmethod
    def from_json(cls, obj: Json) -> Molecule:
        """``{"geometry": [{element, x, y, z}], "basis_set": [[{n, l, zeta}], ...]}``, aligned
        by position, coordinates in bohr."""
        geometry, basis_set = obj["geometry"], obj["basis_set"]
        if len(geometry) != len(basis_set):
            raise ValueError(
                f"geometry has {len(geometry)} atoms but basis_set has {len(basis_set)} entries; "
                "they must be positionally aligned"
            )
        return cls(
            tuple(
                Atom(
                    center_id=i,
                    element=int(atom["element"]),
                    coordinates=(float(atom["x"]), float(atom["y"]), float(atom["z"])),
                    shells=tuple(map(Shell.from_json, shells)),
                )
                for i, (atom, shells) in enumerate(zip(geometry, basis_set, strict=True))
            )
        )

    def orbitals(self) -> list[Orbital]:
        out: list[Orbital] = []
        for atom in self.atoms:
            for shell in sorted(atom.shells, key=lambda s: s.sort_key):
                for m in range(-shell.l, shell.l + 1):
                    out.append(Orbital(len(out), atom.center_id, shell.n, shell.l, m, shell.zeta))
        return out

    def plan(self) -> Plan:
        return Plan(atoms=self.atoms, orbitals=tuple(self.orbitals()))


def plan(molecule: Json) -> Plan:
    """Plan a ``{geometry, basis_set}`` molecule (coordinates in bohr)."""
    return Molecule.from_json(molecule).plan()
