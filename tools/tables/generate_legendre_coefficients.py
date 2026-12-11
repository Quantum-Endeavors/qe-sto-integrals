#!/usr/bin/env python3
"""Generate N-normalized Legendre-product coefficients for a chosen Lmax.

For each non-negative magnetic order mu and degrees ell, ell' >= mu, first
consider the raw finite expansion

    P_ell^mu(u) P_ell'^mu(u)
        = sum_{n=0}^{ell+ell'} a_raw[mu,n,ell,ell'] P_n(u),

where P_ell^mu is the unnormalised associated Legendre polynomial with the
Condon--Shortley phase.  The raw coefficients are generated with exact
rational polynomial arithmetic:

    P_ell^mu(u) P_ell'^mu(u)
      = (1-u^2)^mu (d^mu P_ell/du^mu) (d^mu P_ell'/du^mu),

because the two factors (-1)^mu cancel.

The archive stores coefficients with only the two spherical-harmonic
normalizations fused in:

    a[mu,n,ell,ell']
      = N_{ell,mu} N_{ell',mu} a_raw[mu,n,ell,ell'],

where

    N_{ell,mu}
      = sqrt((2*ell+1)/(4*pi) * (ell-mu)!/(ell+mu)!).

The N_{ell,mu} values are evaluated in float64 by the stable recurrence

    N_{ell,0} = sqrt((2*ell+1)/(4*pi)),

    N_{ell,mu}
      = N_{ell,mu-1}
        / sqrt((ell-mu+1)*(ell+mu)).

Thus the stored coefficients satisfy

    N_{ell,mu} N_{ell',mu} P_ell^mu(u) P_ell'^mu(u)
      = sum_n a[mu,n,ell,ell'] P_n(u),

and the Fourier angular coupling is assembled as

    T^m_{ell,ell'}(x)
      = 4*pi * sum_n a[mu,n,ell,ell'] i^n j_n(x),

where mu = |m|.

Important convention
--------------------
The stored a-coefficients include

    N_{ell,mu} N_{ell',mu},

but do NOT include

    4*pi,
    i^n,
    j_n(kD).

Archive layout (HDF5, format version 2)
---------------------------------------
For each mu, let d_mu = Lmax - mu + 1.  Its coefficient block has logical
shape

    (2*Lmax + 1, d_mu, d_mu),

ordered as

    [n, ell-mu, ell'-mu].

All mu-blocks are concatenated into the one-dimensional float64 dataset
``coefficients/values``.  ``coefficients/mu_offsets`` (int64) locates each
block:

    begin = mu_offsets[mu]
    end   = mu_offsets[mu + 1]
    block = values[begin:end].reshape(2*Lmax+1, d_mu, d_mu)

Forbidden entries are stored as exact float64 zeros.  A coefficient can be
nonzero only when

    |ell-ell'| <= n <= ell+ell',
    ell+ell'+n is even,
    mu <= min(ell, ell').

The HDF5 hierarchy:

    /                       attrs: format_name, format_version,
    |                       generator_version, lmax, nmax, build_complete
    ├── coefficients/
    |   ├── values          float64, contiguous, uncompressed
    |   ├── mu_offsets      int64
    |   └── mu_dimensions   int32
    └── metadata            attrs: convention markers
                            (harmonic_normalizations_are_fused = 1,
                            four_pi_is_fused = 0,
                            condon_shortley_phase = 1) and the validation
                            summary (t_zero_max_error,
                            reconstruction_max_relative_error,
                            float64_sha256, n_values, nonzero_values,
                            maximum_abs_value, numpy_version)

The table is small, so every dataset is contiguous and unfiltered. The
generator writes a temporary file with build_complete = 0, validates, sets
build_complete = 1, and atomically renames it into place; readers must
reject any file whose build_complete is not 1.

Format version 2 is the HDF5 container (version 1 was the retired NPZ
container of the same fused-normalization values).

Example
-------
    python generate_legendre_coefficients.py 22 \
        --output legendre_coefficients_L22.h5 \
        --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np


FORMAT_NAME = "fourier_sto_legendre_product_coefficients"
FORMAT_VERSION = 2
GENERATOR_VERSION = 3

HDF5_SUFFIXES = (".h5", ".hdf5")


Polynomial = list[Fraction]


@dataclass(frozen=True, slots=True)
class GenerationSummary:
    """Summary of one generated coefficient archive."""

    lmax: int
    nmax: int
    n_values: int
    nonzero_values: int
    maximum_abs_value: float
    t_zero_max_error: float
    reconstruction_max_error: float
    float64_sha256: str


def _trim(poly: Polynomial) -> Polynomial:
    """Remove trailing exact zeros while retaining at least one coefficient."""

    while len(poly) > 1 and poly[-1] == 0:
        poly.pop()
    return poly


def _poly_add(left: Polynomial, right: Polynomial) -> Polynomial:
    """Add two monomial-basis polynomials exactly."""

    result = [Fraction(0)] * max(len(left), len(right))
    for index, value in enumerate(left):
        result[index] += value
    for index, value in enumerate(right):
        result[index] += value
    return _trim(result)


def _poly_scale_shift(
    poly: Polynomial,
    scale: Fraction,
    shift: int = 0,
) -> Polynomial:
    """Return scale * u**shift * poly(u)."""

    return [Fraction(0)] * shift + [scale * value for value in poly]


def _poly_multiply(left: Polynomial, right: Polynomial) -> Polynomial:
    """Multiply two monomial-basis polynomials exactly."""

    result = [Fraction(0)] * (len(left) + len(right) - 1)
    for i, left_value in enumerate(left):
        if left_value == 0:
            continue
        for j, right_value in enumerate(right):
            if right_value != 0:
                result[i + j] += left_value * right_value
    return _trim(result)


def _poly_derivative(poly: Polynomial, order: int) -> Polynomial:
    """Differentiate a monomial-basis polynomial exactly."""

    result = poly.copy()
    for _ in range(order):
        if len(result) <= 1:
            return [Fraction(0)]
        result = [
            Fraction(power) * result[power]
            for power in range(1, len(result))
        ]
    return _trim(result)


def _legendre_polynomials(max_degree: int) -> list[Polynomial]:
    """Build P_0, ..., P_max_degree exactly in the monomial basis."""

    if max_degree < 0:
        raise ValueError("max_degree must be non-negative")

    polynomials: list[Polynomial] = [[Fraction(1)]]
    if max_degree == 0:
        return polynomials

    polynomials.append([Fraction(0), Fraction(1)])

    for degree in range(1, max_degree):
        # P_{degree+1}(u)
        #   = ((2*degree+1) u P_degree(u)
        #      - degree P_{degree-1}(u)) / (degree+1).
        first = _poly_scale_shift(
            polynomials[degree],
            Fraction(2 * degree + 1, degree + 1),
            shift=1,
        )
        second = [
            -Fraction(degree, degree + 1) * value
            for value in polynomials[degree - 1]
        ]
        polynomials.append(_poly_add(first, second))

    return polynomials


def _one_minus_u_squared_power(mu: int) -> Polynomial:
    """Return the exact polynomial (1-u^2)^mu."""

    result = [Fraction(0)] * (2 * mu + 1)
    for power in range(mu + 1):
        result[2 * power] = Fraction(
            (-1) ** power * math.comb(mu, power)
        )
    return _trim(result)


def _decompose_in_legendre_basis(
    polynomial: Polynomial,
    legendre: Sequence[Polynomial],
    maximum_degree: int,
) -> list[Fraction]:
    """Decompose a polynomial exactly in the triangular Legendre basis.

    Since P_n has degree n with a nonzero leading coefficient, descending
    elimination determines each Legendre coefficient without solving a dense
    linear system.
    """

    residual = polynomial.copy()
    residual.extend(
        [Fraction(0)] * (maximum_degree + 1 - len(residual))
    )
    coefficients = [Fraction(0)] * (maximum_degree + 1)

    for degree in range(maximum_degree, -1, -1):
        leading = residual[degree]
        if leading == 0:
            continue

        coefficient = leading / legendre[degree][degree]
        coefficients[degree] = coefficient

        for power, value in enumerate(legendre[degree]):
            residual[power] -= coefficient * value

    if any(value != 0 for value in residual):
        raise ArithmeticError("exact Legendre decomposition left a residual")

    return coefficients


def _harmonic_normalizations(lmax: int) -> np.ndarray:
    """Return N[ell,mu] using a stable recurrence in mu.

    The recurrence avoids subtracting two large lgamma values and then
    exponentiating their difference.
    """

    result = np.zeros((lmax + 1, lmax + 1), dtype=np.float64)

    for ell in range(lmax + 1):
        result[ell, 0] = math.sqrt(
            (2 * ell + 1) / (4.0 * math.pi)
        )

        for mu in range(1, ell + 1):
            result[ell, mu] = (
                result[ell, mu - 1]
                / math.sqrt((ell - mu + 1) * (ell + mu))
            )

    return result


def _allowed(mu: int, n: int, ell: int, ell_prime: int) -> bool:
    """Return whether the triangle, parity, and order rules permit a value."""

    return (
        mu <= min(ell, ell_prime)
        and abs(ell - ell_prime) <= n <= ell + ell_prime
        and (ell + ell_prime + n) % 2 == 0
    )


def generate_coefficients(
    lmax: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate N-normalized coefficients from exact raw products.

    Returns
    -------
    a_values
        Concatenated float64 mu-blocks containing
        N_{ell,mu}*N_{ell',mu}*a_raw[mu,n,ell,ell'].
    mu_offsets
        int64 offsets of length Lmax+2.
    mu_dimensions
        d_mu = Lmax-mu+1 for every mu.
    harmonic_normalizations
        Internal recurrence-generated N_{ell,mu} values used for generation
        and validation.  They are not written to the archive.
    """

    if lmax < 0:
        raise ValueError("lmax must be non-negative")

    nmax = 2 * lmax
    legendre = _legendre_polynomials(nmax)
    normalizations = _harmonic_normalizations(lmax)

    blocks: list[np.ndarray] = []
    offsets = [0]
    dimensions = np.empty(lmax + 1, dtype=np.int32)

    for mu in range(lmax + 1):
        dimension = lmax - mu + 1
        dimensions[mu] = dimension

        block = np.zeros(
            (nmax + 1, dimension, dimension),
            dtype=np.float64,
        )

        derivatives = [
            _poly_derivative(legendre[ell], mu)
            for ell in range(mu, lmax + 1)
        ]
        order_factor = _one_minus_u_squared_power(mu)

        norms = normalizations[mu:, mu]
        normalization_scales = norms[:, None] * norms[None, :]

        for local_ell, ell in enumerate(range(mu, lmax + 1)):
            for local_ell_prime, ell_prime in enumerate(
                range(ell, lmax + 1),
                start=local_ell,
            ):
                product = _poly_multiply(
                    order_factor,
                    _poly_multiply(
                        derivatives[local_ell],
                        derivatives[local_ell_prime],
                    ),
                )

                exact = _decompose_in_legendre_basis(
                    product,
                    legendre,
                    ell + ell_prime,
                )

                scale = float(
                    normalization_scales[
                        local_ell,
                        local_ell_prime,
                    ]
                )

                for n, value in enumerate(exact):
                    if value == 0:
                        continue
                    if not _allowed(mu, n, ell, ell_prime):
                        raise ArithmeticError(
                            "a nonzero exact coefficient violates a "
                            f"selection rule: mu={mu}, n={n}, "
                            f"ell={ell}, ell'={ell_prime}"
                        )

                    normalized = float(value) * scale
                    block[n, local_ell, local_ell_prime] = normalized
                    block[n, local_ell_prime, local_ell] = normalized

        flat = np.ascontiguousarray(block.reshape(-1))
        blocks.append(flat)
        offsets.append(offsets[-1] + flat.size)

    a_values = (
        np.concatenate(blocks)
        if blocks
        else np.empty(0, dtype=np.float64)
    )

    return (
        a_values,
        np.asarray(offsets, dtype=np.int64),
        dimensions,
        normalizations,
    )


def coefficient_block(
    a_values: np.ndarray,
    mu_offsets: np.ndarray,
    lmax: int,
    mu: int,
) -> np.ndarray:
    """Return the logical (n,ell-mu,ell'-mu) block for one mu."""

    if not 0 <= mu <= lmax:
        raise IndexError("mu is outside [0,Lmax]")

    dimension = lmax - mu + 1
    begin = int(mu_offsets[mu])
    end = int(mu_offsets[mu + 1])

    expected_size = (2 * lmax + 1) * dimension * dimension
    if end - begin != expected_size:
        raise ValueError(
            "mu block has the wrong size: "
            f"mu={mu}, expected={expected_size}, actual={end - begin}"
        )

    return a_values[begin:end].reshape(
        2 * lmax + 1,
        dimension,
        dimension,
    )


def _ordinary_legendre_values(
    maximum_degree: int,
    points: np.ndarray,
) -> np.ndarray:
    """Evaluate ordinary Legendre polynomials by recurrence."""

    result = np.empty(
        (maximum_degree + 1, points.size),
        dtype=np.float64,
    )
    result[0] = 1.0

    if maximum_degree == 0:
        return result

    result[1] = points
    for degree in range(1, maximum_degree):
        result[degree + 1] = (
            (2 * degree + 1) * points * result[degree]
            - degree * result[degree - 1]
        ) / (degree + 1)

    return result


def _associated_legendre_values(
    lmax: int,
    mu: int,
    points: np.ndarray,
) -> np.ndarray:
    """Evaluate P_ell^mu for ell=mu,...,Lmax by recurrence."""

    dimension = lmax - mu + 1
    result = np.empty((dimension, points.size), dtype=np.float64)

    diagonal = np.ones(points.size, dtype=np.float64)
    root = np.sqrt(np.maximum(0.0, 1.0 - points * points))

    for order in range(1, mu + 1):
        diagonal *= -(2 * order - 1) * root

    result[0] = diagonal

    if dimension == 1:
        return result

    result[1] = (2 * mu + 1) * points * result[0]

    for ell in range(mu + 2, lmax + 1):
        local = ell - mu
        result[local] = (
            (2 * ell - 1) * points * result[local - 1]
            - (ell + mu - 1) * result[local - 2]
        ) / (ell - mu)

    return result


def validate_coefficients(
    a_values: np.ndarray,
    mu_offsets: np.ndarray,
    lmax: int,
    normalizations: np.ndarray,
) -> tuple[float, float]:
    """Run low-order, reconstruction, and T(0)=I validations."""

    # Low-order N-normalized identities.
    #
    # For ell=ell'=1, mu=0:
    #   N_10^2 P_1(u)^2
    #     = 1/(4*pi)*P_0(u) + 1/(2*pi)*P_2(u).
    #
    # For ell=ell'=1, mu=1:
    #   N_11^2 P_1^1(u)^2
    #     = 1/(4*pi)*P_0(u) - 1/(4*pi)*P_2(u).
    if lmax >= 1:
        mu0 = coefficient_block(
            a_values,
            mu_offsets,
            lmax,
            0,
        )
        if not math.isclose(
            mu0[0, 1, 1],
            1.0 / (4.0 * math.pi),
            rel_tol=0.0,
            abs_tol=2e-15,
        ):
            raise AssertionError("a^0_{0,1,1} != 1/(4*pi)")
        if not math.isclose(
            mu0[2, 1, 1],
            1.0 / (2.0 * math.pi),
            rel_tol=0.0,
            abs_tol=2e-15,
        ):
            raise AssertionError("a^0_{2,1,1} != 1/(2*pi)")

        mu1 = coefficient_block(
            a_values,
            mu_offsets,
            lmax,
            1,
        )
        if not math.isclose(
            mu1[0, 0, 0],
            1.0 / (4.0 * math.pi),
            rel_tol=0.0,
            abs_tol=2e-15,
        ):
            raise AssertionError("a^1_{0,1,1} != 1/(4*pi)")
        if not math.isclose(
            mu1[2, 0, 0],
            -1.0 / (4.0 * math.pi),
            rel_tol=0.0,
            abs_tol=2e-15,
        ):
            raise AssertionError("a^1_{2,1,1} != -1/(4*pi)")

    # At x=0, j_0(0)=1 and j_{n>0}(0)=0.  Since only N*N is
    # fused into the coefficients,
    #
    #   T^m(0) = 4*pi*a[mu,0,:,:] = I.
    t_zero_error = 0.0
    for mu in range(lmax + 1):
        block = coefficient_block(
            a_values,
            mu_offsets,
            lmax,
            mu,
        )
        error = np.max(
            np.abs(
                4.0 * math.pi * block[0]
                - np.eye(block.shape[1])
            )
        )
        t_zero_error = max(t_zero_error, float(error))

    # Reconstruct normalized products at deterministic off-grid points.
    points = np.array(
        [
            -0.973,
            -0.811,
            -0.617,
            -0.331,
            -0.079,
            0.143,
            0.427,
            0.701,
            0.919,
        ],
        dtype=np.float64,
    )
    ordinary = _ordinary_legendre_values(2 * lmax, points)

    reconstruction_error = 0.0
    for mu in range(lmax + 1):
        block = coefficient_block(
            a_values,
            mu_offsets,
            lmax,
            mu,
        )
        associated = _associated_legendre_values(lmax, mu, points)

        reconstructed = np.einsum(
            "nab,nt->abt",
            block,
            ordinary,
            optimize=True,
        )

        norms = normalizations[mu:, mu]
        normalization_scales = norms[:, None] * norms[None, :]
        reference = (
            normalization_scales[:, :, None]
            * associated[:, None, :]
            * associated[None, :, :]
        )

        error = np.max(np.abs(reconstructed - reference))
        scale = max(1.0, float(np.max(np.abs(reference))))
        reconstruction_error = max(
            reconstruction_error,
            float(error) / scale,
        )

    if t_zero_error > 5e-13:
        raise AssertionError(
            f"T(0)=I validation failed: {t_zero_error:.3e}"
        )
    if reconstruction_error > 5e-13:
        raise AssertionError(
            "N-normalized Legendre reconstruction validation failed: "
            f"{reconstruction_error:.3e}"
        )

    return t_zero_error, reconstruction_error


def _ascii_attr(text: str) -> np.bytes_:
    """Fixed-length ASCII attribute payload (C-readable)."""

    return np.bytes_(text.encode("ascii"))


def write_archive(
    output_path: str | os.PathLike[str],
    lmax: int,
    *,
    overwrite: bool = False,
) -> GenerationSummary:
    """Generate, validate, and atomically write one HDF5 coefficient file."""

    output = Path(output_path).expanduser().resolve()
    if output.suffix.lower() not in HDF5_SUFFIXES:
        raise ValueError(
            f"output must end in {' or '.join(HDF5_SUFFIXES)}; got {output.name!r}"
        )
    if output.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    (
        a_values,
        mu_offsets,
        mu_dimensions,
        normalizations,
    ) = generate_coefficients(lmax)

    t_zero_error, reconstruction_error = validate_coefficients(
        a_values,
        mu_offsets,
        lmax,
        normalizations,
    )

    value_hash = hashlib.sha256(
        np.ascontiguousarray(a_values).view(np.uint8)
    ).hexdigest()

    summary = GenerationSummary(
        lmax=lmax,
        nmax=2 * lmax,
        n_values=int(a_values.size),
        nonzero_values=int(np.count_nonzero(a_values)),
        maximum_abs_value=float(
            np.max(np.abs(a_values))
            if a_values.size
            else 0.0
        ),
        t_zero_max_error=t_zero_error,
        reconstruction_max_error=reconstruction_error,
        float64_sha256=value_hash,
    )

    temporary = output.with_name(
        f".{output.name}.tmp-{os.getpid()}"
    )
    try:
        with h5py.File(temporary, "w") as handle:
            handle.attrs["format_name"] = _ascii_attr(FORMAT_NAME)
            handle.attrs["format_version"] = np.int32(FORMAT_VERSION)
            handle.attrs["generator_version"] = np.int32(GENERATOR_VERSION)
            handle.attrs["lmax"] = np.int32(lmax)
            handle.attrs["nmax"] = np.int32(2 * lmax)
            handle.attrs["build_complete"] = np.int8(0)

            # Small table: contiguous, uncompressed, exact fixed-width dtypes.
            handle.create_dataset(
                "coefficients/values",
                data=np.ascontiguousarray(a_values, dtype="<f8"),
                track_times=False,
            )
            handle.create_dataset(
                "coefficients/mu_offsets",
                data=np.ascontiguousarray(mu_offsets, dtype="<i8"),
                track_times=False,
            )
            handle.create_dataset(
                "coefficients/mu_dimensions",
                data=np.ascontiguousarray(mu_dimensions, dtype="<i4"),
                track_times=False,
            )

            metadata = handle.create_group("metadata")
            # Convention markers the C++ reader enforces: normalizations are
            # fused into the values; the outside 4*pi is NOT.
            metadata.attrs["harmonic_normalizations_are_fused"] = np.int8(1)
            metadata.attrs["four_pi_is_fused"] = np.int8(0)
            metadata.attrs["condon_shortley_phase"] = np.int8(1)
            # Validation summary.
            metadata.attrs["t_zero_max_error"] = np.float64(t_zero_error)
            metadata.attrs["reconstruction_max_relative_error"] = np.float64(
                reconstruction_error
            )
            metadata.attrs["float64_sha256"] = _ascii_attr(value_hash)
            metadata.attrs["n_values"] = np.int64(summary.n_values)
            metadata.attrs["nonzero_values"] = np.int64(summary.nonzero_values)
            metadata.attrs["maximum_abs_value"] = np.float64(
                summary.maximum_abs_value
            )
            metadata.attrs["numpy_version"] = _ascii_attr(np.__version__)

            handle.flush()
            handle.attrs["build_complete"] = np.int8(1)
            handle.flush()
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()

    return summary


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lmax",
        type=int,
        help="maximum retained angular degree",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help=(
            "output HDF5 path; default is "
            "legendre_coefficients_L<Lmax>.h5"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _build_cli().parse_args(argv)

    if arguments.lmax < 0:
        raise SystemExit("lmax must be non-negative")

    output = (
        arguments.output
        if arguments.output is not None
        else Path(
            f"legendre_coefficients_L{arguments.lmax}.h5"
        )
    )

    summary = write_archive(
        output,
        arguments.lmax,
        overwrite=arguments.overwrite,
    )

    print(f"Wrote: {output.resolve()}")
    print(f"Lmax: {summary.lmax}")
    print(f"nmax: {summary.nmax}")
    print(f"stored N-normalized float64 values: {summary.n_values}")
    print(f"nonzero values: {summary.nonzero_values}")
    print(
        "maximum |N-normalized coefficient|: "
        f"{summary.maximum_abs_value:.17e}"
    )
    print(
        "max T(0)-I error: "
        f"{summary.t_zero_max_error:.3e}"
    )
    print(
        "max N-normalized reconstruction relative error: "
        f"{summary.reconstruction_max_error:.3e}"
    )
    print(f"float64 SHA-256: {summary.float64_sha256}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
