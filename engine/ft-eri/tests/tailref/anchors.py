"""Exact analytic anchors for normalized 1s STO quartets on one or two centres.

phi_zeta(r) = sqrt(zeta^3/pi) e^{-zeta r}; densities rho_aa = phi_a^2 (spherical
about A), rho_ab = phi_a(r_A) phi_b(r_B). Everything in hartree atomic units.

Full ERIs (independent of any momentum-space pipeline):
  self_1s(z)                 (AA|AA) = 5 z / 8
  coulomb_1s1s(za, zb, R)    (AA|BB): shell theorem, 1-D quadrature (closed form for za = zb)
  hybrid_1s(za, zb, R)       (AA|AB): the spherical average of phi_b over shells about A,
                             a 1-D quadrature of rho_aa's potential against it
  exchange_1s_equal(z, R)    (AB|AB) for za = zb: Sugiura's closed form (Ei functions)

Finite-band pieces (what the low band [0, K] of the production code targets,
physically, i.e. without angular truncation) and the exact tails:
  self_tail(z, K)            (beta/pi) B_x(7/2, 1/2), x = beta^2/(K^2+beta^2), beta = 2z
  coulomb_band(za, zb, R, K) int_0^K (2/pi) F_a F_b j_0(kR) dk, F = (2z)^4/(k^2+(2z)^2)^2
  hybrid_tail(za, zb, R, K)  int_K^inf (2/pi) F_a(k) Fbar_ab(k) dk with the prototype's
                             H0 + Hs sin(kR) + Hc cos(kR) spherical average (mpmath, panelled);
  hybrid_band = hybrid_1s - hybrid_tail
All quadratures run in mpmath at 30 digits.
"""
from __future__ import annotations

import math

import mpmath as mp

DPS = 30


def self_1s(z: float) -> float:
    return 5.0 * z / 8.0


def self_tail(z: float, K: float) -> float:
    with mp.workdps(DPS):
        b = 2 * mp.mpf(z)
        x = b * b / (mp.mpf(K) ** 2 + b * b)
        # unregularized incomplete beta B_x(7/2, 1/2)
        value = b / mp.pi * mp.betainc(mp.mpf(7) / 2, mp.mpf(1) / 2, 0, x)
        return float(value)


def _F(z, k):
    b = 2 * z
    return b ** 4 / (k * k + b * b) ** 2


def coulomb_1s1s(za: float, zb: float, R: float) -> float:
    """(AA|BB) by the shell theorem: J = int 4 pi r^2 rho_b(r) Vbar_a(r; R) dr."""

    with mp.workdps(DPS):
        a, b, Rm = mp.mpf(za), mp.mpf(zb), mp.mpf(R)
        if a == b:
            rho = a * Rm
            return float((1 - mp.exp(-2 * rho) * (1 + mp.mpf(11) / 8 * rho + mp.mpf(3) / 4 * rho ** 2 + rho ** 3 / 6)) / Rm)

        def potential(u):  # V(u) of the normalized 1s^2 density with exponent a
            return (1 - (1 + a * u) * mp.exp(-2 * a * u)) / u

        def shell_average(r):  # (1/(2 r R)) int_{|R-r|}^{R+r} u V(u) du
            f = lambda u: u * potential(u)
            return mp.quad(f, [abs(Rm - r), Rm + r]) / (2 * r * Rm)

        density = lambda r: b ** 3 / mp.pi * mp.exp(-2 * b * r)
        integrand = lambda r: 4 * mp.pi * r * r * density(r) * shell_average(r)
        return float(mp.quad(integrand, [0, Rm, Rm + 40 / b]))


def coulomb_band(za: float, zb: float, R: float, K: float) -> float:
    with mp.workdps(DPS):
        a, b, Rm, Km = mp.mpf(za), mp.mpf(zb), mp.mpf(R), mp.mpf(K)
        f = lambda k: 2 / mp.pi * _F(a, k) * _F(b, k) * (mp.sin(k * Rm) / (k * Rm) if k * Rm != 0 else 1)
        n_panels = int(Km * Rm / mp.pi) + 8
        return float(mp.quad(f, [Km * i / n_panels for i in range(n_panels + 1)]))


def hybrid_1s(za: float, zb: float, R: float) -> float:
    """(AA|AB) = N_a N_b int 4 pi r^2 e^{-a r} S_b(r) V_aa(r) dr, S_b the shell average of e^{-b|x-B|}."""

    with mp.workdps(DPS):
        a, b, Rm = mp.mpf(za), mp.mpf(zb), mp.mpf(R)
        norm = (a * b) ** mp.mpf(1.5) / mp.pi

        def shell_average(r):
            lo, hi = abs(r - Rm), r + Rm
            return ((lo / b + 1 / b ** 2) * mp.exp(-b * lo) - (hi / b + 1 / b ** 2) * mp.exp(-b * hi)) / (2 * r * Rm)

        potential = lambda r: (1 - (1 + a * r) * mp.exp(-2 * a * r)) / r
        integrand = lambda r: 4 * mp.pi * r * r * norm * mp.exp(-a * r) * shell_average(r) * potential(r)
        return float(mp.quad(integrand, [0, Rm, Rm + 40 / min(a, b)]))


def hybrid_envelopes(a, b, d, k):
    """The prototype's H0, Hs, Hc of the spherical average of F_ab (mpmath)."""

    x = k * k
    qm = x + (a - b) ** 2
    qp = x + (a + b) ** 2
    den = qm * qm * qp * qp
    norm = (a * b) ** mp.mpf(1.5) / mp.pi
    P0 = 2 * mp.pi * norm / d * mp.exp(-b * d)
    P1 = 2 * mp.pi * norm / d * mp.exp(-a * d)
    h0 = P0 * 4 * a * (d * qm * qp + 4 * b * (x + b * b - a * a)) / den
    hs = P1 * 4 * b * ((a * a - b * b) ** 2 + 2 * (b * b - 3 * a * a) * x + x * x) / (k * den)
    hc = -P1 * 16 * a * b * (x + b * b - a * a) / den
    return h0, hs, hc


def hybrid_tail(za: float, zb: float, R: float, K: float, k_cut: float = 6000.0) -> float:
    """int_K^inf (2/pi) F_a(k) Fbar_ab(k) dk: panelled mpmath quadrature up to k_cut
    (a quarter Bessel period per panel), the remainder beyond k_cut being below
    1e-14 of the value (the integrand decays like k^-8). Starting at K avoids the
    cancelling 1/k^2 terms of the separate envelopes at k -> 0 (equal exponents)."""

    with mp.workdps(DPS):
        a, b, d, Km = mp.mpf(za), mp.mpf(zb), mp.mpf(R), mp.mpf(K)

        def f(k):
            h0, hs, hc = hybrid_envelopes(a, b, d, k)
            return 2 / mp.pi * _F(a, k) * (h0 + hs * mp.sin(k * d) + hc * mp.cos(k * d))

        width = min(mp.pi / (2 * d), mp.mpf(20))
        n_panels = int((k_cut - K) / float(width)) + 1
        points = [Km + width * i for i in range(n_panels)] + [mp.mpf(k_cut)]
        return float(mp.quad(f, points))


def hybrid_band(za: float, zb: float, R: float, K: float) -> float:
    return hybrid_1s(za, zb, R) - hybrid_tail(za, zb, R, K)


def exchange_1s_equal(z: float, R: float) -> float:
    """(AB|AB) for two 1s STOs of equal exponent (Sugiura 1927 / Roothaan 1951)."""

    with mp.workdps(DPS):
        zeta, Rm = mp.mpf(z), mp.mpf(R)
        rho = zeta * Rm
        S = mp.exp(-rho) * (1 + rho + rho ** 2 / 3)
        Sp = mp.exp(rho) * (1 - rho + rho ** 2 / 3)
        gamma = mp.euler
        value = zeta / 5 * (-mp.exp(-2 * rho) * (-mp.mpf(25) / 8 + mp.mpf(23) / 4 * rho + 3 * rho ** 2 + rho ** 3 / 3)
                            + 6 / rho * (S * S * (gamma + mp.log(rho)) + Sp * Sp * mp.ei(-4 * rho) - 2 * S * Sp * mp.ei(-2 * rho)))
        return float(value)
