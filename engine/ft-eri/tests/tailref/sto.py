"""Exact radial Fourier-Bessel transforms of integer-n STO products on one centre.

    J(n, L, beta, k) = int_0^inf r^n e^{-beta r} j_L(k r) dr,   n >= L + 2,

from the seed Q_L(k, beta) = int_0^inf r^{L+2} e^{-beta r} j_L(kr) dr
= 2^{L+1} (L+1)! beta k^L / (k^2 + beta^2)^{L+2} by analytic differentiation,
J = (-d/dbeta)^t Q_L with t = n - L - 2. The derivative is carried as an exact
list of terms c beta^a (k^2 + beta^2)^{-b}: -d/dbeta [beta^a (k^2+beta^2)^{-b}]
= -a beta^{a-1} (k^2+beta^2)^{-b} + 2 b beta^{a+1} (k^2+beta^2)^{-b-1}. The
coefficients are integers (exact in float64 up to t ~ 8, rounded beyond);
`reference_mpmath` is the independent check (direct quadrature at 30 digits).

A same-centre canonical channel value of the cache is, per section 2 of the
implementation brief and the generator's own factorization,

    value(c, k, j) = I(M_s; m_a, m_b) N_a N_b G_L J(n_a + n_b, L, alpha_a + alpha_b, k),
    G_L = int_{-1}^{1} Pbar_L^{|M|}(u) Pbar_{l_a}^{|m_a|}(u) Pbar_{l_b}^{|m_b|}(u) du,

with the same 4 pi / (-i)^L / 8 bookkeeping as every other value (none of it
lives in the payload). The tail rows store value / v_i^2.
"""
from __future__ import annotations

import math
from functools import lru_cache

import mpmath as mp
import numpy as np


@lru_cache(maxsize=None)
def derivative_terms(L: int, t: int) -> tuple[tuple[float, int, int], ...]:
    """Terms (c, a, b) of (-d/dbeta)^t [beta (k^2+beta^2)^{-(L+2)}] as sum c beta^a (k^2+beta^2)^{-b}."""

    terms: dict[tuple[int, int], float] = {(1, L + 2): 1.0}
    for _ in range(t):
        nxt: dict[tuple[int, int], float] = {}
        for (a, b), c in terms.items():
            if a > 0:
                nxt[(a - 1, b)] = nxt.get((a - 1, b), 0.0) - a * c
            nxt[(a + 1, b + 1)] = nxt.get((a + 1, b + 1), 0.0) + 2.0 * b * c
        terms = nxt
    return tuple((c, a, b) for (a, b), c in sorted(terms.items()))


def radial_transform(n: int, L: int, beta, k):
    """J(n, L, beta, k) in float64 for arrays k (and scalar beta)."""

    if n < L + 2:
        raise ValueError("needs n >= L + 2 (an STO product has n_a + n_b >= l_a + l_b + 2 >= L + 2)")
    k = np.asarray(k, dtype=np.float64)
    t = n - L - 2
    prefactor = 2.0 ** (L + 1) * math.factorial(L + 1) * k ** L
    q = k * k + beta * beta
    total = np.zeros_like(k)
    for c, a, b in derivative_terms(L, t):
        total += c * beta ** a * q ** (-b)
    return prefactor * total


def reference_mpmath(n: int, L: int, beta: float, k: float, dps: int = 30) -> float:
    """Direct quadrature of r^n e^{-beta r} j_L(k r) on [0, R] with R = 60/beta
    (the omitted remainder is below e^{-60} relative), split into panels."""

    with mp.workdps(dps):
        b = mp.mpf(beta)
        kk = mp.mpf(k)

        def f(r):
            x = kk * r
            jl = mp.sqrt(mp.pi / (2 * x)) * mp.besselj(L + mp.mpf(1) / 2, x) if x > 0 else (1 if L == 0 else 0)
            return r ** n * mp.exp(-b * r) * jl

        R = 60 / b
        n_panels = int(kk * R / mp.pi) + 40
        points = [R * i / n_panels for i in range(n_panels + 1)]
        return float(mp.quad(f, points))
