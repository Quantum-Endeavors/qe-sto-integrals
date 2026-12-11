"""Shared-pole rational tail rule on [K, infinity): nodes, weights, moments.

Map (section 5 of the implementation brief):

    a^2 = K (sqrt(K^2 + beta_cap^2) - K),  C = K^2 + a^2,  eta = a^2 / C,
    v(k) = C / (k^2 + a^2),  k(v) = sqrt(C / v - a^2),   k = K <-> v = 1,
    chi(k) = sqrt(C) k / (k^2 + a^2) = sqrt(v (1 - eta v)).

Positive measure of the zero-displacement, even-parity integral:

    v^4 |dk/dv| dv = w0(v) dv,  w0(v) = (sqrt(C) / 2) v^(5/2) (1 - eta v)^(-1/2).

The M-node rule is the Gaussian rule of w0 (discretized Stieltjes / Lanczos on
a Gauss-Legendre seed in s = sqrt(v), then Golub-Welsch). Orthonormal
polynomials p_n of w0 give the cardinal functions L_i(v) = g_i sum_n p_n(v_i)
p_n(v) and the oscillatory weights

    W_{i,lambda}(D) = int_K^inf v^4 chi^(lambda mod 2) L_i(v) j_lambda(k D) dk
                    = g_i sum_n p_n(v_i) mu_{n,lambda}(D),
    mu_{n,lambda}(D) = int_K^inf v^4 chi^(lambda mod 2) p_n(v) j_lambda(k D) dk.

The production weights fold the parity factor of the node into the weight:
What_{i,lambda} = W_{i,lambda} / chi_i^(lambda mod 2), so that the contraction
sums What against the plain bilinear amplitude of the 1/v^2-scaled samples.

Two evaluations of mu are provided: `moments_two_piece` (the production
algorithm: panelled Gauss-Legendre on the real axis up to k_b with the Bessel
phase limited per panel, then the exact contour deformation of the remaining
half-line onto the vertical line Re k = k_b where h^(1)_lambda decays
exponentially — no inverse-power expansion, no exponential integrals) and
`moments_mpmath` (mpmath quadosc at high precision; slow, reference only).
Node ordering: ASCENDING k (descending v), the cache convention.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn

K_DEFAULT = 40.0
BETA_CAP_DEFAULT = 70.0


def default_scale2(k_match: float, beta_cap: float) -> float:
    """a^2 = K (sqrt(K^2 + beta_cap^2) - K): the pole-balancing map scale."""

    return k_match * (math.sqrt(k_match * k_match + beta_cap * beta_cap) - k_match)


@dataclass(frozen=True)
class TailMap:
    k_match: float = K_DEFAULT
    beta_cap: float = BETA_CAP_DEFAULT
    scale2: float | None = None  # a^2; None = default_scale2

    @property
    def a2(self) -> float:
        return default_scale2(self.k_match, self.beta_cap) if self.scale2 is None else self.scale2

    @property
    def C(self) -> float:
        return self.k_match * self.k_match + self.a2

    @property
    def eta(self) -> float:
        return self.a2 / self.C

    def v(self, k):
        k = np.asarray(k, dtype=np.float64)
        return self.C / (k * k + self.a2)

    def k(self, v):
        v = np.asarray(v, dtype=np.float64)
        return np.sqrt(self.C / v - self.a2)

    def chi(self, k):
        k = np.asarray(k, dtype=np.float64)
        return math.sqrt(self.C) * k / (k * k + self.a2)

    def w0(self, v):
        v = np.asarray(v, dtype=np.float64)
        return 0.5 * math.sqrt(self.C) * v ** 2.5 / np.sqrt(1.0 - self.eta * v)

    def mass(self) -> float:
        """int_0^1 w0(v) dv in closed form (mpmath hypergeometric), float64."""

        eta = mp.mpf(self.eta)
        # int_0^1 v^(5/2) (1 - eta v)^(-1/2) dv = (2/7) 2F1(1/2, 7/2; 9/2; eta)
        value = mp.mpf(2) / 7 * mp.hyp2f1(mp.mpf(1) / 2, mp.mpf(7) / 2, mp.mpf(9) / 2, eta)
        return float(0.5 * mp.sqrt(self.C) * value)


def gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes/weights on [-1, 1], Newton-polished in float64
    (numpy's leggauss and scipy's roots_legendre drift to ~1e-13 by n = 400;
    the C++ fourier_sto::gauss_legendre is the same Tricomi + Newton routine)."""

    x, _ = leggauss(n)
    for _ in range(3):
        p0 = np.ones_like(x)
        p1 = x.copy()
        for m in range(2, n + 1):
            p0, p1 = p1, ((2.0 * m - 1.0) * x * p1 - (m - 1.0) * p0) / m
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        x = x - p1 / dp
    p0 = np.ones_like(x)
    p1 = x.copy()
    for m in range(2, n + 1):
        p0, p1 = p1, ((2.0 * m - 1.0) * x * p1 - (m - 1.0) * p0) / m
    dp = n * (x * p1 - p0) / (x * x - 1.0)
    return x, 2.0 / ((1.0 - x * x) * dp * dp)


def discretized_measure(tail_map: TailMap, n_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre seed in s = sqrt(v): v_j = s_j^2, weights 2 s_j w0(s_j^2) w_j.

    Removes the v^(5/2) endpoint singularity (s^6 is a polynomial), leaving the
    analytic factor (1 - eta s^2)^(-1/2), so the discrete measure represents
    every polynomial moment of w0 to rounding once n_seed is a few hundred.
    """

    x, w = gauss_legendre(n_seed)
    s = 0.5 * (x + 1.0)
    ws = 0.5 * w
    v = s * s
    return v, 2.0 * s * tail_map.w0(v) * ws


def stieltjes(v: np.ndarray, w: np.ndarray, n_terms: int) -> tuple[np.ndarray, np.ndarray]:
    """Recurrence coefficients (alpha_n, beta_n) of the orthonormal polynomials
    of the discrete measure {(v_j, w_j)}: p_{n+1} = ((v - alpha_n) p_n - beta_n p_{n-1}) / beta_{n+1},
    beta_0 = sqrt(sum w). Lanczos with full reorthogonalization (the prototype's
    construction), numerically far better than a monomial Gram matrix."""

    q = np.sqrt(w / w.sum())
    basis = []
    prev = np.zeros_like(q)
    b_prev = 0.0
    alpha = np.empty(n_terms)
    beta = np.empty(n_terms + 1)
    beta[0] = math.sqrt(float(w.sum()))
    for n in range(n_terms):
        basis.append(q.copy())
        alpha[n] = float(np.dot(v * q, q))
        r = (v - alpha[n]) * q - b_prev * prev
        for _ in range(2):  # twice is enough
            for b in basis:
                r -= np.dot(b, r) * b
        b_next = float(np.linalg.norm(r))
        beta[n + 1] = b_next
        prev, q = q, r / b_next
        b_prev = b_next
    return alpha, beta


@dataclass
class TailRule:
    """M-node shared-pole rule: nodes ascending in k."""

    tail_map: TailMap
    n_nodes: int
    n_seed: int = 400
    v: np.ndarray = field(init=False)
    k: np.ndarray = field(init=False)
    g: np.ndarray = field(init=False)      # Gaussian weights of w0 (= zero-displacement weights)
    chi: np.ndarray = field(init=False)
    alpha: np.ndarray = field(init=False)  # recurrence, n_nodes entries
    beta: np.ndarray = field(init=False)   # n_nodes + 1 entries, beta[0] = sqrt(mass)
    p_at_nodes: np.ndarray = field(init=False)  # [n][i] = p_n(v_i)

    def __post_init__(self) -> None:
        vj, wj = discretized_measure(self.tail_map, self.n_seed)
        self.alpha, self.beta = stieltjes(vj, wj, self.n_nodes)
        nodes, vectors = eigh_tridiagonal(self.alpha, self.beta[1:self.n_nodes])
        weights = self.beta[0] ** 2 * vectors[0] ** 2
        order = np.argsort(-nodes)  # descending v = ascending k
        self.v = nodes[order]
        self.g = weights[order]
        self.k = self.tail_map.k(self.v)
        self.chi = self.tail_map.chi(self.k)
        self.p_at_nodes = self.polynomials(self.v)

    def polynomials(self, v):
        """p_n(v) for n < n_nodes, shape [n_nodes, ...]; works for complex v."""

        v = np.asarray(v)
        out = np.empty((self.n_nodes,) + v.shape, dtype=np.result_type(v, np.float64))
        p_prev = np.zeros_like(v, dtype=out.dtype)
        p = np.full_like(v, 1.0 / self.beta[0], dtype=out.dtype)
        for n in range(self.n_nodes):
            out[n] = p
            p_next = ((v - self.alpha[n]) * p - self.beta[n] * p_prev) / self.beta[n + 1]
            p_prev, p = p, p_next
        return out

    def cardinal(self, v):
        """L[i, ...] = L_i(v) = g_i sum_n p_n(v_i) p_n(v)."""

        p = self.polynomials(v)
        return np.einsum("i,ni,n...->i...", self.g, self.p_at_nodes, p)

    def synthesize(self, mu: np.ndarray) -> np.ndarray:
        """W[i, lambda] = g_i sum_n p_n(v_i) mu[n, lambda]."""

        return self.g[:, None] * (self.p_at_nodes.T @ mu)

    def fold_parity(self, weights: np.ndarray) -> np.ndarray:
        """What[i, lambda] = W[i, lambda] / chi_i^(lambda mod 2)."""

        out = weights.copy()
        out[:, 1::2] /= self.chi[:, None]
        return out


# ---------------------------------------------------------------------------
# Spherical Hankel function of the first kind, exact finite form (DLMF 10.49.6):
#   h_n^(1)(z) = (-i)^(n+1) e^{iz}/z sum_{m=0}^n i^m a_m(n+1/2) z^{-m},
#   a_m(n+1/2) = (n+m)! / (2^m m! (n-m)!).
# Well conditioned when |z| >= n (n+1)/2 (terms then decrease monotonically).
# ---------------------------------------------------------------------------

def _hankel_coefficients(n_max: int) -> list[np.ndarray]:
    out = []
    for n in range(n_max + 1):
        a = np.empty(n + 1)
        for m in range(n + 1):
            a[m] = math.factorial(n + m) / (2.0 ** m * math.factorial(m) * math.factorial(n - m))
        out.append(a)
    return out


def hankel1_all(n_max: int, z: np.ndarray, phase_free: bool = False) -> np.ndarray:
    """h^(1)_n(z) for n = 0..n_max, shape [n_max+1, ...]; complex z.

    With `phase_free`, the factor e^{iz} is omitted (the caller supplies it),
    which keeps the exponential decay explicit on a contour."""

    z = np.asarray(z, dtype=np.complex128)
    coefficients = _hankel_coefficients(n_max)
    inv = 1.0 / z
    prefactor = inv if phase_free else np.exp(1j * z) * inv
    out = np.empty((n_max + 1,) + z.shape, dtype=np.complex128)
    for n in range(n_max + 1):
        a = coefficients[n]
        total = np.zeros_like(z)
        power = np.ones_like(z)
        for m in range(n + 1):
            total += (1j ** m) * a[m] * power
            power = power * inv
        out[n] = ((-1j) ** (n + 1)) * prefactor * total
    return out


# ---------------------------------------------------------------------------
# Moments: production two-piece algorithm (float64) and mpmath reference.
# ---------------------------------------------------------------------------

PANEL_ORDER = 16
PHASE_PER_PANEL = 0.5 * math.pi


def _real_axis_quadrature(tail_map: TailMap, k_b: float, distance: float, phase: float = PHASE_PER_PANEL,
                          v_panel: float = 0.125):
    """Composite Gauss-Legendre points on k in [K, k_b]: v-panels of width
    <= v_panel (halving toward v -> 0), each split into k-uniform sub-panels
    whose Bessel phase D dk is at most `phase`."""

    K = tail_map.k_match
    if k_b <= K:
        return np.empty(0), np.empty(0)
    v_b = float(tail_map.v(k_b))
    edges = [1.0]
    v = 1.0
    while True:
        step = v_panel if v > 2 * v_panel - 1e-15 else 0.5 * v
        nxt = v - step
        if nxt <= v_b * (1 + 1e-12) or step < 1e-9:
            edges.append(v_b)
            break
        edges.append(nxt)
        v = nxt
    x, w = leggauss(PANEL_ORDER)
    ks, ws = [], []
    for v_hi, v_lo in zip(edges[:-1], edges[1:]):
        k_lo = float(tail_map.k(v_hi)) if v_hi < 1.0 else K
        k_hi = float(tail_map.k(v_lo))
        n_sub = max(1, int(math.ceil(distance * (k_hi - k_lo) / phase)))
        sub = np.linspace(k_lo, k_hi, n_sub + 1)
        for lo, hi in zip(sub[:-1], sub[1:]):
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            ks.append(mid + half * x)
            ws.append(half * w)
    return np.concatenate(ks), np.concatenate(ws)


def _contour_quadrature(s_max: float = 64.0):
    """Gauss-Legendre points on s in [0, s_max] with panels growing geometrically."""

    edges = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0]
    edges = [e for e in edges if e <= s_max]
    x, w = leggauss(PANEL_ORDER)
    ss, ws = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        ss.append(mid + half * x)
        ws.append(half * w)
    return np.concatenate(ss), np.concatenate(ws)


def default_k_break(tail_map: TailMap, distance: float, lambda_max: int) -> float:
    """k_b = max(K, (lambda_max+1)^2 / D): the Hankel finite form is well
    conditioned on the vertical line from k_b."""

    return max(tail_map.k_match, (lambda_max + 1) ** 2 / distance)


def smooth_factor(tail_map: TailMap, rule: TailRule, k, lambda_parity: int):
    """f_n(k) = v^4 chi^parity p_n(v) for every n, shape [n_nodes, ...]; complex k allowed."""

    k = np.asarray(k)
    v = tail_map.C / (k * k + tail_map.a2)
    chi = math.sqrt(tail_map.C) * k / (k * k + tail_map.a2)
    base = v ** 4 * (chi if lambda_parity else 1.0)
    return rule.polynomials(v) * base


def moments_two_piece(rule: TailRule, distance: float, lambda_max: int, *, k_break: float | None = None,
                      phase: float = PHASE_PER_PANEL, v_panel: float = 0.125) -> np.ndarray:
    """mu[n, lambda] = int_K^inf v^4 chi^(lambda mod 2) p_n(v) j_lambda(k D) dk, D > 0."""

    if distance <= 0.0:
        raise ValueError("D must be positive; D = 0 is the zero-displacement rule g_i")
    tail_map = rule.tail_map
    k_b = default_k_break(tail_map, distance, lambda_max) if k_break is None else k_break
    lambdas = np.arange(lambda_max + 1)
    mu = np.zeros((rule.n_nodes, lambda_max + 1))
    # Real axis [K, k_b].
    k, w = _real_axis_quadrature(tail_map, k_b, distance, phase, v_panel)
    if k.size:
        bessel = spherical_jn(lambdas[:, None], (k * distance)[None, :])  # [L+1, Q]
        for parity in (0, 1):
            f = smooth_factor(tail_map, rule, k, parity)  # [n, Q]
            mu[:, parity::2] += (f * w[None, :]) @ bessel[parity::2].T
    # Vertical line k = k_b + i s / D, s in [0, inf):
    #   int_{k_b}^inf f(k) j_l(kD) dk = Re[ i/D int_0^inf f(k_b + i s/D) h1_l(k_b D + i s) ds ].
    s, ws = _contour_quadrature()
    kc = k_b + 1j * s / distance
    z = k_b * distance + 1j * s
    hank = hankel1_all(lambda_max, z, phase_free=True) * np.exp(1j * k_b * distance)[None] * np.exp(-s)[None, :]
    for parity in (0, 1):
        f = smooth_factor(tail_map, rule, kc, parity)  # complex [n, Q]
        contribution = (1j / distance) * (f * ws[None, :]) @ hank[parity::2].T
        mu[:, parity::2] += contribution.real
    return mu


def weights_two_piece(rule: TailRule, distance: float, lambda_max: int, **kwargs) -> np.ndarray:
    """W[i, lambda] (unfolded) for D > 0; D = 0 gives g_i in column 0 and zeros elsewhere."""

    if distance == 0.0:
        out = np.zeros((rule.n_nodes, lambda_max + 1))
        out[:, 0] = rule.g
        return out
    return rule.synthesize(moments_two_piece(rule, distance, lambda_max, **kwargs))


def moments_mpmath(rule: TailRule, distance: float, n: int, lam: int, dps: int = 30) -> float:
    """Reference mu_{n,lambda}(D) by mpmath (quadosc on [K, inf)); slow."""

    tail_map = rule.tail_map
    with mp.workdps(dps):
        C = mp.mpf(tail_map.C)
        a2 = mp.mpf(tail_map.a2)
        alpha = [mp.mpf(x) for x in rule.alpha]
        beta = [mp.mpf(x) for x in rule.beta]
        D = mp.mpf(distance)

        def p_n(v):
            p_prev, p = mp.mpf(0), 1 / beta[0]
            for j in range(n):
                p_prev, p = p, ((v - alpha[j]) * p - beta[j] * p_prev) / beta[j + 1]
            return p

        def integrand(k):
            v = C / (k * k + a2)
            chi = mp.sqrt(C) * k / (k * k + a2)
            x = k * D
            jl = mp.sqrt(mp.pi / (2 * x)) * mp.besselj(lam + mp.mpf(1) / 2, x)
            return v ** 4 * (chi if lam % 2 else 1) * p_n(v) * jl

        K = mp.mpf(tail_map.k_match)
        # Split at a few multiples of K before the oscillatory extrapolation.
        value = mp.quad(integrand, [K, 2 * K, 4 * K, 8 * K])
        value += mp.quadosc(integrand, [8 * K, mp.inf], omega=D)
        return float(value)
