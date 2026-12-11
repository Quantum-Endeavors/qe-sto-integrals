#pragma once

/*
 * The (AA|BC) pass's per-point numerics (internal header, doc/three-centre-aa.md), shared by the
 * host evaluator (three_centre_eri.cpp) and the CUDA one (cuda/three_centre.cu) so both compute
 * the same grid and the same integrand: one triple is fully described by a TripleSpec, built on
 * the host.
 *
 * Every function here is plain arithmetic on PODs, compiled as __host__ __device__ under nvcc.
 */

#include "types.hpp"

#include <cmath>

#ifdef __CUDACC__
#define TC_HD __host__ __device__ inline
#else
#define TC_HD inline
#endif

namespace fourier_sto::three_centre {

    inline constexpr int kMaxL    = 4;           // orbital angular momentum
    inline constexpr int kMaxBigL = 2 * kMaxL;   // multipoles of a one-centre density
    inline constexpr int kNormRow = kMaxBigL + 1;
    inline constexpr f64 kPi      = 3.141592653589793238462643383279502884;
    inline constexpr f64 kSqrt2   = 1.414213562373095048801688724209698079;

    /** Index of (l, m) in an all-(l, m) table: l^2 + l + m. */
    TC_HD constexpr int lm_index(int l, int m) { return l * l + l + m; }

    TC_HD f64 ipow(f64 x, int k) {
        f64 r = 1.0;
        for (; k > 0; --k) {
            r *= x;
        }
        return r;
    }

    /**
     * The pipeline's real harmonics Y_lm, l <= lmax, at the direction (x, y, z) / r (r > 0),
     * out[lm_index(l, m)]: N_l|m| P_l^|m|(cos) times 1, sqrt2 cos(m phi) or sqrt2 sin(|m| phi).
     * norm[l * kNormRow + |m|] = sqrt((2l+1)/(4 pi) (l-|m|)!/(l+|m|)!).
     */
    TC_HD void real_harmonics(int lmax, f64 x, f64 y, f64 z, f64 r, const f64* norm, f64* out) {
        f64       c   = z / r;
        c             = c > 1.0 ? 1.0 : (c < -1.0 ? -1.0 : c);
        const f64 rho = sqrt(x * x + y * y);
        const f64 s   = rho / r;
        f64       cp = 1.0, sp = 0.0;
        if (rho > 1e-300) {
            cp = x / rho;
            sp = y / rho;
        }
        f64 pmm = 1.0, cm = 1.0, sm = 0.0; // P_m^m, cos(m phi), sin(m phi)
        for (int am = 0; am <= lmax; ++am) {
            if (am > 0) {
                pmm *= (2.0 * am - 1.0) * s;
                const f64 cn = cm * cp - sm * sp;
                sm           = sm * cp + cm * sp;
                cm           = cn;
            }
            f64 p0 = pmm, p1 = 0.0;
            for (int l = am; l <= lmax; ++l) {
                f64 p;
                if (l == am) {
                    p = p0;
                } else if (l == am + 1) {
                    p1 = c * (2.0 * am + 1.0) * p0;
                    p  = p1;
                } else {
                    p  = ((2.0 * l - 1.0) * c * p1 - (l + am - 1.0) * p0) / (l - am);
                    p0 = p1;
                    p1 = p;
                }
                const f64 v = norm[l * kNormRow + am] * p;
                if (am == 0) {
                    out[lm_index(l, 0)] = v;
                } else {
                    out[lm_index(l, am)]  = kSqrt2 * v * cm;
                    out[lm_index(l, -am)] = kSqrt2 * v * sm;
                }
            }
        }
    }

    /** One STO shell N r^(n-1) e^(-zeta r); env = N sqrt((2l+1)/(2 pi)) bounds |phi| over m. */
    struct Shell {
        int n, l;
        f64 zeta, norm, env;
    };

    /** One orbital: its shell and lm_index(l, m). */
    struct Orbital {
        int shell, lm;
    };

    /**
     * Radial part of the potential of r^Np e^(-alpha r) Y_LM (times `pre`):
     *   v_L(r) = r^-(L+1) int_0^r s^(Np+2+L) e^-(alpha s) ds + r^L int_r^inf s^(Np+1-L) e^-(alpha s) ds,
     * with every r-independent constant formed on the host (make_radial in three_centre_eri.cpp).
     */
    struct Radial {
        int big_l, k1, k2;
        f64 alpha, a1, a2, lf1, lf1p, lf2, lf2p, pre;
    };

    // P(k+1, x) and Q(k+1, x), regularized incomplete gamma of integer order, each from its
    // cancellation-free side (lf = ln k!, lfp = ln (k+1)!).
    TC_HD f64 series_p(int k, f64 x, f64 lfp) {
        f64 t = exp(-x + (k + 1) * log(x) - lfp);
        f64 p = 0.0;
        for (int j = k + 1; j < k + 1000; ++j) {
            p += t;
            t *= x / (j + 1.0);
            if (t < 1e-18 * p) {
                break;
            }
        }
        return p;
    }
    TC_HD f64 series_q(int k, f64 x, f64 lf) {
        f64 t = exp(-x + k * log(x) - lf);
        f64 q = 0.0;
        for (int j = k; j >= 0; --j) {
            q += t;
            t *= j / x;
        }
        return q;
    }

    TC_HD f64 radial_value(const Radial& rd, f64 r) {
        const f64 x = rd.alpha * r;
        f64       lower, upper;
        if (x <= 0.0) {
            lower = 0.0;
            upper = 1.0;
        } else {
            lower = x >= rd.k1 + 1.0 ? 1.0 - series_q(rd.k1, x, rd.lf1) : series_p(rd.k1, x, rd.lf1p);
            upper = x >= rd.k2 + 1.0 ? series_q(rd.k2, x, rd.lf2) : 1.0 - series_p(rd.k2, x, rd.lf2p);
        }
        return rd.pre * (rd.a1 * lower / ipow(r, rd.big_l + 1) + rd.a2 * upper * ipow(r, rd.big_l));
    }

    inline constexpr int kMaxPoissonK = 40; // shell_pair_radials' table: Np + L + 3 <= this

    /**
     * radial_value for all `count` radials of one shell pair at once (rd[L], L = 0 .. count-1:
     * one alpha and one Np): every incomplete gamma comes from the Poisson terms
     * T_k = e^-x x^k / k!, by prefix sums (Q side) and tail sums (P side), the same sides
     * radial_value picks. One exp per call instead of two exp and two log per radial.
     */
    TC_HD void shell_pair_radials(const Radial* rd, int count, f64 r, f64* out) {
        const int np   = rd[0].k1 - 2; // k1 = Np + 2 + L at L = 0
        const int kmax = np + 2 + count; // largest k1 + 1
        if (kmax >= kMaxPoissonK || !(rd[0].alpha * r > 0.0)) {
            for (int k = 0; k < count; ++k) {
                out[k] = radial_value(rd[k], r);
            }
            return;
        }
        const f64 x = rd[0].alpha * r;
        f64       T[kMaxPoissonK], S[kMaxPoissonK], P[kMaxPoissonK];
        T[0] = exp(-x);
        S[0] = T[0];
        for (int k = 1; k <= kmax; ++k) {
            T[k] = T[k - 1] * x / k;
            S[k] = S[k - 1] + T[k];
        }
        // P[k] = sum_{j > k} T_j, needed only where x < k + 1 <= kmax: the tail past kmax as
        // radial_value's series sums it, then downward.
        if (x < kmax) {
            f64 t = T[kmax], tail = 0.0;
            for (int j = kmax + 1; j < kmax + 1000; ++j) {
                t *= x / j;
                tail += t;
                if (t < 1e-18 * tail) {
                    break;
                }
            }
            P[kmax] = tail;
            for (int k = kmax - 1; k >= 0; --k) {
                P[k] = P[k + 1] + T[k + 1];
            }
        }
        f64 rl = 1.0; // r^L
        for (int big_l = 0; big_l < count; ++big_l) {
            const Radial& q     = rd[big_l];
            const f64     lower = x >= q.k1 + 1.0 ? 1.0 - S[q.k1] : P[q.k1];
            const f64     upper = x >= q.k2 + 1.0 ? S[q.k2] : 1.0 - P[q.k2];
            out[big_l]          = q.pre * (q.a1 * lower / (rl * r) + q.a2 * upper * rl);
            rl *= r;
        }
    }

    /** One Gaunt term of an A orbital pair's potential: gaunt * radial(r) * Y_lm. */
    struct Term {
        int radial, lm;
        f64 gaunt;
    };

    TC_HD f64 distance(const f64* a, const f64* b) {
        const f64 dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
        return sqrt(dx * dx + dy * dy + dz * dz);
    }

    /** Becke cell weight of centre `self` among three centres at p (Becke 1988, k iterations). */
    TC_HD f64 becke_weight(int self, const f64 (*xyz)[3], const f64 (*inv_sep)[3], const f64* p, int iterations) {
        f64 dist[3];
        for (int i = 0; i < 3; ++i) {
            dist[i] = distance(p, xyz[i]);
        }
        f64 cell[3] = {1.0, 1.0, 1.0};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (i == j) {
                    continue;
                }
                f64 mu = (dist[i] - dist[j]) * inv_sep[i][j];
                for (int k = 0; k < iterations; ++k) {
                    mu = 1.5 * mu - 0.5 * mu * mu * mu;
                }
                cell[i] *= 0.5 * (1.0 - mu);
            }
        }
        const f64 total = cell[0] + cell[1] + cell[2];
        return total > 0.0 ? cell[self] / total : 0.0;
    }

    /** Upper bound on max |phi(r)| over an atom's orbitals at distance r. */
    TC_HD f64 envelope(const Shell* shells, int n_shells, f64 r) {
        f64 e = 0.0;
        for (int s = 0; s < n_shells; ++s) {
            const f64 v = shells[s].env * ipow(r, shells[s].n - 1) * exp(-shells[s].zeta * r);
            e           = v > e ? v : e;
        }
        return e;
    }

    /** One radial node of the triple grid: its centre, radius, radial weight and angular grid. */
    struct Node {
        int centre;     // 0 A, 1 B, 2 C
        int dirs_first; // first direction of its angular grid in TripleSpec::dirs
        u32 n_dirs;
        f64 r, wr;      // radius, r^3 dt Gauss-Legendre weight
        u64 first;      // first candidate point of this node (prefix sum of n_dirs)
    };

    /** One direction of an angular product grid: unit vector and weight. */
    struct Direction {
        f64 x, y, z, w;
    };

    /**
     * The candidate point c of a grid: its node k (nodes[k].first <= c < nodes[k+1].first) and the
     * point. Returns the Becke x quadrature weight with the screening applied (0 = dropped).
     */
    struct GridView {
        const Node*      nodes;
        int              n_nodes;
        const Direction* dirs;
        f64              xyz[3][3];
        f64              inv_sep[3][3];
        int              becke_iterations;
        f64              screen;
        const Shell*     shells_b;
        int              n_shells_b;
        const Shell*     shells_c;
        int              n_shells_c;
    };

    TC_HD int node_of(const GridView& g, u64 c) {
        int lo = 0, hi = g.n_nodes - 1; // largest k with nodes[k].first <= c
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (g.nodes[mid].first <= c) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }

    TC_HD f64 grid_point(const GridView& g, int k, u64 c, f64* p) {
        const Node&      nd = g.nodes[k];
        const Direction& d  = g.dirs[nd.dirs_first + static_cast<int>(c - nd.first)];
        const f64*       X  = g.xyz[nd.centre];
        p[0]                = X[0] + nd.r * d.x;
        p[1]                = X[1] + nd.r * d.y;
        p[2]                = X[2] + nd.r * d.z;
        const f64 wb        = becke_weight(nd.centre, g.xyz, g.inv_sep, p, g.becke_iterations);
        if (wb == 0.0) {
            return 0.0;
        }
        const f64 w = nd.wr * d.w * wb;
        if (w * envelope(g.shells_b, g.n_shells_b, distance(p, g.xyz[1])) * envelope(g.shells_c, g.n_shells_c, distance(p, g.xyz[2]))
            < g.screen) {
            return 0.0;
        }
        return w;
    }

} // namespace fourier_sto::three_centre
