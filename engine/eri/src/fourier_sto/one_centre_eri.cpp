#include "fourier_sto/one_centre_eri.hpp"
#include "fourier_sto/threads.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <map>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>

namespace fourier_sto {

    namespace {

#include "one_centre_tables.inc"

        static_assert(kGauntLmaxOrbital == kOneCentreLmax);

        constexpr int kMaxFactorial = 170;

        [[nodiscard]] int harmonic_index(int l, int m) {
            return l * l + l + m;
        }

        void validate(const Sto& f) {
            if (f.l < 0 || f.l > kOneCentreLmax) {
                throw std::invalid_argument("one-centre closed form: l = " + std::to_string(f.l)
                                            + " is outside the precomputed Gaunt table (l <= 4)");
            }
            if (f.n <= f.l || std::abs(f.m) > f.l || !(f.zeta > 0.0) || !std::isfinite(f.zeta)) {
                throw std::invalid_argument("one-centre closed form: invalid STO (n=" + std::to_string(f.n)
                                            + ", l=" + std::to_string(f.l) + ", m=" + std::to_string(f.m) + ")");
            }
            if (2 * f.n > kMaxFactorial) {
                throw std::invalid_argument("one-centre closed form: n = " + std::to_string(f.n) + " too large");
            }
        }

        /** ln N for N = (2 zeta)^(n+1/2) / sqrt((2n)!). */
        [[nodiscard]] f64 log_norm(const Sto& f) {
            return (f.n + 0.5) * std::log(2.0 * f.zeta) - 0.5 * kLogFactorial[2 * f.n];
        }

        /** The product phi_a phi_b of one centre: exponent, power of r, normalisation, Gaunt list. */
        struct PairData {
            f64               alpha    = 0.0; // zeta_a + zeta_b
            int               power    = 0;   // n_a + n_b - 2
            int               l_sum    = 0;   // l_a + l_b (largest L)
            f64               log_norm = 0.0; // ln(N_a N_b)
            const GauntEntry* begin    = nullptr;
            const GauntEntry* end      = nullptr;
        };

        [[nodiscard]] PairData make_pair(const Sto& a, const Sto& b) {
            const int offset = harmonic_index(a.l, a.m) * kGauntHarmonics + harmonic_index(b.l, b.m);
            return PairData{a.zeta + b.zeta,
                            a.n + b.n - 2,
                            a.l + b.l,
                            log_norm(a) + log_norm(b),
                            kGauntEntries + kGauntOffsets[offset],
                            kGauntEntries + kGauntOffsets[offset + 1]};
        }

        /**
         * exp(log_scale) U(a, b; m, n), U = n! sum_k (m+k)! / (k! b^(n+1-k) (a+b)^(m+k+1)):
         * the k = 0 term in logs (no overflow, with the normalisations folded in), the rest by
         * the ratio of consecutive terms. Every term is positive.
         */
        [[nodiscard]] f64 radial_u(f64 log_scale, f64 log_b, f64 log_ab, f64 ratio, int m, int n) {
            f64 term = std::exp(log_scale + kLogFactorial[m] - (n + 1) * log_b - (m + 1) * log_ab);
            f64 sum  = term;
            for (int k = 0; k < n; ++k) {
                term *= static_cast<f64>(m + k + 1) / static_cast<f64>(k + 1) * ratio;
                sum += term;
            }
            return kFactorial[n] * sum;
        }

        [[nodiscard]] f64 pair_pair(const PairData& p, const PairData& q) {
            // Angular factor per L: sum over M of G_ab^LM G_cd^LM (both lists sorted by (L, M)).
            f64  angular[2 * kOneCentreLmax + 1] = {};
            bool present[2 * kOneCentreLmax + 1] = {};
            for (const GauntEntry *i = p.begin, *j = q.begin; i != p.end && j != q.end;) {
                if (i->L < j->L || (i->L == j->L && i->M < j->M)) {
                    ++i;
                } else if (j->L < i->L || (j->L == i->L && j->M < i->M)) {
                    ++j;
                } else {
                    angular[i->L] += i->value * j->value;
                    present[i->L] = true;
                    ++i;
                    ++j;
                }
            }
            const f64 alpha  = p.alpha;
            const f64 beta   = q.alpha;
            const f64 log_a  = std::log(alpha);
            const f64 log_b  = std::log(beta);
            const f64 log_ab = std::log(alpha + beta);
            const f64 scale  = p.log_norm + q.log_norm;
            const f64 to_b   = beta / (alpha + beta);
            const f64 to_a   = alpha / (alpha + beta);
            if (p.power + q.power + 2 * kOneCentreLmax + 3 > kMaxFactorial) {
                throw std::invalid_argument("one-centre closed form: principal quantum numbers too large");
            }
            f64 total = 0.0;
            for (int big_l = 0; big_l <= std::min(p.l_sum, q.l_sum); ++big_l) {
                if (!present[big_l] || angular[big_l] == 0.0) {
                    continue;
                }
                // R^L = U(alpha, beta; Np+2+L, Nq+1-L) + U(beta, alpha; Nq+2+L, Np+1-L)
                const f64 radial = radial_u(scale, log_b, log_ab, to_b, p.power + 2 + big_l, q.power + 1 - big_l)
                                   + radial_u(scale, log_a, log_ab, to_a, q.power + 2 + big_l, p.power + 1 - big_l);
                total += 4.0 * std::numbers::pi / (2 * big_l + 1) * angular[big_l] * radial;
            }
            return total;
        }

        [[nodiscard]] f64 since_ms(std::chrono::steady_clock::time_point start) {
            return std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();
        }

    } // namespace

    f64 real_gaunt(int l1, int m1, int l2, int m2, int big_l, int big_m) {
        if (l1 < 0 || l2 < 0 || l1 > kOneCentreLmax || l2 > kOneCentreLmax || std::abs(m1) > l1
            || std::abs(m2) > l2) {
            throw std::invalid_argument("real_gaunt: (l, m) outside the precomputed table");
        }
        const int offset = harmonic_index(l1, m1) * kGauntHarmonics + harmonic_index(l2, m2);
        for (int e = kGauntOffsets[offset]; e < kGauntOffsets[offset + 1]; ++e) {
            if (kGauntEntries[e].L == big_l && kGauntEntries[e].M == big_m) {
                return kGauntEntries[e].value;
            }
        }
        return 0.0;
    }

    f64 one_centre_eri(const Sto& a, const Sto& b, const Sto& c, const Sto& d) {
        validate(a);
        validate(b);
        validate(c);
        validate(d);
        return pair_pair(make_pair(a, b), make_pair(c, d));
    }

    OneCentrePatch build_one_centre_patch(std::span<const i32> center_ids, std::span<const i16> n,
                                          std::span<const i16> l, std::span<const i16> m,
                                          std::span<const f64> zeta, std::span<const i32> pair_index_lut,
                                          usize n_pairs, usize threads) {
        const auto  start   = std::chrono::steady_clock::now();
        const usize n_basis = center_ids.size();
        if (n.size() != n_basis || l.size() != n_basis || m.size() != n_basis || zeta.size() != n_basis
            || pair_index_lut.size() != n_basis * n_basis || n_pairs != n_basis * (n_basis + 1) / 2) {
            throw std::invalid_argument("build_one_centre_patch: inconsistent basis / pair-table sizes");
        }

        vec<Sto> stos(n_basis);
        for (usize i = 0; i < n_basis; ++i) {
            stos[i] = Sto{n[i], l[i], m[i], zeta[i]};
            validate(stos[i]);
        }

        // Orbitals per centre, in orbital order.
        std::map<i32, vec<usize>> by_centre;
        for (usize i = 0; i < n_basis; ++i) {
            by_centre[center_ids[i]].push_back(i);
        }
        vec<const vec<usize>*> atoms;
        for (const auto& [centre, orbitals] : by_centre) {
            atoms.push_back(&orbitals);
        }

        // One result list per atom, filled by a small thread pool (atoms are independent).
        vec<vec<std::pair<u64, f64>>> per_atom(atoms.size());
        std::atomic<usize>            next_atom{0};
        std::exception_ptr            failure;
        std::mutex                    failure_mutex;
        const auto work = [&] {
            try {
                for (usize atom = next_atom++; atom < atoms.size(); atom = next_atom++) {
                    const vec<usize>& orbitals = *atoms[atom];
                    vec<PairData>     pair_data;
                    vec<u64>          pair_ids;
                    for (usize i = 0; i < orbitals.size(); ++i) {
                        for (usize j = i; j < orbitals.size(); ++j) {
                            const usize mu = orbitals[i];
                            const usize nu = orbitals[j];
                            const i32   id = pair_index_lut[mu * n_basis + nu];
                            if (id < 0 || static_cast<usize>(id) >= n_pairs) {
                                throw std::invalid_argument("build_one_centre_patch: pair_index_lut entry out of range");
                            }
                            pair_ids.push_back(static_cast<u64>(id));
                            pair_data.push_back(make_pair(stos[mu], stos[nu]));
                        }
                    }
                    auto& out = per_atom[atom];
                    out.reserve(pair_ids.size() * (pair_ids.size() + 1) / 2);
                    for (usize a = 0; a < pair_ids.size(); ++a) {
                        for (usize b = a; b < pair_ids.size(); ++b) {
                            u64 p = pair_ids[a];
                            u64 q = pair_ids[b];
                            if (p > q) {
                                std::swap(p, q);
                            }
                            const u64 slot = p * (2 * n_pairs - p + 1) / 2 + (q - p);
                            out.emplace_back(slot, pair_pair(pair_data[a], pair_data[b]));
                        }
                    }
                }
            } catch (...) {
                const std::lock_guard lock{failure_mutex};
                if (!failure) {
                    failure = std::current_exception();
                }
                next_atom = atoms.size();
            }
        };
        const usize pool_size =
            std::max<usize>(1, std::min<usize>(atoms.size(), threads ? threads : effective_hardware_threads()));
        if (pool_size == 1) {
            work();
        } else {
            vec<std::thread> pool;
            for (usize t = 0; t < pool_size; ++t) {
                pool.emplace_back(work);
            }
            for (auto& thread : pool) {
                thread.join();
            }
        }
        if (failure) {
            std::rethrow_exception(failure);
        }

        vec<std::pair<u64, f64>> all;
        usize                    total = 0;
        for (const auto& list : per_atom) {
            total += list.size();
        }
        all.reserve(total);
        for (auto& list : per_atom) {
            all.insert(all.end(), list.begin(), list.end());
        }
        std::ranges::sort(all, {}, &std::pair<u64, f64>::first);

        OneCentrePatch patch;
        patch.slots.reserve(all.size());
        patch.values.reserve(all.size());
        for (const auto& [slot, value] : all) {
            if (!patch.slots.empty() && patch.slots.back() == slot) {
                throw std::logic_error("build_one_centre_patch: two one-centre quartets share a packed slot");
            }
            patch.slots.push_back(slot);
            patch.values.push_back(value);
        }
        patch.evaluate_ms = since_ms(start);
        return patch;
    }

} // namespace fourier_sto
