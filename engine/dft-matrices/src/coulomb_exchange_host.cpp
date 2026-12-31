#include "sto_dft/packed_eri.hpp"

#include <algorithm>
#include <functional>

namespace sto_dft {

    namespace {

        class HostCoulombExchange final : public CoulombExchange {
          public:
            explicit HostCoulombExchange(const EriSource& source) : n_(source.functions), values_(source.size()) {
                source.read(0, values_);
            }

            void build(std::span<const f64> density, std::span<f64> coulomb, std::span<f64> exchange) override {
                const bool   want_j = !coulomb.empty(), want_k = !exchange.empty();
                const usize  n = n_, nn = n * n;
                const f64*   d = density.data();
                vec<f64>     j_sum(want_j ? nn : 0, 0.0), k_sum(want_k ? nn : 0, 0.0);
#pragma omp parallel
                {
                    vec<f64> j(j_sum.size(), 0.0), k(k_sum.size(), 0.0);
#pragma omp for schedule(dynamic)
                    for (i64 a = 0; a < static_cast<i64>(n); ++a)
                        for (usize mu = static_cast<usize>(a), nu = 0; nu <= mu; ++nu) {
                            const u64  p   = pair_index(mu, nu);
                            const f64* row = values_.data() + pair_index(p, 0);
                            for (usize lam = 0; lam <= mu; ++lam) {
                                const usize last = lam == mu ? nu : lam;
                                for (usize sig = 0; sig <= last; ++sig, ++row) {
                                    // each distinct permutation of (mu nu|lam sig) once, through symmetry
                                    // factors; the results are symmetrized below
                                    f64 v = *row;
                                    if (mu == nu) v *= 0.5;
                                    if (lam == sig) v *= 0.5;
                                    if (mu == lam && nu == sig) v *= 0.5;
                                    if (want_j) {
                                        j[mu * n + nu] += 4.0 * v * d[lam * n + sig];
                                        j[lam * n + sig] += 4.0 * v * d[mu * n + nu];
                                    }
                                    if (want_k) {
                                        k[mu * n + lam] += 2.0 * v * d[nu * n + sig];
                                        k[mu * n + sig] += 2.0 * v * d[nu * n + lam];
                                        k[nu * n + lam] += 2.0 * v * d[mu * n + sig];
                                        k[nu * n + sig] += 2.0 * v * d[mu * n + lam];
                                    }
                                }
                            }
                        }
#pragma omp critical(sto_dft_coulomb_exchange)
                    {
                        std::ranges::transform(j_sum, j, j_sum.begin(), std::plus{});
                        std::ranges::transform(k_sum, k, k_sum.begin(), std::plus{});
                    }
                }
                symmetrize(j_sum, coulomb);
                symmetrize(k_sum, exchange);
            }

            [[nodiscard]] usize functions() const noexcept override { return n_; }
            [[nodiscard]] u64   resident() const noexcept override { return values_.size(); }
            [[nodiscard]] usize device_bytes() const noexcept override { return values_.size() * sizeof(f64); }

          private:
            void symmetrize(const vec<f64>& half, std::span<f64> out) const {
                if (out.empty()) return;
                for (usize i = 0; i < n_; ++i)
                    for (usize j = 0; j < n_; ++j) out[i * n_ + j] = 0.5 * (half[i * n_ + j] + half[j * n_ + i]);
            }

            usize    n_;
            vec<f64> values_;
        };

    } // namespace

    EriShare share_device_memory(usize total, const EriSource& first, const EriSource& second) {
        constexpr usize kStreaming = usize{1} << 30; // more buffer than this does not make streaming faster
        const usize     one = first.size() * sizeof(f64), two = second.size() * sizeof(f64);
        if (one + two <= total) return {one, two};
        const usize kept = std::min({two, kStreaming, total / 2});
        const usize head = std::min(one, total - kept);
        return {head, std::min(two, total - head)};
    }

    std::unique_ptr<CoulombExchange> make_host_coulomb_exchange(const EriSource& source) {
        return std::make_unique<HostCoulombExchange>(source);
    }

} // namespace sto_dft
