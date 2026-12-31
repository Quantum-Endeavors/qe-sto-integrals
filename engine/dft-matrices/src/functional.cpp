#include "sto_dft/functional.hpp"

#include <xc.h>

#include <algorithm>
#include <array>
#include <stdexcept>

namespace sto_dft {

    namespace {

        struct Recipe {
            std::string_view name;
            const char*      parts[2]; // Libxc names, summed
        };

        // B3LYP is Gaussian's (VWN's RPA fit), which is also what PySCF calls b3lyp.
        constexpr Recipe kRecipes[] = {
            {"pbe", {"gga_x_pbe", "gga_c_pbe"}},
            {"pbe0", {"hyb_gga_xc_pbeh", nullptr}},
            {"b3lyp", {"hyb_gga_xc_b3lyp", nullptr}},
            {"r2scan", {"mgga_x_r2scan", "mgga_c_r2scan"}},
            {"wb97m-v", {"hyb_mgga_xc_wb97m_v", nullptr}},
        };

        constexpr auto kNames = [] {
            std::array<std::string_view, std::size(kRecipes)> names;
            for (usize i = 0; i < names.size(); ++i) names[i] = kRecipes[i].name;
            return names;
        }();

        constexpr usize kChunk = 256; // points per Libxc call

        bool is_meta(const xc_func_type& f) {
            return f.info->family == XC_FAMILY_MGGA || f.info->family == XC_FAMILY_HYB_MGGA;
        }

    } // namespace

    std::span<const std::string_view> functional_names() { return kNames; }

    std::string libxc_version() { return xc_version_string(); }

    Functional::Functional(std::string_view name, bool on_device, int spins) : name_(name), spins_(static_cast<usize>(spins)) {
        if (spins != 1 && spins != 2) throw std::invalid_argument("a functional is for one or two spin densities");
        const auto* recipe = std::ranges::find(kRecipes, name, &Recipe::name);
        if (recipe == std::end(kRecipes)) {
            std::string known;
            for (const auto n : kNames) known += (known.empty() ? "" : ", ") + std::string{n};
            throw std::invalid_argument("unknown functional '" + name_ + "' (" + known + ")");
        }
        for (const char* part : recipe->parts) {
            if (part == nullptr) continue;
            auto      f     = std::make_unique<xc_func_type>();
            const int flags = on_device ? XC_FLAGS_ON_DEVICE : XC_FLAGS_ON_HOST;
            const int id    = xc_functional_get_number(part);
            if (id <= 0 || xc_func_init_flags(f.get(), id, spins == 1 ? XC_UNPOLARIZED : XC_POLARIZED, flags) != 0) {
                release();
                throw std::runtime_error("this Libxc has no functional '" + std::string{part} + "'");
            }
            parts_.push_back(std::move(f));
            const xc_func_type& func = *parts_.back();
            needs_tau_               = needs_tau_ || is_meta(func);
            if ((func.info->flags & (XC_FLAGS_HYB_CAMY | XC_FLAGS_HYB_LCY)) != 0) {
                release();
                throw std::runtime_error("unsupported hybrid form in '" + std::string{part} + "'");
            }
            // Libxc: alpha K[1/r] + beta K[erfc(omega r)/r]; a global hybrid has beta = 0
            f64 alpha = 0.0, beta = 0.0, omega = 0.0;
            xc_hyb_cam_coef(&func, &omega, &alpha, &beta);
            full_range_ += alpha + beta;
            if (beta != 0.0) {
                long_range_ -= beta;
                omega_ = omega;
            }
            if ((func.info->flags & XC_FLAGS_VV10) != 0) xc_nlc_coef(&func, &vv10_b_, &vv10_c_);
        }
    }

    void Functional::release() noexcept {
        for (auto& f : parts_) xc_func_end(f.get());
        parts_.clear();
    }

    Functional::~Functional() { release(); }
    Functional::Functional(Functional&&) noexcept = default;
    Functional& Functional::operator=(Functional&& other) noexcept {
        if (this != &other) {
            release();
            name_      = std::move(other.name_);
            parts_     = std::move(other.parts_);
            needs_tau_ = other.needs_tau_;
            spins_     = other.spins_;
            full_range_ = other.full_range_;
            long_range_ = other.long_range_;
            omega_      = other.omega_;
            vv10_b_     = other.vv10_b_;
            vv10_c_     = other.vv10_c_;
        }
        return *this;
    }

    void Functional::evaluate(std::span<const f64> rho, std::span<const f64> sigma, std::span<const f64> tau,
                              std::span<f64> exc, std::span<f64> vrho, std::span<f64> vsigma, std::span<f64> vtau) const {
        const usize spins = spins_, sigmas = this->sigmas();
        const i64   chunks = static_cast<i64>((exc.size() + kChunk - 1) / kChunk);
#pragma omp parallel for schedule(dynamic, 16)
        for (i64 c = 0; c < chunks; ++c) {
            const usize first = static_cast<usize>(c) * kChunk, n = std::min(kChunk, exc.size() - first);
            f64         e[kChunk], vr[2 * kChunk], vs[3 * kChunk], vt[2 * kChunk];
            const auto  clear = [&](std::span<f64> v, usize width) { std::ranges::fill(v.subspan(first * width, n * width), 0.0); };
            const auto  add   = [&](std::span<f64> v, usize width, const f64* part) {
                for (usize i = 0; i < n * width; ++i) v[first * width + i] += part[i];
            };
            clear(exc, 1);
            clear(vrho, spins);
            clear(vsigma, sigmas);
            if (needs_tau_) clear(vtau, spins);
            for (const auto& f : parts_) {
                const bool meta = is_meta(*f);
                const f64 *r = rho.data() + first * spins, *s = sigma.data() + first * sigmas;
                if (meta)
                    xc_mgga_exc_vxc(f.get(), n, r, s, nullptr, tau.data() + first * spins, e, vr, vs, nullptr, vt);
                else
                    xc_gga_exc_vxc(f.get(), n, r, s, e, vr, vs);
                add(exc, 1, e);
                add(vrho, spins, vr);
                add(vsigma, sigmas, vs);
                if (meta) add(vtau, spins, vt);
            }
        }
    }

} // namespace sto_dft
