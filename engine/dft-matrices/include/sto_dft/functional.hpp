#pragma once

/* The supported exchange-correlation functionals, evaluated with Libxc. */

#include "types.hpp"

#include <memory>
#include <span>
#include <string>
#include <string_view>

struct xc_func_type;

namespace sto_dft {

    class Functional {
      public:
        /**
         * `name`: one of functional_names(). `on_device`: the parts() live in
         * GPU memory, for the CUDA engine; evaluate() then does not work. `spins`: 1 for closed shells,
         * where only the total density counts, 2 for separate densities of alpha and beta electrons.
         */
        explicit Functional(std::string_view name, bool on_device = false, int spins = 1);
        ~Functional();
        Functional(Functional&&) noexcept;
        Functional& operator=(Functional&&) noexcept;

        [[nodiscard]] const std::string& name() const noexcept { return name_; }
        [[nodiscard]] bool               needs_tau() const noexcept { return needs_tau_; }
        [[nodiscard]] usize              spins() const noexcept { return spins_; }
        /** Values of sigma per point: |grad rho|^2, or the products aa, ab, bb of the two gradients. */
        [[nodiscard]] usize sigmas() const noexcept { return spins_ == 1 ? 1 : 3; }

        /** Exact exchange: a_full K[1/r12] + a_long K[erf(omega r12)/r12]. */
        [[nodiscard]] f64 full_range_exchange() const noexcept { return full_range_; }
        [[nodiscard]] f64 long_range_exchange() const noexcept { return long_range_; }
        [[nodiscard]] f64 omega() const noexcept { return omega_; }

        /** VV10 nonlocal correlation. */
        [[nodiscard]] bool has_vv10() const noexcept { return vv10_b_ > 0.0; }
        [[nodiscard]] f64  vv10_b() const noexcept { return vv10_b_; }
        [[nodiscard]] f64  vv10_c() const noexcept { return vv10_c_; }

        /**
         * Energy per electron and derivatives at each point: one value of exc, spins() of rho and tau,
         * sigmas() of sigma, next to each other. tau = 1/2 sum_i |grad psi_i|^2 over the electrons of a spin
         * (closed shell: over all). tau and vtau may be empty when needs_tau() is false. Points below
         * Libxc's own density threshold give zeros.
         */
        void evaluate(std::span<const f64> rho, std::span<const f64> sigma, std::span<const f64> tau, std::span<f64> exc,
                      std::span<f64> vrho, std::span<f64> vsigma, std::span<f64> vtau) const;

        /** The Libxc functionals whose sum this is. */
        [[nodiscard]] const vec<std::unique_ptr<xc_func_type>>& parts() const noexcept { return parts_; }

      private:
        void release() noexcept;

        std::string                        name_;
        vec<std::unique_ptr<xc_func_type>> parts_;
        bool                               needs_tau_ = false;
        usize                              spins_     = 1;
        f64 full_range_ = 0.0, long_range_ = 0.0, omega_ = 0.0, vv10_b_ = 0.0, vv10_c_ = 0.0;
    };

    /** pbe, pbe0, b3lyp, r2scan, wb97m-v. */
    [[nodiscard]] std::span<const std::string_view> functional_names();

    /** Version string of the Libxc in use. */
    [[nodiscard]] std::string libxc_version();

} // namespace sto_dft
