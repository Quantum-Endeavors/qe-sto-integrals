/*
 * CoulombGrid with the potential evaluated on the GPU. Expanding the density and solving for every (l, m) is a
 * few matrix products, which stay on the host; nearly all the work is the sum over atoms and harmonics at
 * every point.
 */

#include "cudax/stream.cuh"
#include "grid_batch.cuh"
#include "sto_dft/coulomb_grid.hpp"
#include "sto_dft/grid_potential.hpp"

namespace sto_dft {

    namespace {

        __global__ void k_potential(HarmonicView harmonics, RadialView radial, int atoms, const f64* __restrict__ centers,
                                    const f64* __restrict__ u, const i32* __restrict__ degree, const f64* __restrict__ points, u64 first,
                                    u64 count, f64* __restrict__ out) {
            const u64 t = gpu::thread_number();
            if (t >= count) return;
            const f64* r         = points + 3 * (first + t);
            const i64  per_atom  = static_cast<i64>(harmonics.degree + 1) * (harmonics.degree + 1) * radial.count;
            f64        potential = 0.0;
            for (int a = 0; a < atoms; ++a)
                potential += atom_potential(harmonics, radial, u + a * per_atom, degree + static_cast<i64>(a) * radial.count,
                                            r[0] - centers[3 * a], r[1] - centers[3 * a + 1], r[2] - centers[3 * a + 2]);
            out[first + t] = potential;
        }

        class CudaCoulombGrid final : public CoulombGrid {
          public:
            CudaCoulombGrid(const Molecule& molecule, std::shared_ptr<const Grid> grid) :
                solver_(grid, density_partition(molecule, *grid, becke_weights_cuda)), harmonics_(solver_.harmonics().view()),
                radial_(solver_.shells().view()), centers_(gpu::upload(molecule.coordinates)), points_(gpu::upload(grid->points)),
                a_(gpu::upload(std::span{harmonics_.a, table_size()})), b_(gpu::upload(std::span{harmonics_.b, table_size()})),
                angle_(gpu::upload(std::span{radial_.angle, static_cast<usize>(radial_.count)})),
                radius_(gpu::upload(std::span{radial_.radius, static_cast<usize>(radial_.count)})), potential_(grid->size()) {
                harmonics_.a   = a_.data();
                harmonics_.b   = b_.data();
                radial_.angle  = angle_.data();
                radial_.radius = radius_.data();
            }

            void build(std::span<const f64> density, std::span<f64> potential) override {
                constexpr usize                  kPoints   = usize{1} << 16; // per launch: keeps single kernels short
                const PotentialExpansion         expansion = solver_.solve(density);
                const cudax::DeviceBuf<f64>      u         = gpu::upload(expansion.u);
                const cudax::DeviceBuf<i32>      degree    = gpu::upload(expansion.degree);
                for (usize first = 0; first < potential_.size(); first += kPoints) {
                    const usize count = std::min(kPoints, potential_.size() - first);
                    k_potential<<<gpu::blocks(count, 128), 128, 0, stream_.get()>>>(harmonics_, radial_, solver_.atoms(), centers_.data(), u.data(),
                                                                                  degree.data(), points_.data(), first, count, potential_.data());
                    CUDAX_CHECK(cudaGetLastError());
                }
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                potential_.copy_to_host(potential);
            }

          private:
            [[nodiscard]] usize table_size() const noexcept { return static_cast<usize>(harmonics_.degree + 1) * static_cast<usize>(harmonics_.degree + 1); }

            PoissonSolver         solver_;
            HarmonicView          harmonics_;
            RadialView            radial_;
            cudax::DeviceBuf<f64> centers_, points_, a_, b_, angle_, radius_, potential_;
            cudax::Stream         stream_;
        };

    } // namespace

    std::unique_ptr<CoulombGrid> make_cuda_coulomb_grid(const Molecule& molecule, std::shared_ptr<const Grid> grid) {
        return std::make_unique<CudaCoulombGrid>(molecule, std::move(grid));
    }

} // namespace sto_dft
