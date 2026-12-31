/*
 * ExchangeForces on the GPU; the formulas are in exchange_forces.hpp, the steps those of PoissonSolver and
 * atom_potential(), for many orbital products at once so that nearly everything is a matrix product:
 *
 *   1. the products on every atom's shells, and their moments per shell;
 *   2. the radial solution per atom and l;
 *   3. the potentials at the points, for all points in the same interval between two shells of an atom at a time;
 *   4. their contraction with the orbitals.
 */

#include "cudax/runtime.hpp"
#include "cudax/stage_clock.cuh"
#include "cudax/stream.cuh"
#include "grid_batch.cuh"
#include "sto_dft/exchange_forces.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace sto_dft {

    namespace {

        using gpu::blocks;
        using gpu::thread_number;

        /** int |psi_i psi_j| below which a pair is left out: its part of the energy goes with the square. */
        constexpr f64 kPairCutoff = 1e-6;
        /** What the high harmonics of a potential may add up to and still be left out. */
        constexpr f64 kHarmonicCutoff = 1e-9;
        constexpr usize kGroup = 8192; // points per step of the evaluation

        struct Pair {
            i32 i, j;
        };

        /** out = sqrt(weight) |psi|. */
        __global__ void k_magnitude(u64 points, u64 orbitals, const f64* __restrict__ weight, const f64* __restrict__ psi, f64* __restrict__ out) {
            const u64 t = thread_number();
            if (t < points * orbitals) out[t] = sqrt(fabs(weight[t / orbitals])) * fabs(psi[t]);
        }

        /** The products times the atom's share of the density, in the order of the full shells. */
        __global__ void k_products(u64 points, u64 orbitals, const f64* __restrict__ psi, const f64* __restrict__ share, const i64* __restrict__ slot,
                                   const Pair* __restrict__ pairs, u64 count, f64* __restrict__ out) {
            const u64 n = thread_number();
            if (n >= points * count) return;
            const u64 p = n / count, t = n % count;
            out[slot[p] * count + t] = share[p] * psi[p * orbitals + pairs[t].i] * psi[p * orbitals + pairs[t].j];
        }

        /** The largest contribution of each degree to any of the potentials, shells x (degree + 1), by the addition theorem. */
        __global__ void k_largest(u64 shells, u64 degrees, u64 count, const f64* __restrict__ u, f64* __restrict__ out) {
            const u64 n = thread_number();
            if (n >= shells * degrees) return;
            const u64  l = n % degrees, width = degrees * degrees;
            const f64* rows    = u + (n / degrees) * width * count;
            f64        largest = 0.0;
            for (u64 t = 0; t < count; ++t) {
                f64 square = 0.0;
                for (u64 lm = l * l; lm < (l + 1) * (l + 1); ++lm) square += rows[lm * count + t] * rows[lm * count + t];
                largest = fmax(largest, square);
            }
            out[n] = sqrt(largest * (2.0 * l + 1.0) / (4.0 * 3.14159265358979323846));
        }

        /** Points x (degree + 1)^2: what takes U_lm on shell `first + step` to its part of the potential. */
        __global__ void k_evaluation(HarmonicView harmonics, RadialView radial, f64 cx, f64 cy, f64 cz, const f64* __restrict__ points,
                                     const i32* __restrict__ index, u64 count, int first, int step, int degree, f64* __restrict__ out) {
            const u64 t = thread_number();
            if (t >= count) return;
            const f64* r = points + 3 * static_cast<u64>(index[t]);
            const f64  x = r[0] - cx, y = r[1] - cy, z = r[2] - cz, distance = sqrt(x * x + y * y + z * z);
            const f64  inv = distance > 0.0 ? 1.0 / distance : 0.0;
            const RadialStencil at = radial_stencil(radial, distance, bounded_angle(radial, distance), first);
            const f64           ratio = at.ratio[step];
            f64                 power[64]; // weight x ratio^(l + 1)
            power[0] = at.weight[step] * ratio;
            for (int l = 1; l <= degree; ++l) power[l] = power[l - 1] * ratio;
            f64* row = out + t * (degree + 1) * (degree + 1);
            for_each_harmonic(harmonics, degree, x * inv, y * inv, distance > 0.0 ? z * inv : 1.0,
                              [&](int l, int m, f64 value) { row[l * l + l + m] = power[l] * value; });
        }

        __global__ void k_add_rows(u64 rows, u64 columns, const f64* __restrict__ from, const i32* __restrict__ index, f64* __restrict__ to) {
            const u64 t = thread_number();
            if (t < rows * columns) to[index[t / columns] * columns + t % columns] += from[t];
        }

        /** q_i += V_ij psi_j for the pairs, and at each point the sum of V_ij psi_i psi_j. */
        __global__ void k_contract(u64 points, u64 orbitals, const f64* __restrict__ psi, const f64* __restrict__ potential,
                                   const Pair* __restrict__ pairs, u64 count, f64* __restrict__ q, f64* __restrict__ energy) {
            const u64 p = thread_number();
            if (p >= points) return;
            const f64 *own = psi + p * orbitals, *v = potential + p * count;
            f64*       row = q + p * orbitals;
            f64        sum = 0.0;
            for (u64 t = 0; t < count; ++t) {
                const int i = pairs[t].i, j = pairs[t].j;
                row[i] += v[t] * own[j];
                if (i != j) row[j] += v[t] * own[i];
                sum += (i == j ? 1.0 : 2.0) * v[t] * own[i] * own[j];
            }
            energy[p] += sum;
        }

        /** Replaces the gradients in `basis` by 4 w (Q C^T) grad phi. */
        __global__ void k_exchange_forces(u64 count, u64 k, const f64* __restrict__ weight, const f64* __restrict__ product, f64* __restrict__ basis) {
            const u64 t = thread_number(), size = count * k;
            if (t >= size) return;
            const f64 v = 4.0 * weight[t / k] * product[t];
            for (int d = 1; d < 4; ++d) basis[d * size + t] *= v;
        }

        class CudaExchangeForces final : public ExchangeForces {
          public:
            CudaExchangeForces(ForceSetup setup, const Interaction& interaction) :
                molecule_(std::move(setup.molecule)), n_(static_cast<usize>(setup.basis.size())), atom_of_(setup.basis.atom),
                blas_(stream_.get()), basis_(setup.basis), grid_(setup.grid, setup.basis, setup.cutoff),
                solver_(setup.grid, density_partition(molecule_, *setup.grid, becke_weights_cuda), interaction) {
                const Grid&       grid   = grid_.grid;
                const GridShells& origin = grid.origin;
                harmonics_               = solver_.harmonics().view();
                radial_                  = solver_.shells().view();
                degrees_                 = static_cast<usize>(harmonics_.degree) + 1;
                shells_                  = origin.shells.size();
                per_atom_                = static_cast<usize>(radial_.count);

                a_             = gpu::upload(std::span{harmonics_.a, degrees_ * degrees_});
                b_             = gpu::upload(std::span{harmonics_.b, degrees_ * degrees_});
                angle_         = gpu::upload(std::span{radial_.angle, per_atom_});
                radius_        = gpu::upload(std::span{radial_.radius, per_atom_});
                share_         = gpu::upload(solver_.share());
                matrices_      = gpu::upload(solver_.matrices());
                for (usize rule = 0; rule < origin.rules.size(); ++rule) projection_.push_back(gpu::upload(solver_.projection(static_cast<i32>(rule))));
                vec<i64> slot(grid.size());
                for (usize p = 0; p < slot.size(); ++p)
                    slot[p] = static_cast<i64>(solver_.start()[static_cast<usize>(origin.shell[p])]) + origin.direction[p];
                slot_ = gpu::upload(slot);
                group_points();

                const usize k = grid_.plan.max_active;
                values_       = cudax::DeviceBuf<f64>(4 * gpu::kBatch * k);
                product_      = cudax::DeviceBuf<f64>(gpu::kBatch * k);
                ones_         = gpu::upload(vec<f64>(gpu::kBatch, 1.0));
                evaluation_   = cudax::DeviceBuf<f64>(kGroup * degrees_ * degrees_);

                harmonics_device_        = harmonics_;
                harmonics_device_.a      = a_.data();
                harmonics_device_.b      = b_.data();
                radial_device_           = radial_;
                radial_device_.angle     = angle_.data();
                radial_device_.radius    = radius_.data();
            }

            ExchangeGradient build(std::span<const f64> density) override {
                if (density.size() != n_ * n_) throw std::invalid_argument("the density matrix has the wrong size");
                const Orbitals     c      = occupied_orbitals(density);
                const cudaStream_t stream = stream_.get();
                const usize        size = grid_.size(), o = c.count, width = degrees_ * degrees_;
                cudax::StageClock  clock{"exchange forces"};
                const cudax::DeviceBuf<f64> orbitals = gpu::upload(c.coefficients);
                cudax::DeviceBuf<f64>       block(grid_.plan.max_active * o), psi(size * o), q(size * o), energy(size);
                for (auto* buffer : {&psi, &q, &energy}) buffer->zero();
                for (usize b = 0; b < grid_.plan.batches(); ++b) {
                    const usize k = grid_.plan.functions(b);
                    if (k == 0) continue;
                    grid_.evaluate_basis(basis_, b, stream, values_.data());
                    gather(orbitals, b, o, block);
                    blas_.multiply(false, false, grid_.plan.points(b), o, k, values_.data(), k, block.data(), o, 0.0,
                                   psi.data() + grid_.plan.start[b] * o, o);
                }
                const vec<Pair> pairs = important_pairs(psi, q, o);
                clock.lap("orbitals");

                // what one product takes: on the full shells, its moments, its solution, and at the points
                const usize full = solver_.start().back();
                const usize each = (full + 2 * shells_ * width + size + kGroup) * sizeof(f64);
                const usize free = cudax::device_info().free_bytes, spare = usize{1} << 29;
                const usize at_once = std::min(pairs.size(), free > spare ? (free - spare) / each : 0);
                if (at_once == 0 && !pairs.empty()) throw std::runtime_error("not enough GPU memory for the exchange forces");
                if (at_once != 0) {
                    cudax::DeviceBuf<f64> products(full * at_once), moments(shells_ * width * at_once), solution(shells_ * width * at_once),
                        potential(size * at_once), part(kGroup * at_once), largest(shells_ * degrees_);
                    for (usize first = 0; first < pairs.size(); first += at_once) {
                        const usize                  count = std::min(at_once, pairs.size() - first);
                        const cudax::DeviceBuf<Pair> batch = gpu::upload(std::span{pairs}.subspan(first, count));
                        products.zero();
                        k_products<<<blocks(size * count, 256), 256, 0, stream>>>(size, o, psi.data(), share_.data(), slot_.data(), batch.data(),
                                                                                 count, products.data());
                        CUDAX_CHECK(cudaGetLastError());
                        clock.lap("products");
                        project(products, count, moments);
                        clock.lap("moments");
                        solve(moments, count, solution);
                        clock.lap("radial solution");
                        evaluate(solution, count, largest, part, potential);
                        clock.lap("potentials");
                        k_contract<<<blocks(size, 256), 256, 0, stream>>>(size, o, psi.data(), potential.data(), batch.data(), count, q.data(),
                                                                         energy.data());
                        CUDAX_CHECK(cudaGetLastError());
                        CUDAX_CHECK(cudaStreamSynchronize(stream)); // `batch` is freed
                        clock.lap("contraction");
                    }
                }

                ExchangeGradient out{0.0, vec<f64>(3 * static_cast<usize>(molecule_.atoms()), 0.0)};
                CUDAX_CHECK(cudaStreamSynchronize(stream));
                const vec<f64> at_point = gpu::download(energy);
                for (usize p = 0; p < size; ++p) out.energy -= grid_.grid.weights[p] * at_point[p];

                const usize           total = grid_.plan.active.size();
                cudax::DeviceBuf<f64> of_function(3 * total);
                for (usize b = 0; b < grid_.plan.batches(); ++b) {
                    const usize count = grid_.plan.points(b), k = grid_.plan.functions(b), first = grid_.plan.start[b];
                    if (k == 0) continue;
                    grid_.evaluate_basis(basis_, b, stream, values_.data());
                    gather(orbitals, b, o, block);
                    blas_.multiply(false, true, count, k, o, q.data() + first * o, o, block.data(), o, 0.0, product_.data(), k);
                    k_exchange_forces<<<blocks(count * k, 256), 256, 0, stream>>>(count, k, grid_.weights.data() + first, product_.data(), values_.data());
                    CUDAX_CHECK(cudaGetLastError());
                    for (usize d = 0; d < 3; ++d)
                        blas_.sum_rows(count, k, values_.data() + (d + 1) * count * k, ones_.data(),
                                       of_function.data() + d * total + grid_.plan.active_offset[b]);
                }
                CUDAX_CHECK(cudaStreamSynchronize(stream));
                const vec<f64> functions = gpu::download(of_function);
                for (usize i = 0; i < total; ++i)
                    for (usize d = 0; d < 3; ++d)
                        out.gradient[3 * static_cast<usize>(atom_of_[static_cast<usize>(grid_.plan.active[i])]) + d] += functions[d * total + i];
                clock.lap("functions");
                return out;
            }

          private:
            /** Points of the grid that lie between the same shells of an atom. */
            struct Group {
                usize atom, begin, count; // the points: in index_
                int   first;              // of the shells to interpolate
            };

            void group_points() {
                const usize size = grid_.size(), atoms = static_cast<usize>(molecule_.atoms());
                vec<i32>    index(atoms * size);
                for (usize a = 0; a < atoms; ++a) {
                    const f64* c = molecule_.coordinates.data() + 3 * a;
                    vec<i32>   first(size);
#pragma omp parallel for schedule(static)
                    for (i64 p = 0; p < static_cast<i64>(size); ++p) {
                        const f64* r = grid_.grid.points.data() + 3 * p;
                        first[static_cast<usize>(p)] = stencil_start(radial_, bounded_angle(radial_, std::sqrt((r[0] - c[0]) * (r[0] - c[0])
                                                                        + (r[1] - c[1]) * (r[1] - c[1]) + (r[2] - c[2]) * (r[2] - c[2]))));
                    }
                    vec<usize> begin(per_atom_ + 1, a * size); // a counting sort
                    for (const i32 f : first) ++begin[static_cast<usize>(f) + 1];
                    for (usize f = 0; f < per_atom_; ++f) begin[f + 1] += begin[f] - a * size;
                    for (usize f = 0; f < per_atom_; ++f)
                        for (usize at = begin[f]; at < begin[f + 1]; at += kGroup)
                            groups_.push_back({a, at, std::min(kGroup, begin[f + 1] - at), static_cast<int>(f)});
                    for (usize p = 0; p < size; ++p) index[begin[static_cast<usize>(first[p])]++] = static_cast<i32>(p);
                }
                index_ = gpu::upload(index);
            }

            void gather(const cudax::DeviceBuf<f64>& orbitals, usize b, usize o, cudax::DeviceBuf<f64>& block) {
                const usize k = grid_.plan.functions(b);
                gpu::k_gather_rows<<<blocks(k * o, 256), 256, 0, stream_.get()>>>(orbitals.data(), o, grid_.functions(b), k, block.data());
                CUDAX_CHECK(cudaGetLastError());
            }

            /** `scratch`: like psi; zeroed again. */
            vec<Pair> important_pairs(const cudax::DeviceBuf<f64>& psi, cudax::DeviceBuf<f64>& scratch, usize o) {
                const usize size = grid_.size();
                k_magnitude<<<blocks(size * o, 256), 256, 0, stream_.get()>>>(size, o, grid_.weights.data(), psi.data(), scratch.data());
                CUDAX_CHECK(cudaGetLastError());
                cudax::DeviceBuf<f64> device(o * o);
                blas_.multiply(true, false, o, o, size, scratch.data(), o, scratch.data(), o, 0.0, device.data(), o);
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                scratch.zero();
                const vec<f64> overlap = gpu::download(device);
                vec<Pair>      pairs;
                for (usize i = 0; i < o; ++i)
                    for (usize j = 0; j <= i; ++j)
                        if (overlap[i * o + j] > kPairCutoff) pairs.push_back({static_cast<i32>(i), static_cast<i32>(j)});
                return pairs;
            }

            /** moments, solution: shells x (degree + 1)^2 x products. */
            void project(const cudax::DeviceBuf<f64>& products, usize count, cudax::DeviceBuf<f64>& moments) {
                const GridShells& origin = grid_.grid.origin;
                const usize       width  = degrees_ * degrees_;
                CUDAX_CHECK(cudaMemsetAsync(moments.data(), 0, moments.size_bytes(), stream_.get()));
                for (usize s = 0; s < shells_; ++s) {
                    if (solver_.stand_in()[s] >= 0) continue;
                    const usize        rule  = static_cast<usize>(origin.shells[s].rule);
                    const AngularRule& on    = origin.rules[rule];
                    const usize        rows  = static_cast<usize>(expansion_degree(on)) + 1;
                    blas_.multiply(true, false, rows * rows, count, on.size(), projection_[rule].data(), width,
                                   products.data() + solver_.start()[s] * count, count, 0.0, moments.data() + s * width * count, count);
                }
                for (usize s = 0; s < shells_; ++s)
                    if (const i32 from = solver_.stand_in()[s]; from >= 0)
                        CUDAX_CHECK(cudaMemcpyAsync(moments.data() + s * width * count, moments.data() + static_cast<usize>(from) * width * count,
                                                    count * sizeof(f64), cudaMemcpyDeviceToDevice, stream_.get()));
            }

            void solve(const cudax::DeviceBuf<f64>& moments, usize count, cudax::DeviceBuf<f64>& solution) {
                const usize width = degrees_ * degrees_;
                for (usize a = 0; a < shells_ / per_atom_; ++a)
                    for (usize l = 0; l < degrees_; ++l) {
                        const usize at = (a * per_atom_ * width + l * l) * count;
                        blas_.multiply(false, false, per_atom_, (2 * l + 1) * count, per_atom_, matrices_.data() + l * per_atom_ * per_atom_, per_atom_,
                                       moments.data() + at, width * count, 0.0, solution.data() + at, width * count);
                    }
            }

            void evaluate(const cudax::DeviceBuf<f64>& solution, usize count, cudax::DeviceBuf<f64>& largest, cudax::DeviceBuf<f64>& part,
                          cudax::DeviceBuf<f64>& potential) {
                const cudaStream_t stream = stream_.get();
                const usize        width  = degrees_ * degrees_;
                k_largest<<<blocks(shells_ * degrees_, 64), 64, 0, stream>>>(shells_, degrees_, count, solution.data(), largest.data());
                CUDAX_CHECK(cudaGetLastError());
                CUDAX_CHECK(cudaStreamSynchronize(stream));
                const vec<f64> size = gpu::download(largest);
                vec<int>       degree(shells_, 0);
                for (usize s = 0; s < shells_; ++s) {
                    f64 rest = 0.0;
                    for (usize l = degrees_ - 1; l > 0; --l) {
                        rest += size[s * degrees_ + l];
                        if (rest > kHarmonicCutoff) {
                            degree[s] = static_cast<int>(l);
                            break;
                        }
                    }
                }
                CUDAX_CHECK(cudaMemsetAsync(potential.data(), 0, potential.size_bytes(), stream));
                for (const Group& g : groups_) {
                    const f64* c     = molecule_.coordinates.data() + 3 * g.atom;
                    const i32* index = index_.data() + g.begin;
                    for (int step = 0; step < kStencil; ++step) {
                        const usize s    = g.atom * per_atom_ + static_cast<usize>(g.first + step);
                        const usize rows = static_cast<usize>(degree[s] + 1) * static_cast<usize>(degree[s] + 1);
                        k_evaluation<<<blocks(g.count, 128), 128, 0, stream>>>(harmonics_device_, radial_device_, c[0], c[1], c[2], grid_.points.data(), index,
                                                                              g.count, g.first, step, degree[s], evaluation_.data());
                        CUDAX_CHECK(cudaGetLastError());
                        blas_.multiply(false, false, g.count, count, rows, evaluation_.data(), rows, solution.data() + s * width * count, count,
                                       step == 0 ? 0.0 : 1.0, part.data(), count);
                    }
                    k_add_rows<<<blocks(g.count * count, 256), 256, 0, stream>>>(g.count, count, part.data(), index, potential.data());
                    CUDAX_CHECK(cudaGetLastError());
                }
            }

            Molecule                   molecule_;
            usize                      n_;
            vec<i32>                   atom_of_; // of each function
            cudax::Stream              stream_;
            gpu::Blas                  blas_;
            gpu::DeviceBasis           basis_;
            gpu::DeviceGrid            grid_;
            PoissonSolver              solver_;
            HarmonicView               harmonics_, harmonics_device_;
            RadialView                 radial_, radial_device_;
            usize                      degrees_ = 0, shells_ = 0, per_atom_ = 0; // l = 0 .. degree; shells in all and per atom
            vec<Group>                 groups_;
            cudax::DeviceBuf<i32>      index_; // atoms x points
            cudax::DeviceBuf<i64>      slot_;  // where a point is on the full shells
            vec<cudax::DeviceBuf<f64>> projection_;
            cudax::DeviceBuf<f64>      a_, b_, angle_, radius_, share_, matrices_, values_, product_, ones_, evaluation_;
        };

    } // namespace

    std::unique_ptr<ExchangeForces> make_cuda_exchange_forces(ForceSetup setup, const Interaction& interaction) {
        return std::make_unique<CudaExchangeForces>(std::move(setup), interaction);
    }

} // namespace sto_dft
