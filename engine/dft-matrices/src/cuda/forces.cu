/*
 * GridForces on the GPU; the formulas are in force_math.hpp and forces_host.cpp. Per batch one matrix product
 * gives X_i and its derivatives; then every function at every point contributes to its own atom and, with the
 * opposite sign, to the atom the point belongs to. Both sums are matrix-vector products: no atomics.
 */

#include "cudax/stage_clock.cuh"
#include "cudax/stream.cuh"
#include "grid_batch.cuh"
#include "sto_dft/force_math.hpp"
#include "sto_dft/forces.hpp"
#include "sto_dft/grid_math.hpp"
#include "sto_dft/spin_density.hpp"
#include "sto_dft/vv10_math.hpp"

#include <algorithm>
#include <stdexcept>

namespace sto_dft {

    namespace {

        using gpu::blocks;
        using gpu::thread_number;

        /** Points of one launch of k_weight_gradient; each has a gradient of its own to add to. */
        constexpr usize kWeightThreads = 16384;

        /** Replaces the gradients in `basis` by the forces of the functional, those in `product` by the electrostatic ones. */
        __global__ void k_function_forces(BasisView view, const f64* __restrict__ points, u64 count, const i32* __restrict__ active, u64 k,
                                          const f64* __restrict__ weight, const f64* __restrict__ vrho, const f64* __restrict__ vtau,
                                          const f64* __restrict__ flux, const f64* __restrict__ electrostatic,
                                          f64* __restrict__ basis, f64* __restrict__ product) {
            const u64 t = thread_number(), size = count * k;
            if (t >= size) return;
            const u64  p = t / k;
            ForcePoint point{weight[p], vrho[p], vtau != nullptr ? vtau[p] : 0.0, {}, electrostatic != nullptr ? electrostatic[p] : 0.0};
            for (int d = 0; d < 3; ++d) point.g[d] = flux[3 * p + d];
            const f64 x[4] = {product[t], product[size + t], product[2 * size + t], product[3 * size + t]};
            const f64 g[3] = {basis[size + t], basis[2 * size + t], basis[3 * size + t]};
            const FunctionForce v = function_force(view, active[t % k], points + 3 * p, x, g, point);
            for (int d = 0; d < 3; ++d) {
                basis[(d + 1) * size + t]   = v.functional[d];
                product[(d + 1) * size + t] = v.electrostatic[d];
            }
        }

        /** sums: kWeightThreads x atoms x 3, scratch: kWeightThreads x atoms x 2. */
        __global__ void k_weight_gradient(int atoms, const f64* __restrict__ centers, const f64* __restrict__ inverse,
                                          const f64* __restrict__ adjust, const f64* __restrict__ points, const i32* __restrict__ owner,
                                          const f64* __restrict__ factor, u64 first, u64 count, f64* __restrict__ scratch, f64* __restrict__ sums) {
            const u64 t = thread_number();
            if (t >= count) return;
            const u64  p = first + t;
            const f64* r = points + 3 * p;
            add_becke_weight_gradient(atoms, centers, inverse, adjust, owner[p], r[0], r[1], r[2], factor[p], scratch + 2 * atoms * t,
                                      sums + 3 * atoms * t);
        }

        constexpr int kTile = 256; // points per tile = threads per block
        /** From this distance (bohr) on in single precision, as in the energy's sum. */
        constexpr f64 kSinglePrecisionDistance = 4.0;

        struct Box {
            f64 lower[3], upper[3];
        };

        __device__ inline bool far_apart(const Box& a, const Box& b) {
            f64 sum = 0.0;
            for (int d = 0; d < 3; ++d) {
                const f64 gap = fmax(0.0, fmax(a.lower[d] - b.upper[d], b.lower[d] - a.upper[d]));
                sum += gap * gap;
            }
            return sum > kSinglePrecisionDistance * kSinglePrecisionDistance;
        }

        template<typename T>
        __device__ void add_tile(const T (&tile)[6][kTile], int size, const f64 (&own)[5], f64 (&sum)[3]) {
            const T x = own[0], y = own[1], z = own[2], w0 = own[3], k = own[4];
            T       part[3] = {0, 0, 0};
            for (int j = 0; j < size; ++j) {
                const T dx = x - tile[0][j], dy = y - tile[1][j], dz = z - tile[2][j];
                const T slope = vv10_pair_slope<T>(dx * dx + dy * dy + dz * dz, w0, k, tile[3][j], tile[4][j], tile[5][j]);
                part[0] += slope * dx;
                part[1] += slope * dy;
                part[2] += slope * dz;
            }
            for (int d = 0; d < 3; ++d) sum[d] += part[d];
        }

        /** Sources, six arrays of `count`: x, y, z, w0, k, weight x rho. sums: 3 x count. */
        __global__ void k_vv10_forces(u64 count, const f64* __restrict__ source, const Box* __restrict__ boxes, u64 source_begin,
                                      u64 source_end, f64* __restrict__ sums) {
            __shared__ union {
                f64 wide[6][kTile];
                f32 narrow[6][kTile];
            } tile;
            const u64  t      = thread_number();
            const bool active = t < count;
            f64        own[5] = {}, sum[3] = {};
            if (active)
                for (int d = 0; d < 5; ++d) own[d] = source[d * count + t];
            const Box box = boxes[blockIdx.x];
            for (u64 begin = source_begin; begin < source_end; begin += kTile) {
                const int  size   = static_cast<int>(source_end - begin < kTile ? source_end - begin : kTile);
                const bool single = far_apart(box, boxes[begin / kTile]);
                __syncthreads();
                if (static_cast<int>(threadIdx.x) < size)
                    for (int d = 0; d < 6; ++d) {
                        const f64 value = source[d * count + begin + threadIdx.x];
                        if (single)
                            tile.narrow[d][threadIdx.x] = static_cast<f32>(value);
                        else
                            tile.wide[d][threadIdx.x] = value;
                    }
                __syncthreads();
                if (!active) continue;
                if (single)
                    add_tile<f32>(tile.narrow, size, own, sum);
                else
                    add_tile<f64>(tile.wide, size, own, sum);
            }
            if (active)
                for (int d = 0; d < 3; ++d) sums[d * count + t] += source[5 * count + t] * sum[d];
        }

        class CudaGridForces final : public GridForces {
          public:
            CudaGridForces(ForceSetup setup, std::shared_ptr<const Functional> functional) :
                molecule_(std::move(setup.molecule)), functional_(std::move(functional)), n_(static_cast<usize>(setup.basis.size())),
                atom_of_(setup.basis.atom), blas_(stream_.get()), basis_(setup.basis), semilocal_(std::move(setup.grid), setup.basis, setup.cutoff) {
                if (functional_->has_vv10()) {
                    if (!setup.nonlocal) throw std::invalid_argument("this functional needs the nonlocal grid");
                    nonlocal_ = std::make_unique<gpu::DeviceGrid>(std::move(setup.nonlocal), setup.basis, setup.cutoff);
                }
                const usize k = std::max(semilocal_.plan.max_active, nonlocal_ ? nonlocal_->plan.max_active : 0);
                values_       = cudax::DeviceBuf<f64>(4 * gpu::kBatch * k);
                product_      = cudax::DeviceBuf<f64>(4 * gpu::kBatch * k);
                block_        = cudax::DeviceBuf<f64>(k * k);
                ones_         = gpu::upload(vec<f64>(std::max(gpu::kBatch, k), 1.0));
            }

            GridGradient build(std::span<const f64> density, const GridFields& semilocal, const GridFields* nonlocal) override {
                const usize       values = 3 * static_cast<usize>(molecule_.atoms());
                GridGradient      out{vec<f64>(values, 0.0), vec<f64>(values, 0.0)};
                cudax::StageClock clock{"forces"};
                const usize       spins = semilocal.channels.size();

                const Grid& grid      = semilocal_.grid;
                vec<f64>    potential = semilocal.coulomb;
                if (potential.empty()) {
                    potential.resize(grid.size());
                    make_cuda_coulomb_grid(molecule_, semilocal_.owner)->build(semilocal.rho, potential);
                    clock.lap("coulomb");
                }
                const vec<f64> nuclei = nuclear_potential(molecule_, grid);
                for (usize p = 0; p < potential.size(); ++p) potential[p] += nuclei[p];
                for (usize s = 0; s < spins; ++s) add_functions(semilocal_, semilocal.channels[s], of_spin(density, spins, s), potential, out);
                clock.lap("functions");
                add_nuclear_field_gradient(molecule_, grid, semilocal.gradient, out.electrostatic);
                clock.lap("nuclei");
                vec<f64> energy(grid.size());
                for (usize p = 0; p < energy.size(); ++p) energy[p] = semilocal.exc[p] * semilocal.rho[p];
                add_weight_gradient(semilocal_, energy, out.functional);
                clock.lap("weights");
                if (!nonlocal_) return out;

                add_functions(*nonlocal_, nonlocal->channels[0], total_density(density, spins), {}, out);
                const f64 beta = vv10_beta(functional_->vv10_b());
                energy.assign(nonlocal_->size(), 0.0);
                for (usize p = 0; p < energy.size(); ++p)
                    if (nonlocal->rho[p] > kVv10DensityFloor) energy[p] = nonlocal->rho[p] * (2.0 * nonlocal->exc[p] - beta);
                add_weight_gradient(*nonlocal_, energy, out.functional);
                add_pairs(nonlocal_->grid, *nonlocal, out.functional);
                clock.lap("vv10");
                return out;
            }

            vec<f64> nuclear_operators(std::span<const f64> p, std::span<const f64> q) override {
                return nuclear_operator_gradient(
                    molecule_, semilocal_.grid, nuclear_potential(molecule_, semilocal_.grid), p, q,
                    [this](const GridChannel& channel, std::span<const f64> density, std::span<f64> gradient, vec<f64>& of_point) {
                        GridGradient out{vec<f64>(gradient.size(), 0.0), vec<f64>(gradient.size(), 0.0)};
                        add_functions(semilocal_, channel, density, {}, out, &of_point);
                        for (usize i = 0; i < gradient.size(); ++i) gradient[i] += out.functional[i];
                    });
            }

          private:
            /** For one density and the derivatives with respect to it. No potential: no electrostatics. With `of_point`
                (points x 3) the points stay where they are and the sum over the functions is added there. */
            void add_functions(const gpu::DeviceGrid& g, const GridChannel& channel, std::span<const f64> density,
                               std::span<const f64> potential, GridGradient& out, vec<f64>* of_point = nullptr) {
                const cudaStream_t          stream = stream_.get();
                const cudax::DeviceBuf<f64> matrix = gpu::upload(density), vrho = gpu::upload(channel.vrho), vtau = gpu::upload(channel.vtau),
                                            flux = gpu::upload(channel.flux), electrostatic = gpu::upload(potential);
                const usize                 total = g.plan.active.size(), size = g.size();
                cudax::DeviceBuf<f64>       of_function(6 * total), point_sums(3 * size); // functional x, y, z, then electrostatic
                point_sums.zero();
                for (usize b = 0; b < g.plan.batches(); ++b) {
                    const usize count = g.plan.points(b), k = g.plan.functions(b), first = g.plan.start[b];
                    if (k == 0) continue;
                    g.evaluate_basis(basis_, b, stream, values_.data());
                    gpu::k_gather_block<<<blocks(k * k, 256), 256, 0, stream>>>(matrix.data(), n_, g.functions(b), k, block_.data());
                    CUDAX_CHECK(cudaGetLastError());
                    blas_.multiply(false, false, 4 * count, k, k, values_.data(), k, block_.data(), k, 0.0, product_.data(), k);
                    const auto at = [&](const cudax::DeviceBuf<f64>& values) { return values.empty() ? nullptr : values.data() + first; };
                    k_function_forces<<<blocks(count * k, 256), 256, 0, stream>>>(
                        basis_.view(), g.points.data() + 3 * first, count, g.functions(b), k, at(g.weights), at(vrho), at(vtau),
                        flux.data() + 3 * first, at(electrostatic), values_.data(), product_.data());
                    CUDAX_CHECK(cudaGetLastError());
                    for (usize d = 0; d < 3; ++d) {
                        const f64* functional = values_.data() + (d + 1) * count * k;
                        blas_.sum_rows(count, k, functional, ones_.data(), of_function.data() + d * total + g.plan.active_offset[b]);
                        blas_.sum_columns(count, k, functional, ones_.data(), point_sums.data() + d * size + first);
                        blas_.sum_rows(count, k, product_.data() + (d + 1) * count * k, ones_.data(),
                                       of_function.data() + (3 + d) * total + g.plan.active_offset[b]);
                    }
                }
                CUDAX_CHECK(cudaStreamSynchronize(stream));
                const vec<f64> functions = gpu::download(of_function), points = gpu::download(point_sums);
                for (usize i = 0; i < total; ++i) {
                    const usize atom = static_cast<usize>(atom_of_[static_cast<usize>(g.plan.active[i])]);
                    for (usize d = 0; d < 3; ++d) {
                        out.functional[3 * atom + d] += functions[d * total + i];
                        out.electrostatic[3 * atom + d] += functions[(3 + d) * total + i];
                    }
                }
                if (of_point == nullptr) return add_to_owners(g.grid, points, -1.0, out.functional);
                for (usize p = 0; p < size; ++p)
                    for (usize d = 0; d < 3; ++d) (*of_point)[3 * p + d] += points[d * size + p];
            }

            /** `values`: 3 x points. A point moves with its atom. */
            static void add_to_owners(const Grid& grid, const vec<f64>& values, f64 sign, std::span<f64> gradient) {
                const usize size = grid.size();
                for (usize p = 0; p < size; ++p)
                    for (usize d = 0; d < 3; ++d) gradient[3 * static_cast<usize>(grid.origin.atom(p)) + d] += sign * values[d * size + p];
            }

            void add_weight_gradient(const gpu::DeviceGrid& g, const vec<f64>& energy_density, std::span<f64> gradient) {
                const int atoms = molecule_.atoms();
                if (atoms == 1) return;
                const BeckeTables tables = becke_tables(molecule_);
                vec<i32>          owner(g.size());
                vec<f64>          factor(g.size());
                for (usize p = 0; p < g.size(); ++p) {
                    owner[p]  = g.grid.origin.atom(p);
                    factor[p] = energy_density[p] * g.grid.origin.product_weight(p);
                }
                const cudax::DeviceBuf<f64> centers = gpu::upload(molecule_.coordinates), inverse = gpu::upload(tables.inverse_distance),
                                            adjust = gpu::upload(tables.adjust), device_factor = gpu::upload(factor);
                const cudax::DeviceBuf<i32> device_owner = gpu::upload(owner);
                cudax::DeviceBuf<f64>       scratch(2 * gradient.size() / 3 * kWeightThreads), sums(gradient.size() * kWeightThreads);
                sums.zero();
                for (usize first = 0; first < g.size(); first += kWeightThreads) {
                    const usize count = std::min(kWeightThreads, g.size() - first);
                    k_weight_gradient<<<blocks(count, 256), 256, 0, stream_.get()>>>(atoms, centers.data(), inverse.data(), adjust.data(), g.points.data(),
                                                                                   device_owner.data(), device_factor.data(), first, count,
                                                                                   scratch.data(), sums.data());
                    CUDAX_CHECK(cudaGetLastError());
                }
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                const vec<f64> parts = gpu::download(sums);
                for (usize i = 0; i < parts.size(); ++i) gradient[i % gradient.size()] += parts[i];
            }

            /** The nonlocal energy depends on the distances between the points, which move with different atoms. */
            void add_pairs(const Grid& grid, const GridFields& fields, std::span<f64> gradient) {
                vec<usize> dense;
                for (usize p = 0; p < grid.size(); ++p)
                    if (fields.rho[p] > kVv10DensityFloor) dense.push_back(p);
                const usize count = dense.size();
                vec<f64>    source(6 * count);
                vec<Box>    boxes((count + kTile - 1) / kTile);
                for (usize i = 0; i < count; ++i) {
                    const usize     p     = dense[i];
                    const f64*      g     = fields.gradient.data() + 3 * p;
                    const Vv10Point point = vv10_point(fields.rho[p], g[0] * g[0] + g[1] * g[1] + g[2] * g[2], functional_->vv10_b(), functional_->vv10_c());
                    Box&            box   = boxes[i / kTile];
                    for (usize d = 0; d < 3; ++d) {
                        const f64  x     = grid.points[3 * p + d];
                        const bool first = i % kTile == 0;
                        source[d * count + i] = x;
                        box.lower[d]          = first ? x : std::min(box.lower[d], x);
                        box.upper[d]          = first ? x : std::max(box.upper[d], x);
                    }
                    source[3 * count + i] = point.w0;
                    source[4 * count + i] = point.k;
                    source[5 * count + i] = grid.weights[p] * fields.rho[p];
                }
                const cudax::DeviceBuf<f64> device_source = gpu::upload(source);
                const cudax::DeviceBuf<Box> device_boxes  = gpu::upload(boxes);
                cudax::DeviceBuf<f64>       sums(3 * count);
                sums.zero();
                constexpr u64 kSources = u64{1} << 16; // per launch, whole tiles: keeps single kernels short
                for (u64 begin = 0; begin < count; begin += kSources) {
                    k_vv10_forces<<<blocks(count, kTile), kTile, 0, stream_.get()>>>(count, device_source.data(), device_boxes.data(), begin,
                                                                                   std::min<u64>(count, begin + kSources), sums.data());
                    CUDAX_CHECK(cudaGetLastError());
                }
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                const vec<f64> pairs = gpu::download(sums);
                for (usize i = 0; i < count; ++i)
                    for (usize d = 0; d < 3; ++d) gradient[3 * static_cast<usize>(grid.origin.atom(dense[i])) + d] += pairs[d * count + i];
            }

            Molecule                          molecule_;
            std::shared_ptr<const Functional> functional_;
            usize                             n_;
            vec<i32>                          atom_of_; // of each function
            cudax::Stream                     stream_;
            gpu::Blas                         blas_;
            gpu::DeviceBasis                  basis_;
            gpu::DeviceGrid                   semilocal_;
            std::unique_ptr<gpu::DeviceGrid>  nonlocal_;
            cudax::DeviceBuf<f64>             values_, product_, block_, ones_;
        };

    } // namespace

    usize cuda_force_bytes(usize atoms, usize functions, usize points) {
        // both grids, the fields of one at a time and, for the Coulomb part, the potential's expansion
        const usize batches = 2 * points / gpu::kBatch + 2;
        return (20 * points + 8 * gpu::kBatch * functions + 2 * functions * functions + 5 * atoms * kWeightThreads + 6 * batches * functions
                + atoms * 200 * 2000)
               * sizeof(f64);
    }

    std::unique_ptr<GridForces> make_cuda_grid_forces(ForceSetup setup, std::shared_ptr<const Functional> functional) {
        return std::make_unique<CudaGridForces>(std::move(setup), std::move(functional));
    }

} // namespace sto_dft
