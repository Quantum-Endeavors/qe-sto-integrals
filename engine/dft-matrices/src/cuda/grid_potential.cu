/*
 * GridPotential and the Becke weights on the GPU; the formulas are in grid_potential_host.cpp, the
 * per-point numerics in the headers both share. The functional runs on the device too (Libxc built
 * with CUDA), once over the whole grid.
 *
 * A batch holds Phi, G_x, G_y, G_z one after the other, so that each half of the work is one matrix
 * product, with 4 x points rows when tau is needed and points rows otherwise. Two spins share the basis values.
 */

#include "cudax/stage_clock.cuh"
#include "cudax/stream.cuh"
#include "grid_batch.cuh"
#include "sto_dft/grid_math.hpp"
#include "sto_dft/grid_potential.hpp"
#include "sto_dft/spin_density.hpp"
#include "sto_dft/vv10_math.hpp"

#include <xc.h>

#include <algorithm>
#include <stdexcept>

namespace sto_dft {

    using namespace gpu;

    namespace {

        __global__ void k_becke(int atoms, const f64* centers, const f64* inverse, const f64* adjust, const f64* points,
                                const i32* owner, int steps, u64 first, u64 count, f64* scratch,
                                f64* weights) {
            const u64 t = thread_number();
            if (t >= count) return;
            const u64  p = first + t;
            const f64* r = points + 3 * p;
            weights[p] *= becke_weight(atoms, centers, inverse, adjust, owner[p], r[0], r[1], r[2],
                                       scratch + t * atoms, steps);
        }

        /** One batch runs at a time and (i, j) -> (active i, active j) is injective: no atomics needed. */
        __global__ void k_scatter(const f64* __restrict__ block, u64 n, const i32* __restrict__ active, u64 k,
                                  f64* __restrict__ matrix) {
            const u64 t = thread_number();
            if (t < k * k) matrix[active[t / k] * n + active[t % k]] += block[t];
        }

        /** One warp per point: rho, grad rho and (when given) tau of one spin of `spins`. product = [Phi; G] D. */
        __global__ void k_density(u64 count, u64 k, u64 spins, const f64* __restrict__ product, const f64* __restrict__ basis,
                                  f64* __restrict__ rho, f64* __restrict__ gradient, f64* __restrict__ tau) {
            const u64 t = thread_number(), p = t >> 5, lane = t & 31;
            if (p >= count) return;
            const u64 size = count * k;
            f64       sum[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            for (u64 i = p * k + lane; i < (p + 1) * k; i += 32) {
                for (int d = 0; d < 4; ++d) sum[d] += product[i] * basis[d * size + i];
                if (tau != nullptr)
                    for (int d = 1; d < 4; ++d) sum[4] += product[d * size + i] * basis[d * size + i];
            }
            for (f64& s : sum)
                for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_down_sync(0xffffffffU, s, offset);
            if (lane != 0) return;
            rho[p * spins]      = sum[0];
            gradient[3 * p]     = 2.0 * sum[1];
            gradient[3 * p + 1] = 2.0 * sum[2];
            gradient[3 * p + 2] = 2.0 * sum[3];
            if (tau != nullptr) tau[p * spins] = 0.5 * sum[4];
        }

        /** |grad rho|^2, or the products aa, ab, bb. The gradients are spins x points x 3. */
        __global__ void k_sigma(u64 count, int spins, const f64* __restrict__ gradient, f64* __restrict__ sigma) {
            const u64 p = thread_number();
            if (p >= count) return;
            const f64* a       = gradient + 3 * p;
            const f64* b       = a + 3 * count;
            const auto product = [](const f64* x, const f64* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; };
            if (spins == 1) {
                sigma[p] = product(a, a);
                return;
            }
            sigma[3 * p]     = product(a, a);
            sigma[3 * p + 1] = product(a, b);
            sigma[3 * p + 2] = product(b, b);
        }

        /** The derivative with respect to each gradient, from that with respect to sigma; laid out like the gradients. */
        __global__ void k_flux(u64 count, int spins, const f64* __restrict__ vsigma, const f64* __restrict__ gradient,
                               f64* __restrict__ flux) {
            const u64 t = thread_number(), p = t / 3, a = t, b = 3 * count + t;
            if (p >= count) return;
            if (spins == 1) {
                flux[a] = 2.0 * vsigma[p] * gradient[a];
                return;
            }
            flux[a] = 2.0 * vsigma[3 * p] * gradient[a] + vsigma[3 * p + 1] * gradient[b];
            flux[b] = 2.0 * vsigma[3 * p + 2] * gradient[b] + vsigma[3 * p + 1] * gradient[a];
        }

        /** out = [w (1/2 vrho Phi + flux . G); 1/4 w vtau G] for one spin of `spins`; the lower part only with vtau. */
        __global__ void k_weighted(u64 count, u64 k, u64 spins, const f64* __restrict__ w, const f64* __restrict__ vrho,
                                   const f64* __restrict__ vtau, const f64* __restrict__ flux, const f64* __restrict__ basis,
                                   f64* __restrict__ out) {
            const u64 t = thread_number(), size = count * k;
            if (t >= size) return;
            const u64 p  = t / k;
            const f64 v0 = 0.5 * w[p] * vrho[p * spins];
            out[t]       = v0 * basis[t]
                     + w[p] * (flux[3 * p] * basis[size + t] + flux[3 * p + 1] * basis[2 * size + t]
                               + flux[3 * p + 2] * basis[3 * size + t]);
            if (vtau == nullptr) return;
            const f64 v2 = 0.25 * w[p] * vtau[p * spins];
            for (int d = 1; d < 4; ++d) out[d * size + t] = v2 * basis[d * size + t];
        }

        /** Weight times the density of all electrons. */
        __global__ void k_charge(u64 count, int spins, const f64* __restrict__ w, const f64* __restrict__ rho, f64* __restrict__ out) {
            const u64 p = thread_number();
            if (p < count) out[p] = w[p] * (spins == 1 ? rho[p] : rho[2 * p] + rho[2 * p + 1]);
        }

        __global__ void k_fill(u64 count, f64 value, f64* out) {
            const u64 t = thread_number();
            if (t < count) out[t] = value;
        }

        constexpr int kVv10Tile = 256; // points per tile = threads per block

        /**
         * Pairs of tiles at least this far apart (bohr) are summed in single precision. The kernel falls
         * off as R^-6, so what they contribute is small and their rounding smaller: 1e-11 Eh for benzene.
         */
        constexpr f64 kVv10SinglePrecisionDistance = 4.0;

        /** Lower and upper corner of a tile's points. */
        struct TileBox {
            f64 lower[3], upper[3];
        };

        __device__ inline f64 squared_gap(const TileBox& a, const TileBox& b) {
            f64 sum = 0.0;
            for (int d = 0; d < 3; ++d) {
                const f64 gap = fmax(0.0, fmax(a.lower[d] - b.upper[d], b.lower[d] - a.upper[d]));
                sum += gap * gap;
            }
            return sum;
        }

        /** The sums of one point over a tile of sources (x, y, z, w0, k, weight x rho). */
        template<typename T>
        __device__ Vv10Sums<T> vv10_tile(const T (&tile)[6][kVv10Tile], int size, const f64 (&own)[5]) {
            const T     x = own[0], y = own[1], z = own[2], w0 = own[3], k = own[4];
            Vv10Sums<T> sum;
            for (int j = 0; j < size; ++j) {
                const T dx = x - tile[0][j], dy = y - tile[1][j], dz = z - tile[2][j];
                vv10_add(sum, dx * dx + dy * dy + dz * dz, w0, k, tile[3][j], tile[4][j], tile[5][j]);
            }
            return sum;
        }

        /** Sources, six arrays of `count`: x, y, z, w0, k, weight x rho. One block per tile of targets. */
        __global__ void k_vv10(u64 count, const f64* __restrict__ source, const TileBox* __restrict__ boxes,
                               u64 source_begin, u64 source_end, Vv10Sum* __restrict__ sums) {
            __shared__ union {
                f64 wide[6][kVv10Tile];
                f32 narrow[6][kVv10Tile];
            } tile;
            const u64  t      = thread_number();
            const bool active = t < count;
            f64        own[5] = {};
            if (active)
                for (int d = 0; d < 5; ++d) own[d] = source[d * count + t];
            const TileBox box = boxes[blockIdx.x];
            Vv10Sum       sum = active ? sums[t] : Vv10Sum{};
            for (u64 begin = source_begin; begin < source_end; begin += kVv10Tile) {
                const int  size   = static_cast<int>(source_end - begin < kVv10Tile ? source_end - begin : kVv10Tile);
                const bool single = squared_gap(box, boxes[begin / kVv10Tile])
                                    > kVv10SinglePrecisionDistance * kVv10SinglePrecisionDistance;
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
                const auto add = [&](const auto& part) {
                    sum.f += part.f;
                    sum.u += part.u;
                    sum.w += part.w;
                };
                if (single)
                    add(vv10_tile<f32>(tile.narrow, size, own));
                else
                    add(vv10_tile<f64>(tile.wide, size, own));
            }
            if (active) sums[t] = sum;
        }

        /** One grid with the densities of one or two spins and the potentials on it, laid out as in HostField. */
        struct Field : DeviceGrid {
            usize                 spins, sigmas;
            cudax::DeviceBuf<f64> rho, gradient, sigma, tau, exc, vrho, vsigma, vtau, flux;

            Field(std::shared_ptr<const Grid> g, const Basis& basis, std::span<const f64> cutoff, bool with_tau, usize spin_densities) :
                DeviceGrid(std::move(g), basis, cutoff), spins(spin_densities), sigmas(spins == 1 ? 1 : 3), rho(spins * size()),
                gradient(3 * spins * size()), sigma(sigmas * size()), tau(with_tau ? spins * size() : 0), exc(size()),
                vrho(spins * size()), vsigma(sigmas * size()), vtau(with_tau ? spins * size() : 0), flux(3 * spins * size()) { }

            [[nodiscard]] usize bytes() const noexcept {
                usize sum = active.size_bytes();
                for (const auto* v : {&points, &weights, &rho, &gradient, &sigma, &tau, &exc, &vrho, &vsigma, &vtau, &flux})
                    sum += v->size_bytes();
                return sum;
            }
        };

        class CudaGridPotential final : public GridPotential {
          public:
            CudaGridPotential(GridSetup setup, std::shared_ptr<const Functional> functional) :
                n_(static_cast<usize>(setup.basis.size())), functional_(std::move(functional)), spins_(functional_->spins()), blas_(stream_.get()), basis_(setup.basis),
                semilocal_(std::move(setup.semilocal), setup.basis, setup.cutoff, true, spins_), matrix_(spins_ * n_ * n_),
                coulomb_(std::move(setup.coulomb)) {
                if (functional_->has_vv10()) {
                    if (!setup.nonlocal || setup.nonlocal->size() == 0) throw std::invalid_argument("this functional needs the nonlocal grid");
                    nonlocal_ = std::make_unique<Field>(std::move(setup.nonlocal), setup.basis, setup.cutoff, false, 1);
                }
                const usize k     = std::max(semilocal_.plan.max_active, nonlocal_ ? nonlocal_->plan.max_active : 0);
                const usize count = std::max(semilocal_.size(), nonlocal_ ? nonlocal_->size() : 0);
                basis_values_     = cudax::DeviceBuf<f64>(4 * kBatch * k);
                product_          = cudax::DeviceBuf<f64>(4 * kBatch * k);
                block_            = cudax::DeviceBuf<f64>(k * k);
                const usize widths[] = {1, spins_, functional_->sigmas(), spins_}; // what Libxc writes per point
                for (usize i = 0; i < 4; ++i) scratch_[i] = cudax::DeviceBuf<f64>(widths[i] * count);
            }

            GridEnergies build(std::span<const f64> density, std::span<f64> potential) override {
                const bool   meta = functional_->needs_tau();
                GridEnergies energies;
                cudax::StageClock clock{"grid"};
                matrix_.copy_from_host(density);
                evaluate_density(semilocal_, meta);
                clock.lap("density");
                if (nonlocal_) {
                    if (spins_ == 2) axpy(n_ * n_, matrix_.data() + n_ * n_, 1, matrix_.data(), 1); // VV10 takes the total density
                    evaluate_density(*nonlocal_, false);
                    clock.lap("nonlocal density");
                }

                evaluate_functional(semilocal_);
                clock.lap("functional");
                for (usize s = 0; s < spins_; ++s) energies.electrons += dot(semilocal_.size(), semilocal_.weights.data(), 1, semilocal_.rho.data() + s, spins_);
                energies.semilocal = energy(semilocal_);
                if (coulomb_) {
                    energies.coulomb = add_coulomb();
                    clock.lap("coulomb");
                }
                matrix_.zero();
                assemble(semilocal_, meta);
                clock.lap("matrix");
                if (nonlocal_) {
                    nonlocal_correlation(*nonlocal_);
                    clock.lap("vv10");
                    energies.nonlocal = energy(*nonlocal_);
                    assemble(*nonlocal_, false);
                    clock.lap("nonlocal matrix");
                }
                finish(potential);
                return energies;
            }

            [[nodiscard]] GridFields fields(bool nonlocal) const override {
                const Field& f = nonlocal ? *nonlocal_ : semilocal_;
                const usize  size = f.size();
                GridFields   out{download(f.rho), download(f.gradient), download(f.exc), vec<GridChannel>(f.spins), {}};
                if (!nonlocal) out.coulomb = coulomb_potential_;
                const vec<f64> vrho = download(f.vrho), flux = download(f.flux), vtau = nonlocal || !functional_->needs_tau() ? vec<f64>{} : download(f.vtau);
                for (usize s = 0; s < f.spins; ++s) {
                    GridChannel& c      = out.channels[s];
                    const auto   select = [&](const vec<f64>& from, vec<f64>& to) {
                        to.resize(from.size() / f.spins);
                        for (usize p = 0; p < to.size(); ++p) to[p] = from[p * f.spins + s];
                    };
                    select(vrho, c.vrho);
                    select(vtau, c.vtau);
                    for (usize p = 0; p < out.coulomb.size(); ++p) c.vrho[p] -= out.coulomb[p];
                    const auto one = of_spin(std::span{flux}, f.spins, s);
                    c.flux.assign(one.begin(), one.end());
                }
                if (f.spins == 2) { // of all electrons
                    for (usize p = 0; p < size; ++p) out.rho[p] = out.rho[2 * p] + out.rho[2 * p + 1];
                    for (usize i = 0; i < 3 * size; ++i) out.gradient[i] += out.gradient[3 * size + i];
                    out.rho.resize(size);
                    out.gradient.resize(3 * size);
                }
                return out;
            }

            [[nodiscard]] usize functions() const noexcept override { return n_; }

            void one_electron(std::span<f64> overlap, std::span<f64> kinetic) override {
                Field&     f         = semilocal_;
                const auto potential = [&](f64 vrho, f64 vtau, std::span<f64> out) {
                    fill(f.vrho, vrho);
                    fill(f.flux, 0.0);
                    fill(f.vtau, vtau);
                    matrix_.zero();
                    assemble(f, vtau != 0.0);
                    finish(out);
                };
                potential(1.0, 0.0, overlap);
                potential(0.0, 1.0, kinetic);
            }

            [[nodiscard]] usize device_bytes() const noexcept override {
                usize sum = semilocal_.bytes() + (nonlocal_ ? nonlocal_->bytes() : 0) + matrix_.size_bytes()
                            + basis_values_.size_bytes() + product_.size_bytes() + block_.size_bytes();
                for (const auto& s : scratch_) sum += s.size_bytes();
                return sum;
            }

          private:
            void fill(cudax::DeviceBuf<f64>& buffer, f64 value) {
                k_fill<<<blocks(buffer.size(), 256), 256, 0, stream_.get()>>>(buffer.size(), value, buffer.data());
                CUDAX_CHECK(cudaGetLastError());
            }

            /** The densities in matrix_, as many as the field has spins, on its grid. */
            void evaluate_density(Field& f, bool with_tau) {
                const cudaStream_t stream = stream_.get();
                for (auto* v : {&f.rho, &f.gradient, &f.tau}) // points no function reaches stay zero
                    if (!v->empty()) CUDAX_CHECK(cudaMemsetAsync(v->data(), 0, v->size_bytes(), stream));
                for (usize b = 0; b < f.plan.batches(); ++b) {
                    const u64 count = f.plan.points(b), k = f.plan.functions(b), first = f.plan.start[b];
                    if (k == 0) continue;
                    f.evaluate_basis(basis_, b, stream, basis_values_.data());
                    for (usize s = 0; s < f.spins; ++s) {
                        k_gather_block<<<blocks(k * k, 256), 256, 0, stream>>>(matrix_.data() + s * n_ * n_, n_, f.functions(b), k, block_.data());
                        CUDAX_CHECK(cudaGetLastError());
                        blas_.multiply(false, false, with_tau ? 4 * count : count, k, k, basis_values_.data(), k, block_.data(), k, 0.0,
                                       product_.data(), k);
                        k_density<<<blocks(32 * count, 256), 256, 0, stream>>>(
                            count, k, f.spins, product_.data(), basis_values_.data(), f.rho.data() + first * f.spins + s,
                            f.gradient.data() + 3 * (s * f.size() + first), with_tau ? f.tau.data() + first * f.spins + s : nullptr);
                        CUDAX_CHECK(cudaGetLastError());
                    }
                }
                k_sigma<<<blocks(f.size(), 256), 256, 0, stream>>>(f.size(), static_cast<int>(f.spins), f.gradient.data(), f.sigma.data());
                CUDAX_CHECK(cudaGetLastError());
            }

            void compute_flux(Field& f) {
                k_flux<<<blocks(3 * f.size(), 256), 256, 0, stream_.get()>>>(f.size(), static_cast<int>(f.spins), f.vsigma.data(), f.gradient.data(),
                                                                            f.flux.data());
                CUDAX_CHECK(cudaGetLastError());
            }

            /**
             * matrix_ += A, the half of the potential matrix that finish() completes, for each spin. What comes from the total
             * density alone counts for both.
             */
            void assemble(const Field& f, bool with_tau) {
                const cudaStream_t stream = stream_.get();
                for (usize b = 0; b < f.plan.batches(); ++b) {
                    const u64 count = f.plan.points(b), k = f.plan.functions(b), first = f.plan.start[b];
                    if (k == 0) continue;
                    f.evaluate_basis(basis_, b, stream, basis_values_.data());
                    for (usize s = 0; s < spins_; ++s) {
                        if (s < f.spins) {
                            k_weighted<<<blocks(count * k, 256), 256, 0, stream>>>(
                                count, k, f.spins, f.weights.data() + first, f.vrho.data() + first * f.spins + s,
                                with_tau ? f.vtau.data() + first * f.spins + s : nullptr, f.flux.data() + 3 * (s * f.size() + first),
                                basis_values_.data(), product_.data());
                            CUDAX_CHECK(cudaGetLastError());
                            blas_.multiply(true, false, k, k, with_tau ? 4 * count : count, basis_values_.data(), k, product_.data(), k, 0.0,
                                           block_.data(), k);
                        }
                        k_scatter<<<blocks(k * k, 256), 256, 0, stream>>>(block_.data(), n_, f.functions(b), k, matrix_.data() + s * n_ * n_);
                        CUDAX_CHECK(cudaGetLastError());
                    }
                }
            }

            /** `potential`: one matrix or as many as there are spins. */
            void finish(std::span<f64> potential) {
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                const vec<f64> halves = download(matrix_);
                for (usize first = 0; first < potential.size(); first += n_ * n_) {
                    const f64* half = halves.data() + first;
                    for (usize i = 0; i < n_; ++i)
                        for (usize j = 0; j < n_; ++j) potential[first + i * n_ + j] = half[i * n_ + j] + half[j * n_ + i];
                }
            }

            /** Libxc works on its own (default) stream, so ours is drained before and it after. */
            void evaluate_functional(Field& f) {
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                const usize count = f.size();
                f.exc.zero();
                f.vrho.zero();
                f.vsigma.zero();
                f.vtau.zero();
                auto& [e, vr, vs, vt] = scratch_;
                for (const auto& part : functional_->parts()) {
                    const bool meta = part->info->family == XC_FAMILY_MGGA || part->info->family == XC_FAMILY_HYB_MGGA;
                    if (meta)
                        xc_mgga_exc_vxc(part.get(), count, f.rho.data(), f.sigma.data(), nullptr, f.tau.data(), e.data(),
                                        vr.data(), vs.data(), nullptr, vt.data());
                    else
                        xc_gga_exc_vxc(part.get(), count, f.rho.data(), f.sigma.data(), e.data(), vr.data(), vs.data());
                    CUDAX_CHECK(cudaDeviceSynchronize());
                    axpy(count, e.data(), 1, f.exc.data(), 1);
                    axpy(f.spins * count, vr.data(), 1, f.vrho.data(), 1);
                    axpy(f.sigmas * count, vs.data(), 1, f.vsigma.data(), 1);
                    if (meta) axpy(f.spins * count, vt.data(), 1, f.vtau.data(), 1);
                    CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                }
                compute_flux(f);
            }

            /** to += from, for `count` values each `stride` apart. */
            void axpy(usize count, const f64* from, usize from_stride, f64* to, usize to_stride) {
                const f64 one = 1.0;
                check_blas(cublasDaxpy(blas_.get(), static_cast<int>(count), &one, from, static_cast<int>(from_stride), to, static_cast<int>(to_stride)),
                           "sum");
            }

            [[nodiscard]] f64 dot(usize count, const f64* a, usize a_stride, const f64* b, usize b_stride) {
                f64 value = 0.0;
                check_blas(cublasDdot(blas_.get(), static_cast<int>(count), a, static_cast<int>(a_stride), b, static_cast<int>(b_stride), &value), "dot");
                return value;
            }

            /** Adds the potential of all electrons to vrho and returns the energy. */
            f64 add_coulomb() {
                Field&      f = semilocal_;
                vec<f64>&   v = coulomb_potential_;
                vec<f64>    rho    = download(f.rho);
                f64         energy = 0.0;
                v.resize(f.size());
                for (usize p = 0; spins_ == 2 && p < f.size(); ++p) rho[p] = rho[2 * p] + rho[2 * p + 1];
                rho.resize(f.size());
                coulomb_->build(rho, v);
                for (usize p = 0; p < v.size(); ++p) energy += 0.5 * f.grid.weights[p] * rho[p] * v[p];
                scratch_[0].copy_from_host(v); // as long as the grid: there is no VV10 without exact exchange
                for (usize s = 0; s < spins_; ++s) axpy(f.size(), scratch_[0].data(), 1, f.vrho.data() + s, spins_);
                return energy;
            }

            [[nodiscard]] f64 energy(const Field& f) {
                k_charge<<<blocks(f.size(), 256), 256, 0, stream_.get()>>>(f.size(), static_cast<int>(f.spins), f.weights.data(), f.rho.data(),
                                                                          scratch_[0].data());
                CUDAX_CHECK(cudaGetLastError());
                return dot(f.size(), scratch_[0].data(), 1, f.exc.data(), 1);
            }

            /** The N^2 sum runs on the GPU; the few operations per point around it on the host. */
            void nonlocal_correlation(Field& f) {
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                const f64 b = functional_->vv10_b(), c = functional_->vv10_c(), beta = vv10_beta(b);
                vec<f64>  rho(f.size()), sigma(f.size());
                f.rho.copy_to_host(rho);
                f.sigma.copy_to_host(sigma);
                vec<usize>     dense;
                vec<Vv10Point> point;
                for (usize p = 0; p < f.size(); ++p) {
                    if (!(rho[p] > kVv10DensityFloor)) continue;
                    dense.push_back(p);
                    point.push_back(vv10_point(rho[p], sigma[p], b, c));
                }
                const usize count = dense.size();
                vec<f64>    source(6 * count);
                for (usize i = 0; i < count; ++i) {
                    for (usize d = 0; d < 3; ++d) source[d * count + i] = f.grid.points[3 * dense[i] + d];
                    source[3 * count + i] = point[i].w0;
                    source[4 * count + i] = point[i].k;
                    source[5 * count + i] = f.grid.weights[dense[i]] * rho[dense[i]];
                }
                vec<TileBox> boxes((count + kVv10Tile - 1) / kVv10Tile);
                for (usize i = 0; i < count; ++i) { // the points come in spatial order, so tiles are compact
                    TileBox& box = boxes[i / kVv10Tile];
                    for (usize d = 0; d < 3; ++d) {
                        const f64  x     = source[d * count + i];
                        const bool first = i % kVv10Tile == 0;
                        box.lower[d]     = first ? x : std::min(box.lower[d], x);
                        box.upper[d]     = first ? x : std::max(box.upper[d], x);
                    }
                }
                const cudax::DeviceBuf<f64>     device_source = upload(source);
                const cudax::DeviceBuf<TileBox> device_boxes  = upload(boxes);
                cudax::DeviceBuf<Vv10Sum>   device_sums(count);
                device_sums.zero();
                constexpr u64 kSources = u64{1} << 16; // per launch, whole tiles: keeps single kernels short
                for (u64 begin = 0; begin < count; begin += kSources) {
                    k_vv10<<<blocks(count, kVv10Tile), kVv10Tile, 0, stream_.get()>>>(
                        count, device_source.data(), device_boxes.data(), begin, std::min<u64>(count, begin + kSources), device_sums.data());
                    CUDAX_CHECK(cudaGetLastError());
                }
                CUDAX_CHECK(cudaStreamSynchronize(stream_.get()));
                vec<Vv10Sum> sums(count);
                device_sums.copy_to_host(sums);
                vec<f64> exc(f.size(), 0.0), vrho(f.size(), 0.0), vsigma(f.size(), 0.0);
                for (usize i = 0; i < count; ++i) {
                    const Vv10Value v = vv10_finish(sums[i], point[i], beta);
                    exc[dense[i]]     = v.exc;
                    vrho[dense[i]]    = v.vrho;
                    vsigma[dense[i]]  = v.vsigma;
                }
                f.exc.copy_from_host(exc);
                f.vrho.copy_from_host(vrho);
                f.vsigma.copy_from_host(vsigma);
                compute_flux(f);
            }

            usize                             n_;
            std::shared_ptr<const Functional> functional_;
            usize                             spins_;
            cudax::Stream                     stream_;
            Blas                              blas_;
            DeviceBasis                       basis_;
            Field                             semilocal_;
            std::unique_ptr<Field>            nonlocal_;
            cudax::DeviceBuf<f64>             matrix_; // the densities going in, the potentials coming out
            cudax::DeviceBuf<f64>             basis_values_, product_, block_;
            cudax::DeviceBuf<f64>             scratch_[4]; // what Libxc gives per point: exc, vrho, vsigma, vtau
            std::unique_ptr<CoulombGrid>      coulomb_;
            vec<f64>                          coulomb_potential_;
        };

    } // namespace

    usize cuda_grid_bytes(usize functions, usize semilocal_points, usize nonlocal_points, usize spins) {
        const usize sigmas    = spins == 1 ? 1 : 3;
        const usize per_point = (5 + 10 * spins + 2 * sigmas) * semilocal_points + 15 * nonlocal_points
                                + (1 + 2 * spins + sigmas) * std::max(semilocal_points, nonlocal_points);
        const usize batches   = (semilocal_points + nonlocal_points) / kBatch + 2;
        return (per_point + 8 * kBatch * functions + (spins + 1) * functions * functions) * sizeof(f64) + batches * functions * sizeof(i32);
    }

    std::unique_ptr<GridPotential> make_cuda_grid_potential(GridSetup setup, std::shared_ptr<const Functional> functional) {
        return std::make_unique<CudaGridPotential>(std::move(setup), std::move(functional));
    }

    void becke_weights_cuda(const BeckeInput& in, std::span<f64> weights) {
        constexpr usize kPoints = usize{1} << 16; // per launch
        const auto      device  = [](std::span<const f64> host) {
            cudax::DeviceBuf<f64> buffer(host.size());
            buffer.copy_from_host(host);
            return buffer;
        };
        const auto            centers = device(in.centers), inverse = device(in.inverse_distance), adjust = device(in.adjust);
        const auto            points = device(in.points);
        cudax::DeviceBuf<i32> owner(in.owner.size());
        owner.copy_from_host(in.owner);
        cudax::DeviceBuf<f64> result = device(weights), scratch(kPoints * static_cast<usize>(in.atoms));
        for (usize first = 0; first < weights.size(); first += kPoints) {
            const usize count = std::min(kPoints, weights.size() - first);
            k_becke<<<blocks(count, 256), 256>>>(in.atoms, centers.data(), inverse.data(), adjust.data(), points.data(),
                                                 owner.data(), in.steps, first, count, scratch.data(), result.data());
            CUDAX_CHECK(cudaGetLastError());
        }
        CUDAX_CHECK(cudaDeviceSynchronize());
        result.copy_to_host(weights);
    }

} // namespace sto_dft
