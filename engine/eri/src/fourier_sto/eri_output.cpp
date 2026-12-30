#include "fourier_sto/eri_output.hpp"
#include "fourier_sto/one_centre_eri.hpp"
#include "fourier_sto/two_centre_eri.hpp"
#include "fourier_sto/three_centre_eri.hpp"
#include "fourier_sto/pair_cache.hpp"
#include "hdf5_file.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <memory>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fourier_sto {

    namespace {

        constexpr std::string_view kFormatName    = "fourier_sto_packed_eris";
        constexpr i32              kFormatVersion = 1;

        constexpr std::string_view kPackingDoc =
            "p = pair_index_lut[mu,nu]; q = pair_index_lut[lambda,sigma]; p <= q; "
            "value = values[p*(2*M - p + 1)/2 + (q - p)]";

        /** Chunk extent of eri/values: <= 8 MiB per chunk. */
        constexpr usize kValueChunk = usize{1} << 20;

        [[nodiscard]] std::runtime_error fail(const std::string& what) {
            return std::runtime_error(what);
        }

        void require_hdf5_suffix(const std::filesystem::path& path) {
            std::string suffix = path.extension().string();
            std::ranges::transform(suffix, suffix.begin(),
                                   [](unsigned char c) { return std::tolower(c); });
            if (suffix != ".h5" && suffix != ".hdf5") {
                throw fail("ERI output must end in .h5 or .hdf5; got '" + path.string()
                           + "'");
            }
        }

        void write_string_attr(H5::H5Object& object, const char* name,
                               std::string_view text) {
            const H5::StrType type{H5::PredType::C_S1, std::max<usize>(1, text.size())};
            const H5::DataSpace scalar{H5S_SCALAR};
            object.createAttribute(name, type, scalar)
                .write(type, std::string{text});
        }

        template<typename T>
        void write_scalar_attr(H5::H5Object& object, const char* name,
                               const H5::PredType& file_type, const H5::PredType& mem_type,
                               T value) {
            const H5::DataSpace scalar{H5S_SCALAR};
            object.createAttribute(name, file_type, scalar).write(mem_type, &value);
        }

        template<typename T>
        void write_dataset(H5::H5File& file, const std::string& path,
                           std::span<const u64> shape, const T* data) {
            std::vector<hsize_t> dims{shape.begin(), shape.end()};
            const H5::DataSpace  space{static_cast<int>(dims.size()), dims.data()};
            file.createDataSet(path, h5::expected_file_type<T>(), space)
                .write(data, h5::native_memory_type<T>());
        }

    } // namespace

    struct PackedEriWriter::State {
        std::filesystem::path path;
        std::filesystem::path temporary;
        usize                 n_packed = 0;
        H5::H5File            file;
        H5::DataSet           values;
        std::unique_ptr<SlotOrderedValues> slot_ordered; // instead of `values` when set
        bool                  finished = false;

        OneCentreMode  one_centre = OneCentreMode::off;
        OneCentrePatch patch; // after join_two_centre(): one-, two- and three-centre slots merged
        OneCentreStats stats;
        vec<f64>       scratch; // one value chunk, for patching

        TwoCentreMode                two_centre = TwoCentreMode::off;
        std::future<TwoCentrePatch>  pending;   // the two-centre values, built in the background
        bool                         joined = false;
        vec<u8>                      two;       // per merged slot: 0 = one-, 1 = two-, 2 = three-centre
        TwoCentreStats               two_stats;

        ThreeCentreMode               three_centre = ThreeCentreMode::off;
        std::future<ThreeCentrePatch> pending_three; // the (AA|BC) values, built in the background
        ThreeCentreStats              three_stats;
    };

    namespace {

        /** The three-centre grid from ERI_THREE_CENTRE_GRID="radial_step,radial_order,theta_points[,becke_iterations[,prune_eps]]" (tuning only). */
        ThreeCentreOptions three_centre_options_from_env() {
            ThreeCentreOptions options;
            const char* text = std::getenv("ERI_THREE_CENTRE_GRID");
            if (text == nullptr || *text == '\0') {
                return options;
            }
            f64  step = 0.0;
            long order = 0, theta = 0, becke = options.becke_iterations;
            f64  prune = options.prune_eps;
            const int got = std::sscanf(text, "%lf,%ld,%ld,%ld,%lf", &step, &order, &theta, &becke, &prune);
            if (got < 3 || step <= 0.0 || order <= 0 || theta <= 0 || becke < 0 || prune < 0.0 || prune >= 1.0) {
                throw fail("ERI_THREE_CENTRE_GRID must be radial_step,radial_order,theta_points[,becke_iterations[,prune_eps]]");
            }
            options.radial_step      = step;
            options.radial_order     = static_cast<usize>(order);
            options.theta_points     = static_cast<usize>(theta);
            options.becke_iterations = static_cast<int>(becke);
            options.prune_eps        = prune;
            return options;
        }

        /** ERI_THREE_CENTRE_SELECT="keep_zeta,keep_lsum,skip_bound" overrides the selection (tuning only). */
        void three_centre_selection_from_env(ThreeCentreOptions& options) {
            const char* text = std::getenv("ERI_THREE_CENTRE_SELECT");
            if (text == nullptr || *text == '\0') {
                return;
            }
            f64  zeta = 0.0, bound = 0.0;
            long lsum = 0;
            if (std::sscanf(text, "%lf,%ld,%lf", &zeta, &lsum, &bound) != 3 || zeta < 0.0 || bound < 0.0) {
                throw fail("ERI_THREE_CENTRE_SELECT must be keep_zeta,keep_lsum,skip_bound");
            }
            options.keep_zeta  = zeta;
            options.keep_lsum  = static_cast<int>(lsum);
            options.skip_bound = bound;
        }

    } // namespace

    PackedEriWriter::PackedEriWriter(const std::filesystem::path& path, const PairCache& cache,
                                     std::string_view backend, OneCentreMode one_centre, TwoCentreMode two_centre,
                                     ThreeCentreMode three_centre, std::unique_ptr<SlotOrderedValues> slot_ordered)
        : state_(std::make_unique<State>()) {
        require_hdf5_suffix(path);
        const usize n_basis  = cache.n_basis();
        const usize n_pairs  = cache.n_pairs();
        const usize n_packed = n_pairs * (n_pairs + 1) / 2;
        state_->path       = path;
        state_->n_packed   = n_packed;
        state_->slot_ordered = std::move(slot_ordered);
        state_->one_centre = one_centre;
        if (one_centre == OneCentreMode::exact) {
            const BasisSet& basis = cache.basis;
            const auto      lut   = cache.pairs.pair_index_lut();
            state_->patch = build_one_centre_patch(basis.center_ids(), basis.n(), basis.l(), basis.m(),
                                                   basis.alphas(),
                                                   std::span<const i32>{lut.data_handle(), n_basis * n_basis},
                                                   n_pairs);
            state_->stats.count       = state_->patch.slots.size();
            state_->stats.evaluate_ms = state_->patch.evaluate_ms;
        }
        state_->two_centre   = two_centre;
        state_->three_centre = three_centre;
        if (two_centre == TwoCentreMode::exact || three_centre == ThreeCentreMode::exact) {
            // Copies of everything the evaluations read, so they do not depend on `cache`
            // outliving the constructor.
            struct PlanCopy {
                vec<i32> orbital_centres;
                vec<i16> n, l, m;
                vec<f64> zeta;
                vec<i32> centre_ids;
                vec<f64> coordinates;
                vec<i32> lut;
            };
            const BasisSet& basis    = cache.basis;
            const Geometry& geometry = cache.geometry;
            const auto      lut      = cache.pairs.pair_index_lut();
            auto plan = std::make_shared<const PlanCopy>(PlanCopy{
                vec<i32>(basis.center_ids().begin(), basis.center_ids().end()),
                vec<i16>(basis.n().begin(), basis.n().end()), vec<i16>(basis.l().begin(), basis.l().end()),
                vec<i16>(basis.m().begin(), basis.m().end()), vec<f64>(basis.alphas().begin(), basis.alphas().end()),
                vec<i32>(geometry.center_ids().begin(), geometry.center_ids().end()),
                vec<f64>(geometry.coordinates().data_handle(), geometry.coordinates().data_handle() + 3 * geometry.size()),
                vec<i32>(lut.data_handle(), lut.data_handle() + n_basis * n_basis)});
            if (two_centre == TwoCentreMode::exact) {
                state_->pending = std::async(std::launch::async, [plan, n_pairs] {
                    return build_two_centre_patch(plan->orbital_centres, plan->n, plan->l, plan->m, plan->zeta,
                                                  plan->centre_ids, plan->coordinates, plan->lut, n_pairs);
                });
            }
            if (three_centre == ThreeCentreMode::exact) {
                ThreeCentreOptions options = three_centre_options_from_env();
                three_centre_selection_from_env(options);
                // Taken here, before the contraction sizes its device memory.
                options.devices = make_three_centre_devices(kThreeCentreDeviceStreams);
                state_->pending_three = std::async(std::launch::async, [plan, n_pairs, options] {
                    return build_three_centre_patch(plan->orbital_centres, plan->n, plan->l, plan->m, plan->zeta,
                                                    plan->centre_ids, plan->coordinates, plan->lut, n_pairs, options);
                });
            }
        } else {
            state_->joined = true;
            state_->two.assign(state_->patch.slots.size(), 0);
        }
        state_->temporary = path.parent_path()
                            / ("." + path.filename().string() + ".tmp-" + std::to_string(::getpid()));
        const std::filesystem::path& temporary = state_->temporary;
        try {
            state_->file = H5::H5File{temporary.string(), H5F_ACC_TRUNC};
            H5::H5File& file = state_->file;

            // ---- Root attributes -----------------------------------------
            write_string_attr(file, "format_name", kFormatName);
            write_scalar_attr<i32>(file, "format_version", H5::PredType::STD_I32LE,
                                   H5::PredType::NATIVE_INT32, kFormatVersion);
            write_scalar_attr<i8>(file, "build_complete", H5::PredType::STD_I8LE,
                                  H5::PredType::NATIVE_INT8, 0);
            write_string_attr(file, "backend", backend);
            write_string_attr(file, "packing", kPackingDoc);
            write_string_attr(file, "definition_sha256", cache.metadata.definition_sha256);
            write_scalar_attr<i32>(file, "cache_format_version", H5::PredType::STD_I32LE,
                                   H5::PredType::NATIVE_INT32, cache.format_version);
            write_string_attr(file, "cache_package_version",
                              cache.metadata.package_version);
            write_scalar_attr<i64>(file, "n_basis_functions", H5::PredType::STD_I64LE,
                                   H5::PredType::NATIVE_INT64, static_cast<i64>(n_basis));
            write_scalar_attr<i64>(file, "n_pairs", H5::PredType::STD_I64LE,
                                   H5::PredType::NATIVE_INT64, static_cast<i64>(n_pairs));
            write_scalar_attr<i64>(file, "n_unique_eris", H5::PredType::STD_I64LE,
                                   H5::PredType::NATIVE_INT64, static_cast<i64>(n_packed));
            // Only a long-range file carries these: without them the operator is 1/r.
            if (cache.metadata.numerical.omega > 0.0) {
                write_string_attr(file, "operator", "erf(omega*r12)/r12");
                write_scalar_attr<f64>(file, "omega", H5::PredType::IEEE_F64LE, H5::PredType::NATIVE_DOUBLE,
                                       cache.metadata.numerical.omega);
            }
            write_string_attr(file, "one_centre",
                              one_centre == OneCentreMode::exact ? "closed_form" : "none");
            write_scalar_attr<i64>(file, "n_one_centre", H5::PredType::STD_I64LE, H5::PredType::NATIVE_INT64,
                                   static_cast<i64>(state_->stats.count));
            write_string_attr(file, "two_centre", two_centre == TwoCentreMode::exact ? "prolate" : "none");
            write_string_attr(file, "three_centre",
                              three_centre == ThreeCentreMode::exact ? "becke_potential" : "none");
            // n_two_centre and n_three_centre are written by finish(), once the background evaluations are known.
            // 0 = the finite band [0, k_max] only (every output before the
            // infinite-tail extension); > 0 = the tail rule of plan/tail added.
            write_scalar_attr<i64>(file, "tail_nodes", H5::PredType::STD_I64LE, H5::PredType::NATIVE_INT64,
                                   static_cast<i64>(cache.metadata.tail.n_nodes));


            // ---- eri/values: chunked + Fletcher32, uncompressed, NaN fill (written by write()) --
            if (state_->slot_ordered == nullptr) {
                file.createGroup("eri");
                const hsize_t       dims[1] = {n_packed};
                const H5::DataSpace space{1, dims};
                H5::DSetCreatPropList create;
                const hsize_t chunk[1] = {std::min<hsize_t>(kValueChunk, std::max<usize>(n_packed, 1))};
                create.setChunk(1, chunk);
                create.setFletcher32();
                const f64 fill = std::nan("");
                create.setFillValue(H5::PredType::NATIVE_DOUBLE, &fill);
                state_->values = file.createDataSet("eri/values", H5::PredType::IEEE_F64LE, space, create);
            }

            // ---- lookup/: everything quartet lookup needs ------------------
            file.createGroup("lookup");
            {
                const u64 lut_shape[2] = {n_basis, n_basis};
                write_dataset<i32>(file, "lookup/pair_index_lut", lut_shape,
                                   cache.pairs.pair_index_lut().data_handle());
                const u64 pairs_shape[2] = {n_pairs, 2};
                write_dataset<i32>(file, "lookup/pair_orbitals", pairs_shape,
                                   cache.pairs.pair_orbitals().data_handle());
            }

            // ---- plan/: the original numerical definition ------------------
            file.createGroup("plan");
            {
                const Geometry& geometry  = cache.geometry;
                const usize     n_centers = geometry.size();
                file.createGroup("plan/geometry");
                const u64 ids_shape[1] = {n_centers};
                write_dataset<i32>(file, "plan/geometry/center_ids", ids_shape,
                                   geometry.center_ids().data());
                write_dataset<i16>(file, "plan/geometry/center_elements", ids_shape,
                                   geometry.elements().data());
                const u64 coordinates_shape[2] = {n_centers, 3};
                write_dataset<f64>(file, "plan/geometry/center_coordinates",
                                   coordinates_shape, geometry.coordinates().data_handle());

                const BasisSet& basis       = cache.basis;
                const u64       basis_shape[1] = {n_basis};
                file.createGroup("plan/basis");
                write_dataset<i32>(file, "plan/basis/orbital_indices", basis_shape,
                                   basis.indices().data());
                write_dataset<i32>(file, "plan/basis/orbital_center_ids", basis_shape,
                                   basis.center_ids().data());
                write_dataset<i16>(file, "plan/basis/orbital_n", basis_shape,
                                   basis.n().data());
                write_dataset<i16>(file, "plan/basis/orbital_l", basis_shape,
                                   basis.l().data());
                write_dataset<i16>(file, "plan/basis/orbital_m", basis_shape,
                                   basis.m().data());
                write_dataset<f64>(file, "plan/basis/orbital_alphas", basis_shape,
                                   basis.alphas().data());
                write_dataset<f64>(file, "plan/basis/orbital_norms", basis_shape,
                                   basis.normalizations().data());

                H5::Group options = file.createGroup("plan/numerical_options");
                const NumericalOptions& numerical = cache.metadata.numerical;
                const auto write_int = [&](const char* name, usize value) {
                    write_scalar_attr<i64>(options, name, H5::PredType::STD_I64LE,
                                           H5::PredType::NATIVE_INT64,
                                           static_cast<i64>(value));
                };
                const auto write_float = [&](const char* name, f64 value) {
                    write_scalar_attr<f64>(options, name, H5::PredType::IEEE_F64LE,
                                           H5::PredType::NATIVE_DOUBLE, value);
                };
                write_int("lmax", numerical.lmax);
                write_float("k_max", numerical.k_max);
                write_float("k_scale", numerical.k_scale);
                write_int("k_nodes", numerical.k_nodes);
                write_int("projection_n_u", numerical.projection_n_u);
                write_int("radial_panels", numerical.radial_panels);
                write_int("radial_order", numerical.radial_order);
                write_float("tail_exponent", numerical.tail_exponent);
                write_int("becke_iterations", numerical.becke_iterations);
                if (numerical.omega > 0.0) {
                    write_float("omega", numerical.omega);
                }

                const TailOptions& tail = cache.metadata.tail;
                if (tail.n_nodes > 0) {
                    H5::Group group = file.createGroup("plan/tail");
                    write_scalar_attr<i64>(group, "n_nodes", H5::PredType::STD_I64LE, H5::PredType::NATIVE_INT64,
                                           static_cast<i64>(tail.n_nodes));
                    write_scalar_attr<f64>(group, "k_match", H5::PredType::IEEE_F64LE, H5::PredType::NATIVE_DOUBLE,
                                           tail.k_match);
                    write_scalar_attr<f64>(group, "beta_cap", H5::PredType::IEEE_F64LE, H5::PredType::NATIVE_DOUBLE,
                                           tail.beta_cap);
                    write_scalar_attr<f64>(group, "scale2", H5::PredType::IEEE_F64LE, H5::PredType::NATIVE_DOUBLE,
                                           tail.scale2);
                    write_string_attr(group, "method", tail.method);
                    write_string_attr(group, "rule_sha256", tail.rule_sha256);
                    const usize n_low        = cache.metadata.numerical.k_nodes;
                    const u64   nodes_shape[1] = {tail.n_nodes};
                    write_dataset<f64>(file, "plan/tail/k_nodes", nodes_shape, cache.momentum.k().data() + n_low);
                }
            }

        } catch (const H5::Exception& error) {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            throw fail("writing the ERI output failed: " + error.getDetailMsg());
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            throw;
        }
    }

    PackedEriWriter::~PackedEriWriter() {
        if (state_ && !state_->finished) {
            try {
                state_->values.close();
                state_->file.close();
            } catch (...) {
            }
            std::error_code ignored;
            std::filesystem::remove(state_->temporary, ignored);
        }
    }

    void PackedEriWriter::write(usize offset, span<const f64> values) {
        if (offset + values.size() > state_->n_packed) {
            throw fail("ERI chunk lies outside the packed tensor");
        }
        if (values.empty()) {
            return;
        }
        join_two_centre();
        const vec<u64>& slots = state_->patch.slots;
        const usize     end   = offset + values.size();
        auto            next  = std::ranges::lower_bound(slots, static_cast<u64>(offset));
        const auto      last  = std::ranges::lower_bound(slots, static_cast<u64>(end));
        // Apply time is shared by the patches; it is reported once, on the one-centre line when that
        // patch is on, else on the two-centre line.
        const auto add_apply_time = [&](std::chrono::steady_clock::time_point since) {
            (state_->one_centre == OneCentreMode::exact ? state_->stats.apply_ms : state_->two_stats.apply_ms) +=
                std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - since).count();
        };
        const auto exact_entry = [&](usize index, f64 contracted) {
            const f64 exact      = state_->patch.values[index];
            const f64 correction = std::abs(exact - contracted);
            const auto record    = [correction](auto& stats) {
                stats.max_abs_correction = std::max(stats.max_abs_correction, correction);
                ++stats.applied;
            };
            if (state_->two[index] == 2) {
                record(state_->three_stats);
            } else if (state_->two[index] == 1) {
                record(state_->two_stats);
            } else {
                record(state_->stats);
            }
            return exact;
        };
        if (state_->slot_ordered != nullptr) {
            state_->slot_ordered->write(offset, values);
            const auto  patch_start = std::chrono::steady_clock::now();
            const usize first       = static_cast<usize>(next - slots.begin());
            const usize count       = static_cast<usize>(last - next);
            for (usize index = first; index < first + count; ++index) {
                (void)exact_entry(index, values[slots[index] - offset]);
            }
            state_->slot_ordered->overwrite(span<const u64>{slots}.subspan(first, count),
                                            span<const f64>{state_->patch.values}.subspan(first, count));
            add_apply_time(patch_start);
            return;
        }
        if (next == last) {
            write_range(offset, values);
            return;
        }
        // Unaffected stretches go out as they are; each value chunk holding one-centre slots
        // is copied, patched, and written on its own.
        usize cursor = offset;
        while (next != last) {
            const usize chunk_begin = std::max<usize>(offset, *next / kValueChunk * kValueChunk);
            const usize chunk_end   = std::min<usize>(end, (*next / kValueChunk + 1) * kValueChunk);
            if (cursor < chunk_begin) {
                write_range(cursor, values.subspan(cursor - offset, chunk_begin - cursor));
            }
            const auto patch_start = std::chrono::steady_clock::now();
            vec<f64>&  scratch     = state_->scratch;
            scratch.assign(values.begin() + static_cast<std::ptrdiff_t>(chunk_begin - offset),
                           values.begin() + static_cast<std::ptrdiff_t>(chunk_end - offset));
            for (; next != last && *next < chunk_end; ++next) {
                f64& entry = scratch[*next - chunk_begin];
                entry      = exact_entry(static_cast<usize>(next - slots.begin()), entry);
            }
            add_apply_time(patch_start);
            write_range(chunk_begin, scratch);
            cursor = chunk_end;
        }
        if (cursor < end) {
            write_range(cursor, values.subspan(cursor - offset, end - cursor));
        }
    }

    void PackedEriWriter::write_range(usize offset, span<const f64> values) {
        try {
            const hsize_t start[1] = {offset};
            const hsize_t count[1] = {values.size()};
            H5::DataSpace file_space = state_->values.getSpace();
            file_space.selectHyperslab(H5S_SELECT_SET, count, start);
            const H5::DataSpace memory_space{1, count};
            state_->values.write(values.data(), H5::PredType::NATIVE_DOUBLE, memory_space, file_space);
        } catch (const H5::Exception& error) {
            throw fail("writing the ERI output failed: " + error.getDetailMsg());
        }
    }

    void PackedEriWriter::join_two_centre() {
        if (state_->joined) {
            return;
        }
        const auto     wait_start = std::chrono::steady_clock::now();
        TwoCentrePatch two;
        if (state_->pending.valid()) {
            two                = state_->pending.get();
            TwoCentreStats& st = state_->two_stats;
            st.wait_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - wait_start).count();
            st.count         = two.slots.size();
            st.atom_pairs    = two.atom_pairs;
            st.skipped_pairs = two.skipped_pairs;
            st.evaluate_ms   = two.evaluate_ms;
        }
        ThreeCentrePatch three;
        if (state_->pending_three.valid()) {
            const auto three_wait = std::chrono::steady_clock::now();
            three                 = state_->pending_three.get();
            ThreeCentreStats& st  = state_->three_stats;
            st.wait_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - three_wait).count();
            st.count           = three.slots.size();
            st.triples         = three.triples;
            st.skipped_triples = three.skipped_triples;
            st.grid_points     = three.grid_points;
            st.evaluate_ms     = three.evaluate_ms;
            st.unselected_triples    = three.unselected_triples;
            st.shell_pairs_total     = three.shell_pairs_total;
            st.shell_pairs_evaluated = three.shell_pairs_evaluated;
            st.device                = three.device;
        }
        state_->joined = true;
        // Merge the three sorted, disjoint slot lists.
        OneCentrePatch&                    one = state_->patch;
        const std::array<const vec<u64>*, 3> slots_in{&one.slots, &two.slots, &three.slots};
        const std::array<const vec<f64>*, 3> values_in{&one.values, &two.values, &three.values};
        std::array<usize, 3>               at{0, 0, 0};
        const usize total = one.slots.size() + two.slots.size() + three.slots.size();
        vec<u64>    slots;
        vec<f64>    values;
        vec<u8>     kind;
        slots.reserve(total);
        values.reserve(total);
        kind.reserve(total);
        for (usize done = 0; done < total; ++done) {
            int best = -1;
            for (int k = 0; k < 3; ++k) {
                if (at[k] == slots_in[k]->size()) {
                    continue;
                }
                const u64 slot = (*slots_in[k])[at[k]];
                if (best >= 0 && slot == (*slots_in[best])[at[best]]) {
                    throw fail("a slot belongs to two of the one-, two- and three-centre patches");
                }
                if (best < 0 || slot < (*slots_in[best])[at[best]]) {
                    best = k;
                }
            }
            slots.push_back((*slots_in[best])[at[best]]);
            values.push_back((*values_in[best])[at[best]]);
            kind.push_back(static_cast<u8>(best));
            ++at[best];
        }
        one.slots   = std::move(slots);
        one.values  = std::move(values);
        state_->two = std::move(kind);
    }

    std::string three_centre_report(ThreeCentreMode mode, const ThreeCentreStats& stats) {
        char line[480];
        std::snprintf(line, sizeof line,
                      "THREE_CENTRE mode=%s count=%zu triples=%zu skipped_triples=%zu unselected_triples=%zu "
                      "shell_pairs=%zu/%zu grid_points=%zu evaluate_ms=%.3f wait_ms=%.3f max_abs_correction=%.3e device=%s",
                      mode == ThreeCentreMode::exact ? "exact" : "off", stats.count, stats.triples,
                      stats.skipped_triples, stats.unselected_triples, stats.shell_pairs_evaluated,
                      stats.shell_pairs_total, stats.grid_points, stats.evaluate_ms, stats.wait_ms,
                      stats.max_abs_correction, stats.device ? "cuda" : "host");
        return line;
    }

    ThreeCentreMode parse_three_centre_mode(std::string_view text) {
        if (text == "exact") {
            return ThreeCentreMode::exact;
        }
        if (text == "off") {
            return ThreeCentreMode::off;
        }
        throw fail("--three-centre must be exact or off");
    }

    const ThreeCentreStats& PackedEriWriter::three_centre_stats() const noexcept {
        return state_->three_stats;
    }

    std::string two_centre_report(TwoCentreMode mode, const TwoCentreStats& stats) {
        char line[320];
        std::snprintf(line, sizeof line,
                      "TWO_CENTRE mode=%s count=%zu atom_pairs=%zu skipped_pairs=%zu evaluate_ms=%.3f wait_ms=%.3f "
                      "apply_ms=%.3f max_abs_correction=%.3e",
                      mode == TwoCentreMode::exact ? "exact" : "off", stats.count, stats.atom_pairs,
                      stats.skipped_pairs, stats.evaluate_ms, stats.wait_ms, stats.apply_ms, stats.max_abs_correction);
        return line;
    }

    TwoCentreMode parse_two_centre_mode(std::string_view text) {
        if (text == "exact") {
            return TwoCentreMode::exact;
        }
        if (text == "off") {
            return TwoCentreMode::off;
        }
        throw fail("--two-centre must be exact or off");
    }

    const TwoCentreStats& PackedEriWriter::two_centre_stats() const noexcept {
        return state_->two_stats;
    }

    std::string one_centre_report(OneCentreMode mode, const OneCentreStats& stats) {
        char line[256];
        std::snprintf(line, sizeof line,
                      "ONE_CENTRE mode=%s count=%zu evaluate_ms=%.3f apply_ms=%.3f max_abs_correction=%.3e",
                      mode == OneCentreMode::exact ? "exact" : "off", stats.count, stats.evaluate_ms,
                      stats.apply_ms, stats.max_abs_correction);
        return line;
    }

    OneCentreMode parse_one_centre_mode(std::string_view text) {
        if (text == "exact") {
            return OneCentreMode::exact;
        }
        if (text == "off") {
            return OneCentreMode::off;
        }
        throw fail("--one-centre must be exact or off");
    }

    const OneCentreStats& PackedEriWriter::one_centre_stats() const noexcept {
        return state_->stats;
    }

    void PackedEriWriter::finish() {
        join_two_centre();
        if (state_->two_stats.applied != state_->two_stats.count) {
            throw fail("two-centre overwrite applied " + std::to_string(state_->two_stats.applied) + " of "
                       + std::to_string(state_->two_stats.count)
                       + " entries (an ERI entry was written twice or never)");
        }
        if (state_->three_stats.applied != state_->three_stats.count) {
            throw fail("three-centre overwrite applied " + std::to_string(state_->three_stats.applied) + " of "
                       + std::to_string(state_->three_stats.count)
                       + " entries (an ERI entry was written twice or never)");
        }
        if (state_->stats.applied != state_->stats.count) {
            throw fail("one-centre overwrite applied " + std::to_string(state_->stats.applied) + " of "
                       + std::to_string(state_->stats.count)
                       + " entries (an ERI entry was written twice or never)");
        }
        if (state_->slot_ordered != nullptr) {
            state_->slot_ordered->finish();
        }
        try {
            H5::H5File& file = state_->file;
            file.flush(H5F_SCOPE_GLOBAL);
            write_scalar_attr<i64>(file, "n_two_centre", H5::PredType::STD_I64LE, H5::PredType::NATIVE_INT64,
                                   static_cast<i64>(state_->two_stats.count));
            write_scalar_attr<i64>(file, "n_three_centre", H5::PredType::STD_I64LE, H5::PredType::NATIVE_INT64,
                                   static_cast<i64>(state_->three_stats.count));
            const i8 complete = 1;
            file.openAttribute("build_complete").write(H5::PredType::NATIVE_INT8, &complete);
            file.flush(H5F_SCOPE_GLOBAL);
            state_->values.close();
            file.close();
        } catch (const H5::Exception& error) {
            throw fail("writing the ERI output failed: " + error.getDetailMsg());
        }
        std::filesystem::rename(state_->temporary, state_->path);
        state_->finished = true;
    }

    void write_packed_eri_hdf5(const std::filesystem::path& path, const PairCache& cache,
                               span<const f64> packed, std::string_view backend, OneCentreMode one_centre,
                               OneCentreStats* stats, TwoCentreMode two_centre, TwoCentreStats* two_centre_stats,
                               ThreeCentreMode three_centre, ThreeCentreStats* three_centre_stats) {
        const usize n_pairs = cache.n_pairs();
        if (packed.size() != n_pairs * (n_pairs + 1) / 2) {
            throw fail("packed span has the wrong size for this cache");
        }
        PackedEriWriter writer{path, cache, backend, one_centre, two_centre, three_centre};
        writer.write(0, packed);
        writer.finish();
        if (stats != nullptr) {
            *stats = writer.one_centre_stats();
        }
        if (two_centre_stats != nullptr) {
            *two_centre_stats = writer.two_centre_stats();
        }
        if (three_centre_stats != nullptr) {
            *three_centre_stats = writer.three_centre_stats();
        }
    }

    usize PackedEriFile::pair_id(usize mu, usize nu) const {
        if (mu >= n_basis || nu >= n_basis) {
            throw fail("orbital index out of range");
        }
        return h5::nonnegative_index(pair_index_lut[mu * n_basis + nu],
                                     "pair_index_lut entry");
    }

    usize PackedEriFile::packed_index(usize pair_p, usize pair_q) const {
        if (pair_p >= n_pairs || pair_q >= n_pairs) {
            throw fail("pair ID out of range");
        }
        if (pair_p > pair_q) {
            std::swap(pair_p, pair_q);
        }
        return pair_p * (2 * n_pairs - pair_p + 1) / 2 + (pair_q - pair_p);
    }

    f64 PackedEriFile::eri(usize mu, usize nu, usize lambda, usize sigma) const {
        return values[packed_index(pair_id(mu, nu), pair_id(lambda, sigma))];
    }

    PackedEriFile read_packed_eri_hdf5(const std::filesystem::path& path) {
        const H5::H5File file = h5::open_file(path);

        const std::string name = h5::read_string_attribute(file, "/", "format_name");
        if (name != kFormatName) {
            throw fail("unexpected ERI output format name: " + name);
        }
        const i64 version = h5::read_int_attribute(file, "/", "format_version");
        if (version != kFormatVersion) {
            throw fail("unsupported ERI output format version " + std::to_string(version));
        }
        if (h5::read_int_attribute(file, "/", "build_complete") != 1) {
            throw fail("ERI output build_complete is not 1 (incomplete write)");
        }

        PackedEriFile result;
        result.definition_sha256 = h5::read_string_attribute(file, "/", "definition_sha256");
        result.backend           = h5::read_string_attribute(file, "/", "backend");
        result.n_basis =
            h5::nonnegative_index(h5::read_int_attribute(file, "/", "n_basis_functions"),
                                  "n_basis_functions");
        result.n_pairs = h5::nonnegative_index(
            h5::read_int_attribute(file, "/", "n_pairs"), "n_pairs");

        std::vector<u64> shape;
        result.values = h5::read_dataset<f64>(file, "eri/values", 1, shape);
        if (result.values.size() != result.n_pairs * (result.n_pairs + 1) / 2) {
            throw fail("eri/values size disagrees with n_pairs");
        }
        result.pair_index_lut =
            h5::read_dataset<i32>(file, "lookup/pair_index_lut", 2, shape);
        if (shape[0] != result.n_basis || shape[1] != result.n_basis) {
            throw fail("lookup/pair_index_lut has the wrong shape");
        }
        result.pair_orbitals = h5::read_dataset<i32>(file, "lookup/pair_orbitals", 2, shape);
        if (shape[0] != result.n_pairs || shape[1] != 2) {
            throw fail("lookup/pair_orbitals has the wrong shape");
        }
        return result;
    }

} // namespace fourier_sto
