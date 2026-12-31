#include "fourier_sto/contraction_plan.hpp"

#include "fourier_sto/pair_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace fourier_sto {

    namespace {

        [[nodiscard]] i32 checked_i32(usize value, const char* what) {
            if (value > static_cast<usize>(std::numeric_limits<i32>::max())) {
                throw std::runtime_error(std::string{what} + " does not fit an i32 ("
                                         + std::to_string(value) + ")");
            }
            return static_cast<i32>(value);
        }

        /** Transform sub-block ids grouped by their atom-pair block (one pass over the table). */
        [[nodiscard]] vec<vec<usize>> transforms_by_block(const PairCache& cache) {
            vec<vec<usize>> by_block(cache.n_blocks());
            const auto& t = cache.canonical.tables();
            for (usize sub = 0; sub < cache.canonical.n_transforms(); ++sub) {
                const auto block = static_cast<usize>(t.transform_block_id[sub]);
                if (block >= by_block.size()) {
                    throw std::runtime_error("transform sub-block names an unknown atom-pair block");
                }
                by_block[block].push_back(sub);
            }
            return by_block;
        }

        [[nodiscard]] CenterTransform build_center_transform(const PairCache& cache, usize center_row,
                                                             const vec<vec<usize>>& block_transforms) {
            CenterTransform transform;
            transform.global_components    = cache.pairs.center_component_range(center_row);
            transform.canonical_components = cache.canonical.center_component_range(center_row);
            const usize n_global = transform.global_components.size();

            struct Term {
                i32 column;
                f64 value;
            };
            vec<vec<Term>> rows(n_global);
            const auto& t = cache.canonical.tables();

            for (usize block = 0; block < cache.n_blocks(); ++block) {
                const IndexPair rows_of_block = cache.blocks.center_row_pair(block);
                for (usize slot = 0; slot < 2; ++slot) {
                    const i32 slot_row = slot == 0 ? rows_of_block.first : rows_of_block.second;
                    if (static_cast<usize>(slot_row) != center_row) {
                        continue;
                    }
                    if (slot == 1 && rows_of_block.first == rows_of_block.second) {
                        continue;
                    }
                    const IndexRange global = cache.blocks.center_component_range(block, slot);
                    const i64 canonical_begin = cache.canonical.block_slot_component_begin(block, slot);
                    if (canonical_begin < 0) {
                        throw std::runtime_error("block slot has no canonical components");
                    }
                    const usize local_c = static_cast<usize>(canonical_begin) - transform.canonical_components.begin;
                    if (rows_of_block.first == rows_of_block.second) {
                        // Same-centre block: canonical products == packed pairs, K = I.
                        for (usize i = 0; i < global.size(); ++i) {
                            const usize g = global.begin + i - transform.global_components.begin;
                            rows[g].push_back(Term{checked_i32(local_c + i, "transform column"), 1.0});
                        }
                        continue;
                    }
                    for (const usize sub : block_transforms[block]) {
                        const usize n_rows = static_cast<usize>(t.transform_row_offsets[sub + 1] - t.transform_row_offsets[sub]);
                        const usize n_cols = static_cast<usize>(t.transform_n_columns[sub]);
                        const usize column_begin = static_cast<usize>(t.transform_column_begin[sub]);
                        const usize row_base   = static_cast<usize>(t.transform_row_offsets[sub]);
                        const usize value_base = static_cast<usize>(t.transform_value_offsets[sub]);
                        for (usize r = 0; r < n_rows; ++r) {
                            const usize position = static_cast<usize>(t.transform_row_positions[row_base + r]);
                            const usize g = global.begin + position - transform.global_components.begin;
                            for (usize c = 0; c < n_cols; ++c) {
                                const f64 value = t.transform_values[value_base + r * n_cols + c];
                                if (value != 0.0) {
                                    rows[g].push_back(Term{
                                        checked_i32(local_c + column_begin + c, "transform column"), value});
                                }
                            }
                        }
                    }
                }
            }
            transform.row_offsets.reserve(n_global + 1);
            transform.row_offsets.push_back(0);
            for (usize g = 0; g < n_global; ++g) {
                std::ranges::sort(rows[g], [](const Term& a, const Term& b) { return a.column < b.column; });
                for (const Term& term : rows[g]) {
                    transform.columns.push_back(term.column);
                    transform.values.push_back(term.value);
                }
                transform.row_offsets.push_back(checked_i32(transform.columns.size(), "transform entries"));
            }
            return transform;
        }

        [[nodiscard]] CenterTask make_task(const PairCache& cache, usize x, usize y, f64 axial_values) {
            CenterTask task;
            task.center_x = x;
            task.center_y = y;
            const IndexRange canonical_x = cache.canonical.center_component_range(x);
            const IndexRange canonical_y = cache.canonical.center_component_range(y);

            const bool y_is_bra = !task.same_center() && canonical_y.size() > canonical_x.size();
            task.bra_center     = y_is_bra ? y : x;
            task.ket_center     = y_is_bra ? x : y;
            task.bra_components = y_is_bra ? canonical_y : canonical_x;
            task.ket_components = y_is_bra ? canonical_x : canonical_y;
            task.bra_count      = task.bra_components.size();
            task.ket_count      = task.ket_components.size();
            task.bra_global     = cache.pairs.center_component_range(task.bra_center);
            task.ket_global     = cache.pairs.center_component_range(task.ket_center);
            task.bra_global_count = task.bra_global.size();
            task.ket_global_count = task.ket_global.size();

            const Vec3 displacement =
                cache.geometry.center(task.bra_center) - cache.geometry.center(task.ket_center);
            const i32 record = task.same_center() ? i32{-1}
                                                  : cache.rotations.record_id(task.bra_center, task.ket_center);
            if (task.same_center() || record < 0) {
                if (!task.same_center() && displacement.squared_norm() != 0.0) {
                    throw std::runtime_error(
                        "no directed rotation record for active nonzero displacement ("
                        + std::to_string(task.bra_center) + ", " + std::to_string(task.ket_center) + ")");
                }
                task.zero_displacement = true;
                task.rotation_id       = -1;
                task.distance_id       = kNoDistance;
            } else {
                task.zero_displacement = false;
                task.rotation_id       = record;
            }

            std::set<i32> frames;
            for (const IndexRange& range : {task.bra_components, task.ket_components}) {
                for (usize component = range.begin; component < range.end; ++component) {
                    const i32 frame = cache.canonical.component_frame(component);
                    if (frame >= 0) {
                        frames.insert(frame);
                    }
                }
            }
            task.frames.assign(frames.begin(), frames.end());

            const f64 gemm_work = static_cast<f64>(cache.n_k()) * cache.n_harmonics()
                                  * task.bra_count * task.ket_count;
            const f64 ket_work = task.zero_displacement
                                     ? 0.0
                                     : static_cast<f64>(cache.n_k()) * axial_values * task.ket_count;
            task.cost = gemm_work + ket_work;
            return task;
        }

    } // namespace

    ContractionPlan build_contraction_plan(const PairCache& cache) {
        ContractionPlan plan;
        plan.n_pairs     = cache.n_pairs();
        plan.packed_size = plan.n_pairs * (plan.n_pairs + 1) / 2;
        plan.n_k         = cache.n_k();
        plan.n_harmonics = cache.n_harmonics();
        plan.n_half      = half_harmonics(cache.lmax());
        plan.lmax        = cache.lmax();
        plan.m_max       = cache.frames.m_max();
        // No i32 limit on packed_size: it guarded the per-entry scatter tables, which the closed-form
        // packed_pair_pair_index replaced -- packed indices are usize on the host and u64 on the
        // device. (It capped N at ~304; atenolol/TZP is N = 493, 7.4e9 unique ERIs.)

        vec<usize> active;
        for (usize row = 0; row < cache.n_centers(); ++row) {
            if (!cache.canonical.center_component_range(row).empty()) {
                active.push_back(row);
            }
            if (cache.canonical.center_component_range(row).empty()
                != cache.pairs.center_component_range(row).empty()) {
                throw std::runtime_error("canonical and global centre activity disagree");
            }
        }

        const f64 axial = static_cast<f64>(tau_values_per_k(plan.lmax));
        for (usize i = 0; i < active.size(); ++i) {
            for (usize j = i; j < active.size(); ++j) {
                plan.tasks.push_back(make_task(cache, active[i], active[j], axial));
            }
        }

        vec<f64> distances;
        for (const CenterTask& task : plan.tasks) {
            if (!task.zero_displacement) {
                distances.push_back((cache.geometry.center(task.bra_center)
                                     - cache.geometry.center(task.ket_center)).norm());
            }
        }
        std::ranges::sort(distances);
        distances.erase(std::ranges::unique(distances).begin(), distances.end());
        plan.distances.values = std::move(distances);
        for (CenterTask& task : plan.tasks) {
            if (!task.zero_displacement) {
                const f64 value = (cache.geometry.center(task.bra_center)
                                   - cache.geometry.center(task.ket_center)).norm();
                task.distance_id = static_cast<usize>(
                    std::ranges::lower_bound(plan.distances.values, value) - plan.distances.values.begin());
            }
        }

        std::ranges::sort(plan.tasks, [](const CenterTask& lhs, const CenterTask& rhs) {
            if (lhs.cost != rhs.cost) {
                return lhs.cost > rhs.cost;
            }
            return std::pair{lhs.center_x, lhs.center_y} < std::pair{rhs.center_x, rhs.center_y};
        });

        plan.transforms.reserve(cache.n_centers());
        const vec<vec<usize>> block_transforms = transforms_by_block(cache);
        for (usize row = 0; row < cache.n_centers(); ++row) {
            plan.transforms.push_back(build_center_transform(cache, row, block_transforms));
        }

        for (const CenterTask& task : plan.tasks) {
            if (!task.zero_displacement) {
                plan.max_bra_count = std::max(plan.max_bra_count, task.bra_count);
                plan.max_ket_count = std::max(plan.max_ket_count, task.ket_count);
            } else {
                plan.max_zero_count = std::max(plan.max_zero_count, task.bra_count);
            }
            plan.max_matrix_values = std::max(plan.max_matrix_values, task.bra_count * task.ket_count);
            plan.max_global_matrix_values =
                std::max(plan.max_global_matrix_values, task.bra_global_count * task.ket_global_count);
            plan.max_task_frames = std::max(plan.max_task_frames, task.frames.size());
        }

        verify_contraction_plan(plan, cache);
        return plan;
    }

    ContractionInputs extract_contraction_inputs(const PairCache& cache) {
        ContractionInputs inputs;
        // A device-resident (detached) payload has no host-readable handle.
        inputs.radial      = cache.radial.valid() ? &cache.radial : nullptr;
        inputs.k_nodes     = cache.momentum.k();
        inputs.theta_nodes = cache.momentum.theta();
        inputs.chebyshev_x = cache.momentum.x();
        inputs.k_max       = cache.momentum.k_max();
        inputs.k_scale     = cache.momentum.scale();
        inputs.omega       = cache.metadata.numerical.omega;

        inputs.n_rotation_values = cache.rotations.n_values();
        // Detached caches record the records' shape but hold no values: the
        // contraction then takes them from a RotationRecordSource instead.
        inputs.rotations = cache.rotations.real_to_u().data_handle() == nullptr
                               ? span<const c128>{}
                               : span<const c128>(cache.rotations.real_to_u().data_handle(),
                                                  cache.rotations.size() * inputs.n_rotation_values);
        for (const i64 offset : cache.rotations.l_offsets()) {
            inputs.rotation_l_offsets.push_back(checked_i32(static_cast<usize>(offset), "rotation degree offset"));
        }

        inputs.n_frames       = cache.frames.size();
        inputs.m_max          = cache.frames.m_max();
        inputs.n_frame_values = cache.frames.n_values();
        inputs.frame_columns  = span<const f64>(cache.frames.rotation_columns().data_handle(),
                                               inputs.n_frames * inputs.n_frame_values);
        for (const i64 offset : cache.frames.column_offsets()) {
            inputs.frame_column_offsets.push_back(checked_i32(static_cast<usize>(offset), "frame column offset"));
        }

        const auto& t = cache.canonical.tables();
        inputs.component_n_values.assign(t.component_n_values.begin(), t.component_n_values.end());
        inputs.component_value_offsets.assign(t.component_value_offsets.begin(), t.component_value_offsets.end());
        inputs.component_frame.assign(t.component_frame.begin(), t.component_frame.end());
        inputs.component_signature.assign(t.component_signature.begin(), t.component_signature.end());
        for (const i64 offset : t.signature_offsets) {
            inputs.signature_offsets.push_back(checked_i32(static_cast<usize>(offset), "signature offset"));
        }
        inputs.channel_signed_order.assign(t.channel_signed_order.begin(), t.channel_signed_order.end());
        inputs.channel_l_begin.assign(t.channel_l_begin.begin(), t.channel_l_begin.end());
        inputs.channel_l_end.assign(t.channel_l_end.begin(), t.channel_l_end.end());
        inputs.channel_l_step.assign(t.channel_l_step.begin(), t.channel_l_step.end());
        inputs.channel_value_offset.assign(t.channel_value_offset.begin(), t.channel_value_offset.end());

        for (const i16 degree : cache.harmonics.ell()) {
            inputs.harmonic_l.push_back(degree);
        }
        for (usize degree = 0; degree <= cache.lmax(); ++degree) {
            for (usize m = 0; m <= degree; ++m) {
                inputs.half_degree.push_back(static_cast<i32>(degree));
            }
        }
        inputs.component_pair_ids    = cache.pairs.component_pair_ids();
        inputs.pair_component_ids    = span<const i32>(cache.pairs.pair_component_ids().data_handle(),
                                                       2 * cache.n_pairs());
        inputs.component_center_rows = cache.pairs.component_center_rows();
        inputs.n_pairs               = cache.n_pairs();
        inputs.n_components = cache.n_canonical_components();
        inputs.n_k          = cache.n_k();
        inputs.n_tail       = cache.metadata.tail.n_nodes;
        inputs.n_harmonics  = cache.n_harmonics();
        inputs.n_half       = half_harmonics(cache.lmax());
        inputs.lmax         = cache.lmax();
        return inputs;
    }

    void verify_contraction_plan(const ContractionPlan& plan, const PairCache& cache) {
        const auto fail = [](const std::string& what) {
            throw std::runtime_error("contraction plan invariant violated: " + what);
        };
        const span<const i32> owners = cache.pairs.component_pair_ids();

        usize active = 0;
        for (usize row = 0; row < cache.n_centers(); ++row) {
            if (!cache.canonical.center_component_range(row).empty()) {
                ++active;
            }
        }
        if (plan.tasks.size() != active * (active + 1) / 2) {
            fail("task count");
        }
        if (plan.transforms.size() != cache.n_centers()) {
            fail("transform count");
        }
        for (usize row = 0; row < cache.n_centers(); ++row) {
            const CenterTransform& transform = plan.transforms[row];
            const IndexRange global    = cache.pairs.center_component_range(row);
            const IndexRange canonical = cache.canonical.center_component_range(row);
            if (transform.global_components.begin != global.begin
                || transform.global_components.end != global.end
                || transform.canonical_components.begin != canonical.begin
                || transform.canonical_components.end != canonical.end
                || transform.row_offsets.size() != global.size() + 1) {
                fail("transform ranges");
            }
            for (usize g = 0; g < global.size(); ++g) {
                if (transform.row_offsets[g + 1] <= transform.row_offsets[g]) {
                    fail("every global component needs at least one canonical term");
                }
                for (i32 e = transform.row_offsets[g]; e < transform.row_offsets[g + 1]; ++e) {
                    if (static_cast<usize>(transform.columns[e]) >= canonical.size()) {
                        fail("transform column range");
                    }
                }
            }
        }

        for (const CenterTask& task : plan.tasks) {
            if (task.center_x > task.center_y) {
                fail("unordered identity");
            }
            if (task.ket_count > task.bra_count) {
                fail("orientation (ket larger than bra)");
            }
            if (!task.same_center() && task.bra_count == task.ket_count && task.bra_center > task.ket_center) {
                fail("orientation tie break");
            }
            if (task.zero_displacement != (task.rotation_id < 0)) {
                fail("rotation id vs zero displacement");
            }
            if (task.zero_displacement != (task.distance_id == kNoDistance)) {
                fail("distance id vs zero displacement");
            }
            if (!task.zero_displacement) {
                const auto rows = cache.rotations.record_rows(static_cast<usize>(task.rotation_id));
                if (static_cast<usize>(rows.first) != task.bra_center
                    || static_cast<usize>(rows.second) != task.ket_center) {
                    fail("rotation record direction");
                }
                if (task.distance_id >= plan.distances.size()) {
                    fail("distance id range");
                }
                const f64 distance = (cache.geometry.center(task.bra_center)
                                      - cache.geometry.center(task.ket_center)).norm();
                if (plan.distances.values[task.distance_id] != distance) {
                    fail("distance table value");
                }
            }
            for (const i32 frame : task.frames) {
                if (frame < 0 || static_cast<usize>(frame) >= cache.frames.size()) {
                    fail("task frame id");
                }
            }

            // The closed-form scatter (contraction_plan.hpp) relies on the global
            // ranges being exactly the centres' component ranges, on the owners
            // being strictly increasing within each centre (same-centre upper
            // triangle <=> p <= q), and on pairs/component_ids naming, per pair
            // and slot, a component that lives on the centre it is expanded
            // about and is owned by that pair (partner lookup).
            const IndexRange bra_global = cache.pairs.center_component_range(task.bra_center);
            const IndexRange ket_global = cache.pairs.center_component_range(task.ket_center);
            if (task.bra_global.begin != bra_global.begin || task.bra_global.end != bra_global.end
                || task.ket_global.begin != ket_global.begin || task.ket_global.end != ket_global.end
                || task.bra_global_count != bra_global.size() || task.ket_global_count != ket_global.size()) {
                fail("task global ranges");
            }
            for (const IndexRange& range : {bra_global, ket_global}) {
                for (usize g = range.begin; g < range.end; ++g) {
                    const auto owner = static_cast<usize>(owners[g]);
                    if (owner >= cache.n_pairs()) {
                        fail("component owner range");
                    }
                    if (g > range.begin && owners[g - 1] >= owners[g]) {
                        fail("component owners must strictly increase within a centre");
                    }
                }
            }
            if (!bra_global.empty() && !ket_global.empty()) {
                const usize last = packed_pair_pair_index(static_cast<usize>(owners[bra_global.end - 1]),
                                                          static_cast<usize>(owners[ket_global.end - 1]),
                                                          cache.n_pairs());
                if (last >= plan.packed_size
                    || packed_pair_pair_index(0, 0, cache.n_pairs()) != cache.pairs.packed_pair_pair_index(0, 0)
                    || last != cache.pairs.packed_pair_pair_index(static_cast<usize>(owners[bra_global.end - 1]),
                                                                  static_cast<usize>(owners[ket_global.end - 1]))) {
                    fail("packed index formula");
                }
            }
        }

        const span<const i32> component_rows = cache.pairs.component_center_rows();
        for (usize pair = 0; pair < cache.n_pairs(); ++pair) {
            const ComponentIds components = cache.pairs.components(pair);
            for (const i32 component : {components.first, components.second}) {
                if (component < 0) {
                    continue;
                }
                const auto index = static_cast<usize>(component);
                if (index >= component_rows.size() || static_cast<usize>(owners[index]) != pair) {
                    fail("pair component ownership");
                }
                if (!cache.pairs.center_component_range(static_cast<usize>(component_rows[index])).contains(index)) {
                    fail("pair component centre range");
                }
            }
        }
    }

    usize select_k_chunk(usize n_k, usize n_harmonics, usize max_bra, usize max_ket,
                         usize budget_bytes) {
        const usize candidates[] = {8, 16, 32, 48, 64, 96, 128, n_k};
        usize       chosen       = std::min<usize>(kMinKChunk, n_k);
        for (const usize candidate : candidates) {
            const usize chunk = std::min(candidate, n_k);
            const usize bytes = (stacked_values(max_bra, chunk, n_harmonics)
                                 + stacked_values(max_ket, chunk, n_harmonics)) * kStackedValueBytes;
            if (bytes <= budget_bytes && chunk > chosen) {
                chosen = chunk;
            }
        }
        return chosen;
    }

} // namespace fourier_sto
