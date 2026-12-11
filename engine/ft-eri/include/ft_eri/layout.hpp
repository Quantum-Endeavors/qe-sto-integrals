#pragma once

/*
 * The cache layouts, built from a plan on the host: global pairs / components /
 * atom-pair blocks, bond frames, canonical shell-pair products, channel
 * signatures, the canonical -> global transforms K, the per-block real-space
 * geometry, and the directed rotation-record schedule.
 *
 * Every table here is the format-6 dataset of the same name. Pure index
 * bookkeeping plus the Rreal^(l_a) x Rreal^(l_b) entries of K (milliseconds).
 */

#include "ft_eri/math.hpp"
#include "ft_eri/plan.hpp"

#include <cstdint>
#include <vector>

namespace ft_eri {

    /** Global frame marker for same-centre blocks (no bond frame exists). */
    inline constexpr int32_t kGlobalFrame = -1;

    /** layout.PairLayout: canonical pairs mu <= nu, centre-major global components, blocks. */
    struct GlobalLayout {
        std::vector<int32_t> pair_orbitals;      // [P][2]
        std::vector<int32_t> pair_center_rows;   // [P][2]
        std::vector<int32_t> pair_center_ids;    // [P][2]
        std::vector<int32_t> pair_index_lut;     // [N][N]
        std::vector<int32_t> pair_block_id;      // [P]
        std::vector<int32_t> pair_component_ids; // [P][2], -1 = none

        std::vector<int32_t> component_pair_ids;     // [C]
        std::vector<int32_t> component_center_rows;  // [C]
        std::vector<int32_t> component_center_ids;   // [C]
        std::vector<double>  component_centers;      // [C][3]
        std::vector<int64_t> center_component_offsets; // [n_centers + 1]

        std::vector<int32_t> block_center_rows;             // [B][2]
        std::vector<int32_t> block_center_ids;              // [B][2]
        std::vector<int64_t> block_pair_offsets;            // [B + 1]
        std::vector<int32_t> block_center_component_ranges; // [B][2][2]

        [[nodiscard]] size_t n_pairs() const noexcept { return pair_block_id.size(); }
        [[nodiscard]] size_t n_components() const noexcept { return component_pair_ids.size(); }
        [[nodiscard]] size_t n_blocks() const noexcept { return block_pair_offsets.size() - 1; }
        [[nodiscard]] size_t n_centers() const noexcept { return center_component_offsets.size() - 1; }
        [[nodiscard]] bool   block_same_center(size_t block) const noexcept {
            return block_center_rows[2 * block] == block_center_rows[2 * block + 1];
        }
    };

    [[nodiscard]] GlobalLayout build_global_layout(const PlanData& plan);

    /** One magnetic shell: orbitals sharing (centre row, n, l, alpha). */
    struct Shell {
        int32_t              center_row = 0;
        int16_t              n          = 0;
        int16_t              l          = 0;
        double               alpha      = 0.0;
        double               norm       = 0.0;
        std::vector<int32_t> orbital_by_m; // [2l + 1], -1 where the input omits that m
    };

    struct Channel {
        int32_t signed_order = 0;   // M_s: +M cosine, -M sine, 0 for M = 0
        double  coefficient  = 0.0; // the azimuthal integral I(M_s; m'_a, m'_b): 2 pi or +-sqrt2 pi
        int32_t l_begin      = 0;
        int32_t l_end        = 0; // inclusive
        int32_t l_step       = 1;
        int32_t value_offset = 0; // first L of this channel inside the component row

        [[nodiscard]] int32_t n_values() const noexcept { return (l_end - l_begin) / l_step + 1; }
    };

    /** The channel structure shared by every product with the same (m'_a, m'_b, l_a, l_b, same_centre). */
    struct Signature {
        std::vector<Channel> channels;
        [[nodiscard]] int32_t n_values() const noexcept {
            int32_t total = 0;
            for (const Channel& channel : channels) total += channel.n_values();
            return total;
        }
    };

    struct CanonicalProduct {
        int32_t block_id      = 0;
        int32_t product_index = 0; // position within the block's product list
        int32_t shell_a       = 0;
        int32_t shell_b       = 0;
        int16_t m_a           = 0; // frame (bond or global) real orders
        int16_t m_b           = 0;
        int32_t signature_id  = 0;
    };

    /** K of one two-centre shell pair: rows are block-local pair positions. */
    struct TransformSubblock {
        int32_t              block_id             = 0;
        std::vector<int32_t> row_pair_positions;
        int32_t              column_product_begin = 0;
        int32_t              n_columns            = 0;
        std::vector<double>  values; // [n_rows][n_columns]
    };

    struct CanonicalLayout {
        std::vector<Shell>   shells;
        std::vector<int32_t> frames_center_rows; // [F][2]
        std::vector<double>  frames_directions;  // [F][3], unit (B - A)/|B - A|
        std::vector<int32_t> block_frame_ids;    // [B], frame id or kGlobalFrame

        std::vector<CanonicalProduct>  products; // block-major
        std::vector<int64_t>           block_product_offsets; // [B + 1]
        std::vector<Signature>         signatures;
        std::vector<TransformSubblock> transforms;

        // Canonical components, centre-major: ordered by (centre row, block, product, slot).
        std::vector<int32_t> component_block;
        std::vector<int32_t> component_product;
        std::vector<int32_t> component_slot;
        std::vector<int32_t> component_center_rows;
        std::vector<int32_t> component_frame;
        std::vector<int32_t> component_signature;
        std::vector<int32_t> component_n_values;
        std::vector<int64_t> component_value_offsets;    // [C + 1], row = n_k * n_values
        std::vector<int64_t> center_component_offsets;   // [n_centers + 1]
        std::vector<int64_t> block_slot_component_begin; // [B][2], -1 if none

        int lmax  = 0;
        int m_max = 0;
        int n_k   = 0;

        [[nodiscard]] size_t  n_components() const noexcept { return component_block.size(); }
        [[nodiscard]] size_t  n_frames() const noexcept { return frames_center_rows.size() / 2; }
        [[nodiscard]] size_t  n_blocks() const noexcept { return block_product_offsets.size() - 1; }
        [[nodiscard]] int64_t total_values() const noexcept { return component_value_offsets.back(); }
        [[nodiscard]] size_t  n_channels() const noexcept {
            size_t total = 0;
            for (const Signature& signature : signatures) total += signature.channels.size();
            return total;
        }
        [[nodiscard]] size_t n_transform_rows() const noexcept {
            size_t total = 0;
            for (const TransformSubblock& t : transforms) total += t.row_pair_positions.size();
            return total;
        }
        [[nodiscard]] size_t n_transform_values() const noexcept {
            size_t total = 0;
            for (const TransformSubblock& t : transforms) total += t.values.size();
            return total;
        }
        [[nodiscard]] size_t n_shell_orbital_slots() const noexcept {
            size_t total = 0;
            for (const Shell& shell : shells) total += shell.orbital_by_m.size();
            return total;
        }
    };

    [[nodiscard]] CanonicalLayout build_canonical_layout(const PlanData& plan, const GlobalLayout& layout, int lmax,
                                                         int n_k);

    /** canonical.azimuthal_product_coefficients in closed form: {signed order, I} pairs, ascending |order|. */
    struct AzimuthalChannel {
        int32_t signed_order;
        double  coefficient;
    };
    [[nodiscard]] std::vector<AzimuthalChannel> azimuthal_product_coefficients(int m_a, int m_b);

    /** canonical.channel_degree_range; `found` false when the channel retains no degree. */
    struct DegreeRange {
        int32_t begin = 0, end = 0, step = 1;
        bool    found = false;
    };
    [[nodiscard]] DegreeRange channel_degree_range(int order, int l_a, int l_b, int lmax, bool same_center);

    /** canonical_builder.block_geometry: the block's real-space radial grid and its defining quantities. */
    struct BlockGeometry {
        int32_t    row_a = 0, row_b = 0;
        double     separation = 0.0;
        double     beta_min   = 0.0;
        double     r_max      = 0.0;
        RadialGrid grid; // nodes/weights [radial_panels * radial_order], edges [radial_panels + 1]
    };

    [[nodiscard]] BlockGeometry block_geometry(const PlanData& plan, const GlobalLayout& layout, size_t block,
                                              const NumericalOptions& options);

    /** rotation.enumerate_rotation_records / build_rotation_cache minus the records themselves. */
    struct RotationSchedule {
        std::vector<int32_t> index_lut;   // [n_centers][n_centers], -1 = no record
        std::vector<int32_t> center_rows; // [R][2]  (x_row, y_row): D = X_x - X_y
        std::vector<double>  directions;  // [R][3]
        std::vector<int64_t> l_offsets;   // [lmax + 2]

        [[nodiscard]] size_t n_records() const noexcept { return center_rows.size() / 2; }
    };

    [[nodiscard]] RotationSchedule enumerate_rotation_records(const PlanData& plan, const GlobalLayout& layout,
                                                              int lmax);

} // namespace ft_eri
