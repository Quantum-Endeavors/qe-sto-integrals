#pragma once

/*
 * Read-only host representation of one canonical pair-cache HDF5 file
 * (format 6, "fourier_sto_canonical_pair_multipoles").
 *
 * The cache carries two component layouts:
 *  - the GLOBAL layout (pairs/, components/, blocks/): canonical real-orbital
 *    pairs mu <= nu and their centre-major global components — unchanged
 *    from format 5; this is what the packed ERI output indexes;
 *  - the CANONICAL layout (canonical/, channels/, frames/, transforms/,
 *    shells/): the bond-frame canonical shell-pair products whose sparse
 *    azimuthal channels are the persistent radial payload (radial/values),
 *    plus the maps back to the global layout.
 *
 * Conventions are documented in docs/conventions.md and docs/methods/
 * canonical-filon-contraction.md, and recorded in metadata/conventions; this reader
 * checks the convention version and refuses retired dense (format <= 5)
 * files with a specific message instead of reinterpreting them.
 */

#include "fourier_sto/radial_dataset.hpp"
#include "fourier_sto/views.hpp"
#include "types.hpp"

#include <H5Cpp.h>

#include <filesystem>
#include <map>
#include <ostream>
#include <string>
#include <vector>

namespace fourier_sto {

    /** Result-defining numerical settings (typed metadata attributes). */
    struct NumericalOptions {
        usize lmax = 0;

        f64   k_max   = 0.0;
        f64   k_scale = 0.0;
        usize k_nodes = 0;

        usize projection_n_u = 0;

        usize radial_panels = 0;
        usize radial_order  = 0;

        f64   tail_exponent    = 0.0;
        usize becke_iterations = 0;

        f64 omega = 0.0; // 0: 1/r; > 0: the long-range operator erf(omega r)/r
    };

    /** Logical dimensions (typed metadata attributes). */
    struct CacheSizes {
        usize n_centers          = 0;
        usize n_basis_functions  = 0;
        usize n_pairs            = 0;
        usize n_components       = 0; // global components
        usize n_atom_pair_blocks = 0;
        usize n_unique_eris      = 0;

        usize lmax                     = 0;
        usize n_harmonics              = 0;
        usize n_k                      = 0;
        usize n_projection_directions  = 0;
        usize n_radial_nodes_per_block = 0;

        usize n_rotations                     = 0;
        usize n_rotation_values_per_direction = 0;

        usize n_canonical_components = 0;
        usize n_canonical_products   = 0;
        usize n_frames               = 0;
        usize n_frame_rotation_values = 0;
        usize n_shells               = 0;
        usize n_shell_orbital_slots  = 0;
        usize n_signatures           = 0;
        usize n_channels             = 0;
        usize n_transform_subblocks  = 0;
        usize n_transform_rows       = 0;
        usize n_transform_values     = 0;
        usize m_max                  = 0;
        usize n_radial_values        = 0;
    };

    /**
     * Optional infinite-tail extension of the momentum axis (ft-eri's
     * shared-pole rational Filon rule, ft_eri/tail_rule.hpp): the last
     * n_nodes entries of momentum/k_nodes lie above k_max and carry
     * 1/v^2-scaled samples; the contraction treats them as further nodes of
     * the one shared radial index with their own (parity-folded) moment
     * weights and zero-displacement weights, both supplied resident. A cache
     * without this extension (every file the original Python implementation writes) has
     * n_nodes = 0 and is contracted exactly as before.
     */
    struct TailOptions {
        usize       n_nodes  = 0;   // 0 = no tail
        f64         k_match  = 0.0; // = k_max of the low band
        f64         beta_cap = 0.0; // exponent-sum coverage of the map scale
        f64         scale2   = 0.0; // a^2 of the rational map
        std::string method;         // rule identifier
        std::string rule_sha256;    // fingerprint of the complete rule definition
    };

    struct Metadata {
        std::string package_version;
        std::string definition_sha256;
        std::string numpy_version;
        std::string scipy_version;
        std::string h5py_version;
        i64         convention_version = 0;

        NumericalOptions numerical;
        CacheSizes       sizes;
        TailOptions      tail;
    };

    struct ArchiveField {
        std::string      name;
        std::vector<u64> shape;
        usize            item_width = 0;
        char             dtype_kind = 0; // 'f', 'i', 'c'
    };

    /** Molecular center geometry. Coordinates are in bohr. */
    class Geometry {
      public:
        Geometry() = default;
        Geometry(span<const i32> center_ids, span<const i16> elements, MdArray<f64, 2> coordinates);

        [[nodiscard]] usize           size() const noexcept;
        [[nodiscard]] span<const i32> center_ids() const noexcept;
        [[nodiscard]] span<const i16> elements() const noexcept;
        [[nodiscard]] MdArray<f64, 2> coordinates() const noexcept;

        [[nodiscard]] Vec3  center(usize row) const;
        [[nodiscard]] usize row_for_id(i32 center_id) const;

      private:
        span<const i32> center_ids_;
        span<const i16> elements_;
        MdArray<f64, 2> coordinates_;
    };

    struct Orbital {
        i32 index     = -1;
        i32 center_id = -1;
        i16 n = 0;
        i16 l = 0;
        i16 m = 0;
        f64 alpha         = 0.0;
        f64 normalization = 0.0;
    };

    class BasisSet {
      public:
        BasisSet() = default;
        BasisSet(span<const i32> indices, span<const i32> center_ids, span<const i16> n,
                 span<const i16> l, span<const i16> m, span<const f64> alphas,
                 span<const f64> normalizations);

        [[nodiscard]] usize   size() const noexcept;
        [[nodiscard]] Orbital orbital(usize orbital_index) const;

        [[nodiscard]] span<const i32> indices() const noexcept;
        [[nodiscard]] span<const i32> center_ids() const noexcept;
        [[nodiscard]] span<const i16> n() const noexcept;
        [[nodiscard]] span<const i16> l() const noexcept;
        [[nodiscard]] span<const i16> m() const noexcept;
        [[nodiscard]] span<const f64> alphas() const noexcept;
        [[nodiscard]] span<const f64> normalizations() const noexcept;

      private:
        span<const i32> indices_;
        span<const i32> center_ids_;
        span<const i16> n_;
        span<const i16> l_;
        span<const i16> m_;
        span<const f64> alphas_;
        span<const f64> normalizations_;
    };

    /**
     * The transformed Filon momentum nodes (ascending k) with their theta and
     * Chebyshev-variable coordinates, plus the defining (K, s, N).
     */
    class FilonNodes {
      public:
        FilonNodes() = default;
        FilonNodes(span<const f64> k, span<const f64> theta, span<const f64> x, f64 k_max,
                   f64 scale);

        [[nodiscard]] usize           size() const noexcept;
        [[nodiscard]] span<const f64> k() const noexcept;
        [[nodiscard]] span<const f64> theta() const noexcept;
        [[nodiscard]] span<const f64> x() const noexcept;
        [[nodiscard]] f64             k_max() const noexcept;
        [[nodiscard]] f64             scale() const noexcept;

      private:
        span<const f64> k_;
        span<const f64> theta_;
        span<const f64> x_;
        f64             k_max_ = 0.0;
        f64             scale_ = 0.0;
    };

    /** Degree-major dense real-harmonic labelling: degree ell at [ell^2, (ell+1)^2). */
    class HarmonicLayout {
      public:
        HarmonicLayout() = default;
        HarmonicLayout(span<const i16> ell, span<const i16> m, span<const i64> ell_offsets);

        [[nodiscard]] usize      size() const noexcept;
        [[nodiscard]] usize      lmax() const;
        [[nodiscard]] IndexRange degree_range(usize degree) const;
        [[nodiscard]] usize      index(usize degree, i32 magnetic) const;

        [[nodiscard]] span<const i16> ell() const noexcept;
        [[nodiscard]] span<const i16> m() const noexcept;
        [[nodiscard]] span<const i64> ell_offsets() const noexcept;

      private:
        span<const i16> ell_;
        span<const i16> m_;
        span<const i64> ell_offsets_;
    };

    struct ComponentIds {
        i32 first  = -1;
        i32 second = -1;
        [[nodiscard]] constexpr usize count() const noexcept {
            return second < 0 ? usize{1} : usize{2};
        }
    };

    /** Global pair / component layout (identical to format 5). */
    class PairLayout {
      public:
        PairLayout() = default;
        PairLayout(MdArray<i32, 2> pair_orbitals, MdArray<i32, 2> pair_center_ids,
                   MdArray<i32, 2> pair_index_lut, span<const i32> pair_block_ids,
                   MdArray<i32, 2> pair_component_ids, span<const i32> component_pair_ids,
                   span<const i32> component_center_ids, span<const i32> component_center_rows,
                   MdArray<f64, 2> component_centers, span<const i64> center_component_offsets);

        [[nodiscard]] usize n_basis() const noexcept;
        [[nodiscard]] usize n_pairs() const noexcept;
        [[nodiscard]] usize n_components() const noexcept;

        [[nodiscard]] MdArray<i32, 2> pair_orbitals() const noexcept;
        [[nodiscard]] MdArray<i32, 2> pair_center_ids() const noexcept;
        [[nodiscard]] MdArray<i32, 2> pair_index_lut() const noexcept;
        [[nodiscard]] span<const i32> pair_block_ids() const noexcept;
        [[nodiscard]] MdArray<i32, 2> pair_component_ids() const noexcept;
        [[nodiscard]] span<const i32> component_pair_ids() const noexcept;
        [[nodiscard]] span<const i32> component_center_ids() const noexcept;
        [[nodiscard]] span<const i32> component_center_rows() const noexcept;
        [[nodiscard]] MdArray<f64, 2> component_centers() const noexcept;
        [[nodiscard]] span<const i64> center_component_offsets() const noexcept;

        [[nodiscard]] IndexPair    orbitals(usize pair_id) const;
        [[nodiscard]] ComponentIds components(usize pair_id) const;
        [[nodiscard]] usize        pair_id(usize mu, usize nu) const;
        [[nodiscard]] usize        owning_pair(usize component_id) const;
        [[nodiscard]] Vec3         component_center(usize component_id) const;
        [[nodiscard]] usize        component_center_row(usize component_id) const;
        [[nodiscard]] IndexRange   center_component_range(usize center_row) const;

        [[nodiscard]] usize packed_pair_pair_index(usize pair_p, usize pair_q) const;
        [[nodiscard]] usize packed_eri_index(usize mu, usize nu, usize lambda, usize sigma) const;

      private:
        MdArray<i32, 2> pair_orbitals_;
        MdArray<i32, 2> pair_center_ids_;
        MdArray<i32, 2> pair_index_lut_;
        span<const i32> pair_block_ids_;
        MdArray<i32, 2> pair_component_ids_;
        span<const i32> component_pair_ids_;
        span<const i32> component_center_ids_;
        span<const i32> component_center_rows_;
        MdArray<f64, 2> component_centers_;
        span<const i64> center_component_offsets_;
    };

    class BlockLayout {
      public:
        BlockLayout() = default;
        BlockLayout(MdArray<i32, 2> center_ids, MdArray<i32, 2> center_rows,
                    span<const i64> pair_offsets, MdArray<i32, 3> center_component_ranges,
                    span<const f64> center_separation, span<const f64> beta_min,
                    span<const f64> r_max, MdArray<f64, 2> radial_panel_edges);

        [[nodiscard]] usize size() const noexcept;
        [[nodiscard]] usize radial_panel_edge_count() const noexcept;

        [[nodiscard]] MdArray<i32, 2> center_ids() const noexcept;
        [[nodiscard]] MdArray<i32, 2> center_rows() const noexcept;
        [[nodiscard]] span<const i64> pair_offsets() const noexcept;
        [[nodiscard]] MdArray<i32, 3> center_component_ranges() const noexcept;
        [[nodiscard]] span<const f64> center_separation() const noexcept;
        [[nodiscard]] span<const f64> beta_min() const noexcept;
        [[nodiscard]] span<const f64> r_max() const noexcept;
        [[nodiscard]] MdArray<f64, 2> radial_panel_edges() const noexcept;

        [[nodiscard]] IndexPair  centers(usize block_id) const;
        [[nodiscard]] IndexPair  center_row_pair(usize block_id) const;
        [[nodiscard]] IndexRange pair_range(usize block_id) const;
        [[nodiscard]] IndexRange center_component_range(usize block_id, usize slot) const;

      private:
        MdArray<i32, 2> center_ids_;
        MdArray<i32, 2> center_rows_;
        span<const i64> pair_offsets_;
        MdArray<i32, 3> center_component_ranges_;
        span<const f64> center_separation_;
        span<const f64> beta_min_;
        span<const f64> r_max_;
        MdArray<f64, 2> radial_panel_edges_;
    };

    /**
     * Directed exact-angular rotation records G^(ell)(D_hat) = (-i)^ell
     * S^(ell)(Q_D) C^(ell) per compact centre-row pair (D = X - Y), mapping a
     * global-frame real fixed-ell block to displacement-frame complex
     * coefficients. -1 in the lookup table = no record (diagonal or zero
     * distance): consumers take the D = 0 path there.
     */
    class HarmonicRotations {
      public:
        HarmonicRotations() = default;
        HarmonicRotations(MdArray<i32, 2> index_lut, MdArray<i32, 2> center_rows,
                          MdArray<f64, 2> directions, span<const i64> l_offsets,
                          MdArray<c128, 2> real_to_u);

        [[nodiscard]] usize size() const noexcept;
        [[nodiscard]] usize n_values() const noexcept;
        [[nodiscard]] usize lmax() const;

        [[nodiscard]] MdArray<i32, 2>  index_lut() const noexcept;
        [[nodiscard]] MdArray<i32, 2>  center_rows() const noexcept;
        [[nodiscard]] MdArray<f64, 2>  directions() const noexcept;
        [[nodiscard]] span<const i64>  l_offsets() const noexcept;
        [[nodiscard]] MdArray<c128, 2> real_to_u() const noexcept;

        [[nodiscard]] i32              record_id(usize x_row, usize y_row) const;
        [[nodiscard]] IndexPair        record_rows(usize record) const;
        [[nodiscard]] Vec3             direction(usize record) const;
        [[nodiscard]] IndexRange       degree_range(usize degree) const;
        [[nodiscard]] span<const c128> degree_block(usize record, usize degree) const;

      private:
        MdArray<i32, 2>  index_lut_;
        MdArray<i32, 2>  center_rows_;
        MdArray<f64, 2>  directions_;
        span<const i64>  l_offsets_;
        MdArray<c128, 2> real_to_u_;
    };

    /**
     * Bond frames: per frame the unit z axis (from the lower to the higher
     * centre row of its block) and the real Wigner columns
     * Rreal^(L)(Q_f)[m, M'] for |M'| <= m_max, degree L at
     * column_offsets[L], row-major [m + L][M' + m_max].
     */
    class Frames {
      public:
        Frames() = default;
        Frames(MdArray<i32, 2> center_rows, MdArray<f64, 2> directions,
               MdArray<f64, 2> rotation_columns, span<const i64> column_offsets, usize m_max);

        [[nodiscard]] usize size() const noexcept;
        [[nodiscard]] usize m_max() const noexcept;
        [[nodiscard]] usize lmax() const;
        [[nodiscard]] usize n_values() const noexcept;
        [[nodiscard]] MdArray<i32, 2> center_rows() const noexcept;
        [[nodiscard]] MdArray<f64, 2> directions() const noexcept;
        [[nodiscard]] MdArray<f64, 2> rotation_columns() const noexcept;
        [[nodiscard]] span<const i64> column_offsets() const noexcept;

        [[nodiscard]] Vec3 direction(usize frame) const;
        /** Rreal^(L)(Q_f)[m, M'] (0 where |M'| > L). */
        [[nodiscard]] f64 rotation(usize frame, usize degree, i32 m, i32 m_prime) const;

      private:
        MdArray<i32, 2> center_rows_;
        MdArray<f64, 2> directions_;
        MdArray<f64, 2> rotation_columns_;
        span<const i64> column_offsets_;
        usize           m_max_ = 0;
    };

    /** One azimuthal channel of a signature. */
    struct Channel {
        i32 signed_order = 0; // +M cosine, -M sine, 0
        f64 coefficient  = 0.0;
        i32 l_begin      = 0;
        i32 l_end        = 0; // inclusive
        i32 l_step       = 1;
        i32 value_offset = 0; // within the component row

        [[nodiscard]] usize n_values() const noexcept {
            return static_cast<usize>((l_end - l_begin) / l_step + 1);
        }
    };

    /**
     * Canonical component layout: centre-major bond-frame products with their
     * channel signatures, frames, value offsets, and the canonical -> global
     * transforms K.
     */
    class CanonicalLayout {
      public:
        struct Tables {
            span<const i32> component_block;
            span<const i32> component_product;
            span<const i32> component_slot;
            span<const i32> component_center_rows;
            span<const i32> component_frame;
            span<const i32> component_signature;
            span<const i32> component_n_values;
            span<const i64> component_value_offsets;
            span<const i64> center_offsets;
            span<const i64> block_product_offsets;
            MdArray<i64, 2> block_slot_component_begin;
            span<const i32> product_shell_a;
            span<const i32> product_shell_b;
            span<const i16> product_m_a;
            span<const i16> product_m_b;
            span<const i32> product_signature;

            span<const i64> signature_offsets;
            span<const i32> channel_signed_order;
            span<const f64> channel_coefficient;
            span<const i32> channel_l_begin;
            span<const i32> channel_l_end;
            span<const i32> channel_l_step;
            span<const i32> channel_value_offset;

            span<const i32> transform_block_id;
            span<const i64> transform_row_offsets;
            span<const i32> transform_column_begin;
            span<const i32> transform_n_columns;
            span<const i64> transform_value_offsets;
            span<const i32> transform_row_positions;
            span<const f64> transform_values;

            span<const i32> shell_center_rows;
            span<const i16> shell_n;
            span<const i16> shell_l;
            span<const f64> shell_alpha;
            span<const i64> shell_orbital_offsets;
            span<const i32> shell_orbital_by_m;
        };

        CanonicalLayout() = default;
        explicit CanonicalLayout(Tables tables);

        [[nodiscard]] const Tables& tables() const noexcept {
            return tables_;
        }

        [[nodiscard]] usize n_components() const noexcept;
        [[nodiscard]] usize n_products() const noexcept;
        [[nodiscard]] usize n_signatures() const noexcept;
        [[nodiscard]] usize n_channels() const noexcept;
        [[nodiscard]] usize n_transforms() const noexcept;
        [[nodiscard]] usize n_shells() const noexcept;
        [[nodiscard]] usize total_values() const noexcept;

        [[nodiscard]] usize      component_block(usize component) const;
        [[nodiscard]] usize      component_product(usize component) const;
        [[nodiscard]] usize      component_slot(usize component) const;
        [[nodiscard]] usize      component_center_row(usize component) const;
        /** Frame id, or -1 for the global frame. */
        [[nodiscard]] i32        component_frame(usize component) const;
        [[nodiscard]] usize      component_signature(usize component) const;
        [[nodiscard]] usize      component_n_values(usize component) const;
        [[nodiscard]] usize      component_value_offset(usize component) const;
        [[nodiscard]] IndexRange center_component_range(usize center_row) const;
        [[nodiscard]] usize      block_product_count(usize block_id) const;
        /** First canonical component of (block, slot), or -1 when the slot is empty. */
        [[nodiscard]] i64        block_slot_component_begin(usize block_id, usize slot) const;
        [[nodiscard]] IndexRange signature_channel_range(usize signature) const;
        [[nodiscard]] Channel    channel(usize channel_index) const;

      private:
        Tables tables_;
    };

    /** Owned storage for every eagerly loaded dataset plus the open file. */
    struct CacheStorage {
        H5::H5File file;

        vec<i32> center_ids;
        vec<i16> center_elements;
        vec<f64> center_coordinates;
        vec<i32> orbital_indices;
        vec<i32> orbital_center_ids;
        vec<i16> orbital_n;
        vec<i16> orbital_l;
        vec<i16> orbital_m;
        vec<f64> orbital_alphas;
        vec<f64> orbital_norms;
        vec<f64> k_nodes;
        vec<f64> theta_nodes;
        vec<f64> chebyshev_x;
        vec<i16> harmonic_l;
        vec<i16> harmonic_m;
        vec<i64> ell_offsets;
        vec<i32> pair_orbitals;
        vec<i32> pair_center_ids;
        vec<i32> pair_index_lut;
        vec<i32> pair_block_id;
        vec<i32> pair_component_ids;
        vec<i32> component_pair_ids;
        vec<i32> component_center_ids;
        vec<i32> component_center_rows;
        vec<f64> component_centers;
        vec<i64> center_component_offsets;
        vec<i32> block_center_ids;
        vec<i32> block_center_rows;
        vec<i64> block_pair_offsets;
        vec<i32> block_center_component_ranges;
        vec<f64> block_center_separation;
        vec<f64> block_beta_min;
        vec<f64> block_r_max;
        vec<f64> block_radial_panel_edges;
        vec<i32>  rotation_index_lut;
        vec<i32>  rotation_center_rows;
        vec<f64>  rotation_directions;
        vec<i64>  rotation_l_offsets;
        vec<c128> rotation_real_to_u;
        vec<i32> frame_center_rows;
        vec<f64> frame_directions;
        vec<f64> frame_rotation_columns;
        vec<i64> frame_column_offsets;
        vec<i32> shell_center_rows;
        vec<i16> shell_n;
        vec<i16> shell_l;
        vec<f64> shell_alpha;
        vec<i64> shell_orbital_offsets;
        vec<i32> shell_orbital_by_m;
        vec<i32> canonical_component_block;
        vec<i32> canonical_component_product;
        vec<i32> canonical_component_slot;
        vec<i32> canonical_component_center_rows;
        vec<i32> canonical_component_frame;
        vec<i32> canonical_component_signature;
        vec<i32> canonical_component_n_values;
        vec<i64> canonical_component_value_offsets;
        vec<i64> canonical_center_offsets;
        vec<i64> canonical_block_product_offsets;
        vec<i64> canonical_block_slot_component_begin;
        vec<i32> canonical_product_shell_a;
        vec<i32> canonical_product_shell_b;
        vec<i16> canonical_product_m_a;
        vec<i16> canonical_product_m_b;
        vec<i32> canonical_product_signature;
        vec<i64> channel_signature_offsets;
        vec<i32> channel_signed_order;
        vec<f64> channel_coefficient;
        vec<i32> channel_l_begin;
        vec<i32> channel_l_end;
        vec<i32> channel_l_step;
        vec<i32> channel_value_offset;
        vec<i32> transform_block_id;
        vec<i64> transform_row_offsets;
        vec<i32> transform_column_begin;
        vec<i32> transform_n_columns;
        vec<i64> transform_value_offsets;
        vec<i32> transform_row_positions;
        vec<f64> transform_values;

        RadialValues radial;

        std::map<std::string, std::vector<u64>, std::less<>> shapes;
        vec<ArchiveField>                                    field_list;

        /**
         * True for a cache assembled in memory whose radial payload lives on
         * the device and whose directed rotation records are generated on
         * demand (ft-eri): `radial` is a size-only handle, rotation_real_to_u
         * is empty (its shape is still recorded), and the record validations
         * are skipped. Every other dataset is complete and validated.
         */
        bool payload_detached = false;
    };

    /**
     * Record every dataset's logical shape in `storage.shapes` from the
     * metadata sizes — the shapes an HDF5 load would have found — so a cache
     * assembled in memory passes the same structural validation.
     */
    void record_dataset_shapes(CacheStorage& storage, const Metadata& metadata);

    class PairCache {
      private:
        const CacheStorage storage_;

      public:
        const std::string format_name;
        const i32         format_version;

        const Metadata          metadata;
        const Geometry          geometry;
        const BasisSet          basis;
        const FilonNodes        momentum;
        const HarmonicLayout    harmonics;
        const PairLayout        pairs;
        const BlockLayout       blocks;
        const RadialValues      radial;
        const HarmonicRotations rotations;
        const Frames            frames;
        const CanonicalLayout   canonical;

        const vec<ArchiveField> fields;

        explicit PairCache(const std::filesystem::path& path);

        /**
         * A cache assembled in memory (format 6 layout, no file): `storage`
         * carries every dataset (shapes recorded with record_dataset_shapes)
         * and `metadata` the options, sizes and definition hash. The same
         * structural validation as a file load runs; the rotation-record
         * validations run unless `storage.payload_detached`.
         */
        PairCache(CacheStorage storage, Metadata metadata);

        [[nodiscard]] const CacheStorage& storage() const noexcept { return storage_; }

        PairCache(const PairCache&)            = delete;
        PairCache& operator=(const PairCache&) = delete;
        PairCache(PairCache&&)                 = delete;
        PairCache& operator=(PairCache&&)      = delete;

        [[nodiscard]] usize n_centers() const noexcept;
        [[nodiscard]] usize n_basis() const noexcept;
        [[nodiscard]] usize n_pairs() const noexcept;
        [[nodiscard]] usize n_components() const noexcept;
        [[nodiscard]] usize n_canonical_components() const noexcept;
        [[nodiscard]] usize n_blocks() const noexcept;
        [[nodiscard]] usize n_k() const noexcept;
        [[nodiscard]] usize n_harmonics() const noexcept;
        [[nodiscard]] usize n_rotations() const noexcept;
        [[nodiscard]] usize lmax() const;

        [[nodiscard]] Vec3 displacement(usize component_x, usize component_y) const;

        void describe(std::ostream& output) const;
    };

} // namespace fourier_sto
