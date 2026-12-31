#include "fourier_sto/pair_cache.hpp"
#include "hdf5_file.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fourier_sto {

    namespace {

        constexpr std::string_view kExpectedFormatName = "fourier_sto_canonical_pair_multipoles";
        constexpr std::string_view kLegacyFormatName   = "fourier_sto_pair_multipoles";
        constexpr i32              kSupportedFormatVersion = 6;
        constexpr i64              kSupportedConventionVersion = 1;

        constexpr usize kRadialChunkCacheBytes = usize{64} << 20;

        constexpr f64 kRotationUnitarityTolerance = 5.0e-13;

        [[nodiscard]] bool nearly_equal(f64 a, f64 b) noexcept {
            const f64 scale = std::max({1.0, std::abs(a), std::abs(b)});
            return std::abs(a - b) <= 32.0 * std::numeric_limits<f64>::epsilon() * scale;
        }

        constexpr usize kHashTagLength = 16;

        [[nodiscard]] bool trusted_hash_tag(const std::filesystem::path& path,
                                            std::string_view definition_sha256) {
            const std::string stem = path.stem().string();
            if (stem.size() < kHashTagLength + 2) {
                return false;
            }
            const usize underscore = stem.size() - kHashTagLength - 1;
            if (stem[underscore] != '_') {
                return false;
            }
            const std::string_view tag = std::string_view{stem}.substr(underscore + 1);
            const bool is_hex          = std::ranges::all_of(tag, [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            });
            if (!is_hex) {
                return false;
            }
            if (definition_sha256.substr(0, kHashTagLength) != tag) {
                throw std::runtime_error(
                    "file-name hash tag '" + std::string{tag}
                    + "' does not match the cache definition_sha256 ("
                    + std::string{definition_sha256.substr(0, kHashTagLength)} + "...)");
            }
            return true;
        }

        [[nodiscard]] const std::vector<u64>& shape_of(const CacheStorage& storage,
                                                       std::string_view    path) {
            const auto iterator = storage.shapes.find(path);
            if (iterator == storage.shapes.end()) {
                throw std::runtime_error("cache is missing required dataset '"
                                         + std::string{path} + "'");
            }
            return iterator->second;
        }

        void require_shape(const CacheStorage& storage, std::string_view path,
                           std::initializer_list<usize> expected) {
            const std::vector<u64>& shape = shape_of(storage, path);
            const std::vector<u64>  expected_shape(expected.begin(), expected.end());
            if (!std::ranges::equal(shape, expected_shape)) {
                throw std::runtime_error("dataset '" + std::string{path} + "' has shape "
                                         + h5::shape_string(shape) + "; expected "
                                         + h5::shape_string(expected_shape));
            }
        }

        template<typename T, usize Rank>
        [[nodiscard]] MdArray<T, Rank> view_of(const CacheStorage& storage,
                                               std::string_view path, const vec<T>& values) {
            const std::vector<u64>& shape = shape_of(storage, path);
            if (shape.size() != Rank) {
                throw std::runtime_error("dataset '" + std::string{path} + "' has rank "
                                         + std::to_string(shape.size()) + "; expected "
                                         + std::to_string(Rank));
            }
            const std::dextents<u64, Rank> extents{std::span<const u64, Rank>{shape.data(), Rank}};
            return MdArray<T, Rank>(values.data(), extents);
        }

        class Loader {
          public:
            Loader(const H5::H5File& file, CacheStorage& storage) : file_(file), storage_(storage) { }

            template<typename T>
            void read(std::string_view path, usize rank, vec<T>& destination) {
                std::vector<u64> shape;
                destination = h5::read_dataset<T>(file_, path, rank, shape);
                record(path, shape, sizeof(T), std::is_same_v<T, f64> ? 'f' : 'i');
            }

            void read_complex(std::string_view path, usize rank, vec<c128>& destination) {
                std::vector<u64> shape;
                destination = h5::read_complex_dataset(file_, path, rank, shape);
                record(path, shape, sizeof(c128), 'c');
            }

          private:
            void record(std::string_view path, std::vector<u64> shape, usize width, char kind) {
                storage_.shapes.emplace(std::string{path}, shape);
                storage_.field_list.push_back(ArchiveField{
                    .name = std::string{path}, .shape = std::move(shape),
                    .item_width = width, .dtype_kind = kind});
            }

            const H5::H5File& file_;
            CacheStorage&     storage_;
        };

        [[nodiscard]] CacheStorage load_storage(const std::filesystem::path& path) {
            CacheStorage storage;
            storage.file           = h5::open_file(path);
            const H5::H5File& file = storage.file;

            // Format identity first: a retired dense cache gets a specific message.
            if (h5::has_attribute(file, "/", "format_name")) {
                const std::string name = h5::read_string_attribute(file, "/", "format_name");
                if (name == kLegacyFormatName) {
                    const i64 version = h5::has_attribute(file, "/", "format_version")
                                            ? h5::read_int_attribute(file, "/", "format_version")
                                            : -1;
                    throw std::runtime_error(
                        "this is a retired dense pair cache (" + name + ", format "
                        + std::to_string(version)
                        + "); it is not reinterpreted — rebuild it with the canonical "
                          "generator (format 6)");
                }
            }
            if (!h5::has_attribute(file, "/", "build_complete")) {
                throw std::runtime_error("cache has no build_complete attribute");
            }
            if (h5::read_int_attribute(file, "/", "build_complete") != 1) {
                throw std::runtime_error(
                    "cache build_complete is not 1 (incomplete or aborted build)");
            }

            Loader loader{file, storage};

            loader.read<i32>("geometry/center_ids", 1, storage.center_ids);
            loader.read<i16>("geometry/center_elements", 1, storage.center_elements);
            loader.read<f64>("geometry/center_coordinates", 2, storage.center_coordinates);

            loader.read<i32>("basis/orbital_indices", 1, storage.orbital_indices);
            loader.read<i32>("basis/orbital_center_ids", 1, storage.orbital_center_ids);
            loader.read<i16>("basis/orbital_n", 1, storage.orbital_n);
            loader.read<i16>("basis/orbital_l", 1, storage.orbital_l);
            loader.read<i16>("basis/orbital_m", 1, storage.orbital_m);
            loader.read<f64>("basis/orbital_alphas", 1, storage.orbital_alphas);
            loader.read<f64>("basis/orbital_norms", 1, storage.orbital_norms);

            loader.read<f64>("momentum/k_nodes", 1, storage.k_nodes);
            loader.read<f64>("momentum/theta_nodes", 1, storage.theta_nodes);
            loader.read<f64>("momentum/chebyshev_x", 1, storage.chebyshev_x);

            loader.read<i16>("harmonics/l", 1, storage.harmonic_l);
            loader.read<i16>("harmonics/m", 1, storage.harmonic_m);
            loader.read<i64>("harmonics/ell_offsets", 1, storage.ell_offsets);

            loader.read<i32>("pairs/orbitals", 2, storage.pair_orbitals);
            loader.read<i32>("pairs/center_ids", 2, storage.pair_center_ids);
            loader.read<i32>("pairs/index_lut", 2, storage.pair_index_lut);
            loader.read<i32>("pairs/block_id", 1, storage.pair_block_id);
            loader.read<i32>("pairs/component_ids", 2, storage.pair_component_ids);

            loader.read<i32>("components/pair_ids", 1, storage.component_pair_ids);
            loader.read<i32>("components/center_ids", 1, storage.component_center_ids);
            loader.read<i32>("components/center_rows", 1, storage.component_center_rows);
            loader.read<f64>("components/centers", 2, storage.component_centers);
            loader.read<i64>("components/center_offsets", 1, storage.center_component_offsets);

            loader.read<i32>("blocks/center_ids", 2, storage.block_center_ids);
            loader.read<i32>("blocks/center_rows", 2, storage.block_center_rows);
            loader.read<i64>("blocks/pair_offsets", 1, storage.block_pair_offsets);
            loader.read<i32>("blocks/center_component_ranges", 3,
                             storage.block_center_component_ranges);
            loader.read<f64>("blocks/center_separation", 1, storage.block_center_separation);
            loader.read<f64>("blocks/beta_min", 1, storage.block_beta_min);
            loader.read<f64>("blocks/r_max", 1, storage.block_r_max);
            loader.read<f64>("blocks/radial_panel_edges", 2, storage.block_radial_panel_edges);

            loader.read<i32>("rotations/index_lut", 2, storage.rotation_index_lut);
            loader.read<i32>("rotations/center_rows", 2, storage.rotation_center_rows);
            loader.read<f64>("rotations/directions", 2, storage.rotation_directions);
            loader.read<i64>("rotations/l_offsets", 1, storage.rotation_l_offsets);
            loader.read_complex("rotations/real_to_u", 2, storage.rotation_real_to_u);

            loader.read<i32>("frames/center_rows", 2, storage.frame_center_rows);
            loader.read<f64>("frames/directions", 2, storage.frame_directions);
            loader.read<f64>("frames/rotation_columns", 2, storage.frame_rotation_columns);
            loader.read<i64>("frames/column_offsets", 1, storage.frame_column_offsets);

            loader.read<i32>("shells/center_rows", 1, storage.shell_center_rows);
            loader.read<i16>("shells/n", 1, storage.shell_n);
            loader.read<i16>("shells/l", 1, storage.shell_l);
            loader.read<f64>("shells/alpha", 1, storage.shell_alpha);
            loader.read<i64>("shells/orbital_offsets", 1, storage.shell_orbital_offsets);
            loader.read<i32>("shells/orbital_by_m", 1, storage.shell_orbital_by_m);

            loader.read<i32>("canonical/component_block", 1, storage.canonical_component_block);
            loader.read<i32>("canonical/component_product", 1, storage.canonical_component_product);
            loader.read<i32>("canonical/component_slot", 1, storage.canonical_component_slot);
            loader.read<i32>("canonical/component_center_rows", 1,
                             storage.canonical_component_center_rows);
            loader.read<i32>("canonical/component_frame", 1, storage.canonical_component_frame);
            loader.read<i32>("canonical/component_signature", 1,
                             storage.canonical_component_signature);
            loader.read<i32>("canonical/component_n_values", 1,
                             storage.canonical_component_n_values);
            loader.read<i64>("canonical/component_value_offsets", 1,
                             storage.canonical_component_value_offsets);
            loader.read<i64>("canonical/center_offsets", 1, storage.canonical_center_offsets);
            loader.read<i64>("canonical/block_product_offsets", 1,
                             storage.canonical_block_product_offsets);
            loader.read<i64>("canonical/block_slot_component_begin", 2,
                             storage.canonical_block_slot_component_begin);
            loader.read<i32>("canonical/product_shell_a", 1, storage.canonical_product_shell_a);
            loader.read<i32>("canonical/product_shell_b", 1, storage.canonical_product_shell_b);
            loader.read<i16>("canonical/product_m_a", 1, storage.canonical_product_m_a);
            loader.read<i16>("canonical/product_m_b", 1, storage.canonical_product_m_b);
            loader.read<i32>("canonical/product_signature", 1,
                             storage.canonical_product_signature);

            loader.read<i64>("channels/signature_offsets", 1, storage.channel_signature_offsets);
            loader.read<i32>("channels/signed_order", 1, storage.channel_signed_order);
            loader.read<f64>("channels/coefficient", 1, storage.channel_coefficient);
            loader.read<i32>("channels/l_begin", 1, storage.channel_l_begin);
            loader.read<i32>("channels/l_end", 1, storage.channel_l_end);
            loader.read<i32>("channels/l_step", 1, storage.channel_l_step);
            loader.read<i32>("channels/value_offset", 1, storage.channel_value_offset);

            loader.read<i32>("transforms/block_id", 1, storage.transform_block_id);
            loader.read<i64>("transforms/row_offsets", 1, storage.transform_row_offsets);
            loader.read<i32>("transforms/column_begin", 1, storage.transform_column_begin);
            loader.read<i32>("transforms/n_columns", 1, storage.transform_n_columns);
            loader.read<i64>("transforms/value_offsets", 1, storage.transform_value_offsets);
            loader.read<i32>("transforms/row_positions", 1, storage.transform_row_positions);
            loader.read<f64>("transforms/values", 1, storage.transform_values);

            storage.radial = RadialValues{storage.file, "radial/values", kRadialChunkCacheBytes};
            const std::vector<u64> shape{storage.radial.size()};
            storage.shapes.emplace("radial/values", shape);
            storage.field_list.push_back(ArchiveField{
                .name = "radial/values", .shape = shape, .item_width = sizeof(f64),
                .dtype_kind = 'f'});

            std::ranges::sort(storage.field_list, {}, &ArchiveField::name);
            return storage;
        }

        [[nodiscard]] std::string read_format_name(const CacheStorage& storage) {
            std::string name = h5::read_string_attribute(storage.file, "/", "format_name");
            if (name != kExpectedFormatName) {
                throw std::runtime_error("unexpected pair-cache format name: " + name);
            }
            return name;
        }

        [[nodiscard]] i32 read_format_version(const CacheStorage& storage) {
            const i64 version = h5::read_int_attribute(storage.file, "/", "format_version");
            if (version != kSupportedFormatVersion) {
                throw std::runtime_error("unsupported pair-cache format version "
                                         + std::to_string(version) + "; expected "
                                         + std::to_string(kSupportedFormatVersion));
            }
            return static_cast<i32>(version);
        }

        [[nodiscard]] Metadata read_metadata(const CacheStorage& storage) {
            const H5::H5File& file = storage.file;
            Metadata          metadata;
            metadata.package_version   = h5::read_string_attribute(file, "/", "package_version");
            metadata.definition_sha256 = h5::read_string_attribute(file, "/", "definition_sha256");

            constexpr std::string_view kVersions = "metadata/library_versions";
            metadata.numpy_version = h5::read_string_attribute(file, kVersions, "numpy");
            metadata.scipy_version = h5::read_string_attribute(file, kVersions, "scipy");
            metadata.h5py_version  = h5::read_string_attribute(file, kVersions, "h5py");

            constexpr std::string_view kConventions = "metadata/conventions";
            if (!h5::has_attribute(file, kConventions, "canonical_convention_version")) {
                throw std::runtime_error("cache has no canonical_convention_version marker");
            }
            metadata.convention_version =
                h5::read_int_attribute(file, kConventions, "canonical_convention_version");
            if (metadata.convention_version != kSupportedConventionVersion) {
                throw std::runtime_error("unsupported canonical convention version "
                                         + std::to_string(metadata.convention_version));
            }
            for (const char* marker : {"frame", "channels", "transform", "momentum_nodes",
                                       "radial_values_layout", "global_reconstruction"}) {
                if (!h5::has_attribute(file, kConventions, marker)) {
                    throw std::runtime_error(std::string{"cache lacks the convention marker '"}
                                             + marker + "'");
                }
            }

            constexpr std::string_view kOptions = "metadata/numerical_options";
            const auto read_int_option = [&](const char* name) {
                return h5::nonnegative_index(h5::read_int_attribute(file, kOptions, name), name);
            };
            metadata.numerical.lmax    = read_int_option("lmax");
            metadata.numerical.k_max   = h5::read_float_attribute(file, kOptions, "k_max");
            metadata.numerical.k_scale = h5::read_float_attribute(file, kOptions, "k_scale");
            metadata.numerical.k_nodes = read_int_option("k_nodes");
            metadata.numerical.projection_n_u = read_int_option("projection_n_u");
            metadata.numerical.radial_panels  = read_int_option("radial_panels");
            metadata.numerical.radial_order   = read_int_option("radial_order");
            metadata.numerical.tail_exponent =
                h5::read_float_attribute(file, kOptions, "tail_exponent");
            metadata.numerical.becke_iterations = read_int_option("becke_iterations");
            if (h5::has_attribute(file, kOptions, "omega")) { // written for the long-range operator only
                metadata.numerical.omega = h5::read_float_attribute(file, kOptions, "omega");
            }

            constexpr std::string_view kSizes = "metadata/sizes";
            const auto read_size = [&](const char* name) {
                return h5::nonnegative_index(h5::read_int_attribute(file, kSizes, name), name);
            };
            CacheSizes& s              = metadata.sizes;
            s.n_centers                = read_size("n_centers");
            s.n_basis_functions        = read_size("n_basis_functions");
            s.n_pairs                  = read_size("n_pairs");
            s.n_components             = read_size("n_components");
            s.n_atom_pair_blocks       = read_size("n_atom_pair_blocks");
            s.n_unique_eris            = read_size("n_unique_eris");
            s.lmax                     = read_size("lmax");
            s.n_harmonics              = read_size("n_harmonics");
            s.n_k                      = read_size("n_k");
            s.n_projection_directions  = read_size("n_projection_directions");
            s.n_radial_nodes_per_block = read_size("n_radial_nodes_per_block");
            s.n_rotations              = read_size("n_rotations");
            s.n_rotation_values_per_direction = read_size("n_rotation_values_per_direction");
            s.n_canonical_components  = read_size("n_canonical_components");
            s.n_canonical_products    = read_size("n_canonical_products");
            s.n_frames                = read_size("n_frames");
            s.n_frame_rotation_values = read_size("n_frame_rotation_values");
            s.n_shells                = read_size("n_shells");
            s.n_shell_orbital_slots   = read_size("n_shell_orbital_slots");
            s.n_signatures            = read_size("n_signatures");
            s.n_channels              = read_size("n_channels");
            s.n_transform_subblocks   = read_size("n_transform_subblocks");
            s.n_transform_rows        = read_size("n_transform_rows");
            s.n_transform_values      = read_size("n_transform_values");
            s.m_max                   = read_size("m_max");
            s.n_radial_values         = read_size("n_radial_values");

            // Optional tail extension (absent from every builder-written file).
            if (H5Lexists(file.getId(), "metadata/tail", H5P_DEFAULT) > 0) {
                constexpr std::string_view kTail = "metadata/tail";
                TailOptions& tail = metadata.tail;
                tail.n_nodes      = h5::nonnegative_index(h5::read_int_attribute(file, kTail, "n_nodes"), "tail n_nodes");
                tail.k_match      = h5::read_float_attribute(file, kTail, "k_match");
                tail.beta_cap     = h5::read_float_attribute(file, kTail, "beta_cap");
                tail.scale2       = h5::read_float_attribute(file, kTail, "scale2");
                tail.method       = h5::read_string_attribute(file, kTail, "method");
                tail.rule_sha256  = h5::read_string_attribute(file, kTail, "rule_sha256");
            }
            return metadata;
        }

        [[nodiscard]] Geometry read_geometry(const CacheStorage& storage) {
            return {span<const i32>{storage.center_ids}, span<const i16>{storage.center_elements},
                    view_of<f64, 2>(storage, "geometry/center_coordinates",
                                    storage.center_coordinates)};
        }

        [[nodiscard]] BasisSet read_basis(const CacheStorage& storage) {
            return {span<const i32>{storage.orbital_indices},
                    span<const i32>{storage.orbital_center_ids},
                    span<const i16>{storage.orbital_n}, span<const i16>{storage.orbital_l},
                    span<const i16>{storage.orbital_m}, span<const f64>{storage.orbital_alphas},
                    span<const f64>{storage.orbital_norms}};
        }

        [[nodiscard]] FilonNodes read_momentum(const CacheStorage& storage,
                                               const Metadata&     metadata) {
            return {span<const f64>{storage.k_nodes}, span<const f64>{storage.theta_nodes},
                    span<const f64>{storage.chebyshev_x}, metadata.numerical.k_max,
                    metadata.numerical.k_scale};
        }

        [[nodiscard]] HarmonicLayout read_harmonics(const CacheStorage& storage) {
            return {span<const i16>{storage.harmonic_l}, span<const i16>{storage.harmonic_m},
                    span<const i64>{storage.ell_offsets}};
        }

        [[nodiscard]] PairLayout read_pairs(const CacheStorage& storage) {
            return {view_of<i32, 2>(storage, "pairs/orbitals", storage.pair_orbitals),
                    view_of<i32, 2>(storage, "pairs/center_ids", storage.pair_center_ids),
                    view_of<i32, 2>(storage, "pairs/index_lut", storage.pair_index_lut),
                    span<const i32>{storage.pair_block_id},
                    view_of<i32, 2>(storage, "pairs/component_ids", storage.pair_component_ids),
                    span<const i32>{storage.component_pair_ids},
                    span<const i32>{storage.component_center_ids},
                    span<const i32>{storage.component_center_rows},
                    view_of<f64, 2>(storage, "components/centers", storage.component_centers),
                    span<const i64>{storage.center_component_offsets}};
        }

        [[nodiscard]] BlockLayout read_blocks(const CacheStorage& storage) {
            return {view_of<i32, 2>(storage, "blocks/center_ids", storage.block_center_ids),
                    view_of<i32, 2>(storage, "blocks/center_rows", storage.block_center_rows),
                    span<const i64>{storage.block_pair_offsets},
                    view_of<i32, 3>(storage, "blocks/center_component_ranges",
                                    storage.block_center_component_ranges),
                    span<const f64>{storage.block_center_separation},
                    span<const f64>{storage.block_beta_min},
                    span<const f64>{storage.block_r_max},
                    view_of<f64, 2>(storage, "blocks/radial_panel_edges",
                                    storage.block_radial_panel_edges)};
        }

        [[nodiscard]] HarmonicRotations read_rotations(const CacheStorage& storage) {
            return {view_of<i32, 2>(storage, "rotations/index_lut", storage.rotation_index_lut),
                    view_of<i32, 2>(storage, "rotations/center_rows", storage.rotation_center_rows),
                    view_of<f64, 2>(storage, "rotations/directions", storage.rotation_directions),
                    span<const i64>{storage.rotation_l_offsets},
                    view_of<c128, 2>(storage, "rotations/real_to_u", storage.rotation_real_to_u)};
        }

        [[nodiscard]] Frames read_frames(const CacheStorage& storage, const Metadata& metadata) {
            return {view_of<i32, 2>(storage, "frames/center_rows", storage.frame_center_rows),
                    view_of<f64, 2>(storage, "frames/directions", storage.frame_directions),
                    view_of<f64, 2>(storage, "frames/rotation_columns",
                                    storage.frame_rotation_columns),
                    span<const i64>{storage.frame_column_offsets}, metadata.sizes.m_max};
        }

        [[nodiscard]] CanonicalLayout read_canonical(const CacheStorage& storage) {
            CanonicalLayout::Tables t;
            t.component_block         = storage.canonical_component_block;
            t.component_product       = storage.canonical_component_product;
            t.component_slot          = storage.canonical_component_slot;
            t.component_center_rows   = storage.canonical_component_center_rows;
            t.component_frame         = storage.canonical_component_frame;
            t.component_signature     = storage.canonical_component_signature;
            t.component_n_values      = storage.canonical_component_n_values;
            t.component_value_offsets = storage.canonical_component_value_offsets;
            t.center_offsets          = storage.canonical_center_offsets;
            t.block_product_offsets   = storage.canonical_block_product_offsets;
            t.block_slot_component_begin = view_of<i64, 2>(
                storage, "canonical/block_slot_component_begin",
                storage.canonical_block_slot_component_begin);
            t.product_shell_a   = storage.canonical_product_shell_a;
            t.product_shell_b   = storage.canonical_product_shell_b;
            t.product_m_a       = storage.canonical_product_m_a;
            t.product_m_b       = storage.canonical_product_m_b;
            t.product_signature = storage.canonical_product_signature;
            t.signature_offsets     = storage.channel_signature_offsets;
            t.channel_signed_order  = storage.channel_signed_order;
            t.channel_coefficient   = storage.channel_coefficient;
            t.channel_l_begin       = storage.channel_l_begin;
            t.channel_l_end         = storage.channel_l_end;
            t.channel_l_step        = storage.channel_l_step;
            t.channel_value_offset  = storage.channel_value_offset;
            t.transform_block_id      = storage.transform_block_id;
            t.transform_row_offsets   = storage.transform_row_offsets;
            t.transform_column_begin  = storage.transform_column_begin;
            t.transform_n_columns     = storage.transform_n_columns;
            t.transform_value_offsets = storage.transform_value_offsets;
            t.transform_row_positions = storage.transform_row_positions;
            t.transform_values        = storage.transform_values;
            t.shell_center_rows       = storage.shell_center_rows;
            t.shell_n                 = storage.shell_n;
            t.shell_l                 = storage.shell_l;
            t.shell_alpha             = storage.shell_alpha;
            t.shell_orbital_offsets   = storage.shell_orbital_offsets;
            t.shell_orbital_by_m      = storage.shell_orbital_by_m;
            return CanonicalLayout{t};
        }

    } // namespace

    // ------------------------------------------------------------------
    // Small view classes
    // ------------------------------------------------------------------

    Geometry::Geometry(span<const i32> center_ids, span<const i16> elements,
                       MdArray<f64, 2> coordinates) :
        center_ids_(center_ids), elements_(elements), coordinates_(coordinates) {
        if (elements_.size() != center_ids_.size() || coordinates_.extent(0) != center_ids_.size()
            || coordinates_.extent(1) != 3) {
            throw std::invalid_argument("Geometry arrays have inconsistent shapes");
        }
    }
    usize Geometry::size() const noexcept { return center_ids_.size(); }
    span<const i32> Geometry::center_ids() const noexcept { return center_ids_; }
    span<const i16> Geometry::elements() const noexcept { return elements_; }
    MdArray<f64, 2> Geometry::coordinates() const noexcept { return coordinates_; }
    Vec3 Geometry::center(usize row) const {
        if (row >= size()) {
            throw std::out_of_range("center row out of range");
        }
        return {coordinates_[row, 0], coordinates_[row, 1], coordinates_[row, 2]};
    }
    usize Geometry::row_for_id(i32 center_id) const {
        const auto iterator = std::ranges::find(center_ids_, center_id);
        if (iterator == center_ids_.end()) {
            throw std::out_of_range("unknown center_id");
        }
        return static_cast<usize>(iterator - center_ids_.begin());
    }

    BasisSet::BasisSet(span<const i32> indices, span<const i32> center_ids, span<const i16> n,
                       span<const i16> l, span<const i16> m, span<const f64> alphas,
                       span<const f64> normalizations) :
        indices_(indices), center_ids_(center_ids), n_(n), l_(l), m_(m), alphas_(alphas),
        normalizations_(normalizations) {
        const usize count = indices_.size();
        if (center_ids_.size() != count || n_.size() != count || l_.size() != count
            || m_.size() != count || alphas_.size() != count || normalizations_.size() != count) {
            throw std::invalid_argument("BasisSet arrays have inconsistent sizes");
        }
    }
    usize BasisSet::size() const noexcept { return indices_.size(); }
    Orbital BasisSet::orbital(usize orbital_index) const {
        if (orbital_index >= size()) {
            throw std::out_of_range("orbital index out of range");
        }
        return {indices_[orbital_index], center_ids_[orbital_index], n_[orbital_index],
                l_[orbital_index], m_[orbital_index], alphas_[orbital_index],
                normalizations_[orbital_index]};
    }
    span<const i32> BasisSet::indices() const noexcept { return indices_; }
    span<const i32> BasisSet::center_ids() const noexcept { return center_ids_; }
    span<const i16> BasisSet::n() const noexcept { return n_; }
    span<const i16> BasisSet::l() const noexcept { return l_; }
    span<const i16> BasisSet::m() const noexcept { return m_; }
    span<const f64> BasisSet::alphas() const noexcept { return alphas_; }
    span<const f64> BasisSet::normalizations() const noexcept { return normalizations_; }

    FilonNodes::FilonNodes(span<const f64> k, span<const f64> theta, span<const f64> x,
                           f64 k_max, f64 scale) :
        k_(k), theta_(theta), x_(x), k_max_(k_max), scale_(scale) {
        if (theta_.size() != k_.size() || x_.size() != k_.size()) {
            throw std::invalid_argument("momentum node arrays have different sizes");
        }
    }
    usize FilonNodes::size() const noexcept { return k_.size(); }
    span<const f64> FilonNodes::k() const noexcept { return k_; }
    span<const f64> FilonNodes::theta() const noexcept { return theta_; }
    span<const f64> FilonNodes::x() const noexcept { return x_; }
    f64 FilonNodes::k_max() const noexcept { return k_max_; }
    f64 FilonNodes::scale() const noexcept { return scale_; }

    HarmonicLayout::HarmonicLayout(span<const i16> ell, span<const i16> m,
                                   span<const i64> ell_offsets) :
        ell_(ell), m_(m), ell_offsets_(ell_offsets) {
        if (ell_.size() != m_.size()) {
            throw std::invalid_argument("harmonics/l and harmonics/m have different sizes");
        }
    }
    usize HarmonicLayout::size() const noexcept { return ell_.size(); }
    usize HarmonicLayout::lmax() const {
        if (ell_offsets_.size() < 2) {
            throw std::runtime_error("ell_offsets is invalid");
        }
        return ell_offsets_.size() - 2;
    }
    IndexRange HarmonicLayout::degree_range(usize degree) const {
        if (degree > lmax()) {
            throw std::out_of_range("harmonic degree out of range");
        }
        return {h5::nonnegative_index(ell_offsets_[degree], "harmonic begin offset"),
                h5::nonnegative_index(ell_offsets_[degree + 1], "harmonic end offset")};
    }
    usize HarmonicLayout::index(usize degree, i32 magnetic) const {
        if (degree > lmax()) {
            throw std::out_of_range("harmonic degree out of range");
        }
        if (magnetic < -static_cast<i32>(degree) || magnetic > static_cast<i32>(degree)) {
            throw std::out_of_range("|m| must not exceed ell");
        }
        return degree_range(degree).begin + static_cast<usize>(magnetic + static_cast<i32>(degree));
    }
    span<const i16> HarmonicLayout::ell() const noexcept { return ell_; }
    span<const i16> HarmonicLayout::m() const noexcept { return m_; }
    span<const i64> HarmonicLayout::ell_offsets() const noexcept { return ell_offsets_; }

    PairLayout::PairLayout(MdArray<i32, 2> pair_orbitals, MdArray<i32, 2> pair_center_ids,
                           MdArray<i32, 2> pair_index_lut, span<const i32> pair_block_ids,
                           MdArray<i32, 2> pair_component_ids, span<const i32> component_pair_ids,
                           span<const i32> component_center_ids,
                           span<const i32> component_center_rows,
                           MdArray<f64, 2> component_centers,
                           span<const i64> center_component_offsets) :
        pair_orbitals_(pair_orbitals), pair_center_ids_(pair_center_ids),
        pair_index_lut_(pair_index_lut), pair_block_ids_(pair_block_ids),
        pair_component_ids_(pair_component_ids), component_pair_ids_(component_pair_ids),
        component_center_ids_(component_center_ids),
        component_center_rows_(component_center_rows), component_centers_(component_centers),
        center_component_offsets_(center_component_offsets) {
        const u64 pair_count      = pair_orbitals_.extent(0);
        const u64 basis_count     = pair_index_lut_.extent(0);
        const u64 component_count = component_pair_ids_.size();
        if (pair_orbitals_.extent(1) != 2 || pair_center_ids_.extent(0) != pair_count
            || pair_center_ids_.extent(1) != 2 || pair_index_lut_.extent(1) != basis_count
            || pair_block_ids_.size() != pair_count || pair_component_ids_.extent(0) != pair_count
            || pair_component_ids_.extent(1) != 2 || component_center_ids_.size() != component_count
            || component_center_rows_.size() != component_count
            || component_centers_.extent(0) != component_count || component_centers_.extent(1) != 3
            || center_component_offsets_.size() < 2) {
            throw std::invalid_argument("PairLayout arrays have inconsistent shapes");
        }
    }
    usize PairLayout::n_basis() const noexcept { return pair_index_lut_.extent(0); }
    usize PairLayout::n_pairs() const noexcept { return pair_orbitals_.extent(0); }
    usize PairLayout::n_components() const noexcept { return component_pair_ids_.size(); }
    MdArray<i32, 2> PairLayout::pair_orbitals() const noexcept { return pair_orbitals_; }
    MdArray<i32, 2> PairLayout::pair_center_ids() const noexcept { return pair_center_ids_; }
    MdArray<i32, 2> PairLayout::pair_index_lut() const noexcept { return pair_index_lut_; }
    span<const i32> PairLayout::pair_block_ids() const noexcept { return pair_block_ids_; }
    MdArray<i32, 2> PairLayout::pair_component_ids() const noexcept { return pair_component_ids_; }
    span<const i32> PairLayout::component_pair_ids() const noexcept { return component_pair_ids_; }
    span<const i32> PairLayout::component_center_ids() const noexcept { return component_center_ids_; }
    span<const i32> PairLayout::component_center_rows() const noexcept { return component_center_rows_; }
    MdArray<f64, 2> PairLayout::component_centers() const noexcept { return component_centers_; }
    span<const i64> PairLayout::center_component_offsets() const noexcept { return center_component_offsets_; }
    IndexPair PairLayout::orbitals(usize pair_id_value) const {
        if (pair_id_value >= n_pairs()) {
            throw std::out_of_range("pair_id out of range");
        }
        return {pair_orbitals_[pair_id_value, 0], pair_orbitals_[pair_id_value, 1]};
    }
    ComponentIds PairLayout::components(usize pair_id_value) const {
        if (pair_id_value >= n_pairs()) {
            throw std::out_of_range("pair_id out of range");
        }
        return {pair_component_ids_[pair_id_value, 0], pair_component_ids_[pair_id_value, 1]};
    }
    usize PairLayout::pair_id(usize mu, usize nu) const {
        if (mu >= n_basis() || nu >= n_basis()) {
            throw std::out_of_range("basis-function index out of range");
        }
        return h5::nonnegative_index(pair_index_lut_[mu, nu], "pair_index_lut entry");
    }
    usize PairLayout::owning_pair(usize component_id) const {
        if (component_id >= n_components()) {
            throw std::out_of_range("component_id out of range");
        }
        return h5::nonnegative_index(component_pair_ids_[component_id], "component owner pair");
    }
    Vec3 PairLayout::component_center(usize component_id) const {
        if (component_id >= n_components()) {
            throw std::out_of_range("component_id out of range");
        }
        return {component_centers_[component_id, 0], component_centers_[component_id, 1],
                component_centers_[component_id, 2]};
    }
    usize PairLayout::component_center_row(usize component_id) const {
        if (component_id >= n_components()) {
            throw std::out_of_range("component_id out of range");
        }
        return h5::nonnegative_index(component_center_rows_[component_id], "component center row");
    }
    IndexRange PairLayout::center_component_range(usize center_row) const {
        if (center_row + 1 >= center_component_offsets_.size()) {
            throw std::out_of_range("center row out of range");
        }
        const usize begin = h5::nonnegative_index(center_component_offsets_[center_row],
                                                  "center component begin");
        const usize end = h5::nonnegative_index(center_component_offsets_[center_row + 1],
                                                "center component end");
        if (begin > end || end > n_components()) {
            throw std::runtime_error("center_component_offsets range is invalid");
        }
        return {begin, end};
    }
    usize PairLayout::packed_pair_pair_index(usize pair_p, usize pair_q) const {
        const usize pair_count = n_pairs();
        if (pair_p >= pair_count || pair_q >= pair_count) {
            throw std::out_of_range("pair ID out of range");
        }
        if (pair_p > pair_q) {
            std::swap(pair_p, pair_q);
        }
        return pair_p * (2 * pair_count - pair_p + 1) / 2 + (pair_q - pair_p);
    }
    usize PairLayout::packed_eri_index(usize mu, usize nu, usize lambda, usize sigma) const {
        return packed_pair_pair_index(pair_id(mu, nu), pair_id(lambda, sigma));
    }

    BlockLayout::BlockLayout(MdArray<i32, 2> center_ids, MdArray<i32, 2> center_rows,
                             span<const i64> pair_offsets, MdArray<i32, 3> center_component_ranges,
                             span<const f64> center_separation, span<const f64> beta_min,
                             span<const f64> r_max, MdArray<f64, 2> radial_panel_edges) :
        center_ids_(center_ids), center_rows_(center_rows), pair_offsets_(pair_offsets),
        center_component_ranges_(center_component_ranges), center_separation_(center_separation),
        beta_min_(beta_min), r_max_(r_max), radial_panel_edges_(radial_panel_edges) {
        const u64 block_count = center_ids_.extent(0);
        if (center_ids_.extent(1) != 2 || center_rows_.extent(0) != block_count
            || center_rows_.extent(1) != 2 || pair_offsets_.size() != block_count + 1
            || center_component_ranges_.extent(0) != block_count
            || center_component_ranges_.extent(1) != 2 || center_component_ranges_.extent(2) != 2
            || center_separation_.size() != block_count || beta_min_.size() != block_count
            || r_max_.size() != block_count || radial_panel_edges_.extent(0) != block_count) {
            throw std::invalid_argument("BlockLayout arrays have inconsistent shapes");
        }
    }
    usize BlockLayout::size() const noexcept { return center_ids_.extent(0); }
    usize BlockLayout::radial_panel_edge_count() const noexcept { return radial_panel_edges_.extent(1); }
    MdArray<i32, 2> BlockLayout::center_ids() const noexcept { return center_ids_; }
    MdArray<i32, 2> BlockLayout::center_rows() const noexcept { return center_rows_; }
    span<const i64> BlockLayout::pair_offsets() const noexcept { return pair_offsets_; }
    MdArray<i32, 3> BlockLayout::center_component_ranges() const noexcept { return center_component_ranges_; }
    span<const f64> BlockLayout::center_separation() const noexcept { return center_separation_; }
    span<const f64> BlockLayout::beta_min() const noexcept { return beta_min_; }
    span<const f64> BlockLayout::r_max() const noexcept { return r_max_; }
    MdArray<f64, 2> BlockLayout::radial_panel_edges() const noexcept { return radial_panel_edges_; }
    IndexPair BlockLayout::centers(usize block_id) const {
        if (block_id >= size()) {
            throw std::out_of_range("block_id out of range");
        }
        return {center_ids_[block_id, 0], center_ids_[block_id, 1]};
    }
    IndexPair BlockLayout::center_row_pair(usize block_id) const {
        if (block_id >= size()) {
            throw std::out_of_range("block_id out of range");
        }
        return {center_rows_[block_id, 0], center_rows_[block_id, 1]};
    }
    IndexRange BlockLayout::pair_range(usize block_id) const {
        if (block_id >= size()) {
            throw std::out_of_range("block_id out of range");
        }
        return {h5::nonnegative_index(pair_offsets_[block_id], "block pair begin"),
                h5::nonnegative_index(pair_offsets_[block_id + 1], "block pair end")};
    }
    IndexRange BlockLayout::center_component_range(usize block_id, usize slot) const {
        if (block_id >= size()) {
            throw std::out_of_range("block_id out of range");
        }
        if (slot > 1) {
            throw std::out_of_range("component-center slot must be 0 or 1");
        }
        const usize begin = h5::nonnegative_index(center_component_ranges_[block_id, slot, 0],
                                                  "block center component begin");
        const usize end = h5::nonnegative_index(center_component_ranges_[block_id, slot, 1],
                                                "block center component end");
        if (begin > end) {
            throw std::runtime_error("block center component range is inverted");
        }
        return {begin, end};
    }

    HarmonicRotations::HarmonicRotations(MdArray<i32, 2> index_lut, MdArray<i32, 2> center_rows,
                                         MdArray<f64, 2> directions, span<const i64> l_offsets,
                                         MdArray<c128, 2> real_to_u) :
        index_lut_(index_lut), center_rows_(center_rows), directions_(directions),
        l_offsets_(l_offsets), real_to_u_(real_to_u) {
        const u64 rotation_count = center_rows_.extent(0);
        if (index_lut_.extent(0) != index_lut_.extent(1) || center_rows_.extent(1) != 2
            || directions_.extent(0) != rotation_count || directions_.extent(1) != 3
            || l_offsets_.size() < 2 || real_to_u_.extent(0) != rotation_count) {
            throw std::invalid_argument("HarmonicRotations arrays have inconsistent shapes");
        }
    }
    usize HarmonicRotations::size() const noexcept { return center_rows_.extent(0); }
    usize HarmonicRotations::n_values() const noexcept { return real_to_u_.extent(1); }
    usize HarmonicRotations::lmax() const {
        if (l_offsets_.size() < 2) {
            throw std::runtime_error("rotations/l_offsets is invalid");
        }
        return l_offsets_.size() - 2;
    }
    MdArray<i32, 2> HarmonicRotations::index_lut() const noexcept { return index_lut_; }
    MdArray<i32, 2> HarmonicRotations::center_rows() const noexcept { return center_rows_; }
    MdArray<f64, 2> HarmonicRotations::directions() const noexcept { return directions_; }
    span<const i64> HarmonicRotations::l_offsets() const noexcept { return l_offsets_; }
    MdArray<c128, 2> HarmonicRotations::real_to_u() const noexcept { return real_to_u_; }
    i32 HarmonicRotations::record_id(usize x_row, usize y_row) const {
        if (x_row >= index_lut_.extent(0) || y_row >= index_lut_.extent(1)) {
            throw std::out_of_range("center row out of range");
        }
        return index_lut_[x_row, y_row];
    }
    IndexPair HarmonicRotations::record_rows(usize record) const {
        if (record >= size()) {
            throw std::out_of_range("rotation record out of range");
        }
        return {center_rows_[record, 0], center_rows_[record, 1]};
    }
    Vec3 HarmonicRotations::direction(usize record) const {
        if (record >= size()) {
            throw std::out_of_range("rotation record out of range");
        }
        return {directions_[record, 0], directions_[record, 1], directions_[record, 2]};
    }
    IndexRange HarmonicRotations::degree_range(usize degree) const {
        if (degree > lmax()) {
            throw std::out_of_range("rotation degree out of range");
        }
        const i64 begin = l_offsets_[degree];
        const i64 end   = l_offsets_[degree + 1];
        if (begin < 0 || end < begin) {
            throw std::runtime_error("rotations/l_offsets must be nonnegative and nondecreasing");
        }
        return {static_cast<usize>(begin), static_cast<usize>(end)};
    }
    span<const c128> HarmonicRotations::degree_block(usize record, usize degree) const {
        if (record >= size()) {
            throw std::out_of_range("rotation record out of range");
        }
        const IndexRange range = degree_range(degree);
        if (range.end > n_values()) {
            throw std::runtime_error("rotations/l_offsets exceed rotations/real_to_u extent");
        }
        return span<const c128>(real_to_u_.data_handle() + record * n_values() + range.begin,
                                range.size());
    }

    Frames::Frames(MdArray<i32, 2> center_rows, MdArray<f64, 2> directions,
                   MdArray<f64, 2> rotation_columns, span<const i64> column_offsets,
                   usize m_max) :
        center_rows_(center_rows), directions_(directions), rotation_columns_(rotation_columns),
        column_offsets_(column_offsets), m_max_(m_max) {
        const u64 count = center_rows_.extent(0);
        if (center_rows_.extent(1) != 2 || directions_.extent(0) != count
            || directions_.extent(1) != 3 || rotation_columns_.extent(0) != count
            || column_offsets_.size() < 2) {
            throw std::invalid_argument("Frames arrays have inconsistent shapes");
        }
    }
    usize Frames::size() const noexcept { return center_rows_.extent(0); }
    usize Frames::m_max() const noexcept { return m_max_; }
    usize Frames::lmax() const { return column_offsets_.size() - 2; }
    usize Frames::n_values() const noexcept { return rotation_columns_.extent(1); }
    MdArray<i32, 2> Frames::center_rows() const noexcept { return center_rows_; }
    MdArray<f64, 2> Frames::directions() const noexcept { return directions_; }
    MdArray<f64, 2> Frames::rotation_columns() const noexcept { return rotation_columns_; }
    span<const i64> Frames::column_offsets() const noexcept { return column_offsets_; }
    Vec3 Frames::direction(usize frame) const {
        if (frame >= size()) {
            throw std::out_of_range("frame out of range");
        }
        return {directions_[frame, 0], directions_[frame, 1], directions_[frame, 2]};
    }
    f64 Frames::rotation(usize frame, usize degree, i32 m, i32 m_prime) const {
        if (frame >= size() || degree > lmax()) {
            throw std::out_of_range("frame rotation index out of range");
        }
        const i32 ell = static_cast<i32>(degree);
        if (m < -ell || m > ell || m_prime < -static_cast<i32>(m_max_)
            || m_prime > static_cast<i32>(m_max_)) {
            throw std::out_of_range("frame rotation magnetic index out of range");
        }
        if (m_prime < -ell || m_prime > ell) {
            return 0.0;
        }
        const usize width = 2 * m_max_ + 1;
        const usize base  = h5::nonnegative_index(column_offsets_[degree], "frame column offset");
        return rotation_columns_[frame, base + static_cast<usize>(m + ell) * width
                                            + static_cast<usize>(m_prime + static_cast<i32>(m_max_))];
    }

    CanonicalLayout::CanonicalLayout(Tables tables) : tables_(tables) {
        const usize count = tables_.component_block.size();
        if (tables_.component_product.size() != count || tables_.component_slot.size() != count
            || tables_.component_center_rows.size() != count
            || tables_.component_frame.size() != count
            || tables_.component_signature.size() != count
            || tables_.component_n_values.size() != count
            || tables_.component_value_offsets.size() != count + 1
            || tables_.signature_offsets.size() < 1
            || tables_.channel_signed_order.size() != tables_.channel_l_begin.size()
            || tables_.channel_l_end.size() != tables_.channel_l_begin.size()
            || tables_.channel_l_step.size() != tables_.channel_l_begin.size()
            || tables_.channel_value_offset.size() != tables_.channel_l_begin.size()
            || tables_.channel_coefficient.size() != tables_.channel_l_begin.size()
            || tables_.transform_row_offsets.size() != tables_.transform_block_id.size() + 1
            || tables_.transform_value_offsets.size() != tables_.transform_block_id.size() + 1
            || tables_.transform_column_begin.size() != tables_.transform_block_id.size()
            || tables_.transform_n_columns.size() != tables_.transform_block_id.size()) {
            throw std::invalid_argument("CanonicalLayout arrays have inconsistent shapes");
        }
    }
    usize CanonicalLayout::n_components() const noexcept { return tables_.component_block.size(); }
    usize CanonicalLayout::n_products() const noexcept { return tables_.product_shell_a.size(); }
    usize CanonicalLayout::n_signatures() const noexcept { return tables_.signature_offsets.size() - 1; }
    usize CanonicalLayout::n_channels() const noexcept { return tables_.channel_l_begin.size(); }
    usize CanonicalLayout::n_transforms() const noexcept { return tables_.transform_block_id.size(); }
    usize CanonicalLayout::n_shells() const noexcept { return tables_.shell_l.size(); }
    usize CanonicalLayout::total_values() const noexcept {
        return static_cast<usize>(tables_.component_value_offsets.back());
    }
    usize CanonicalLayout::component_block(usize component) const {
        if (component >= n_components()) throw std::out_of_range("canonical component out of range");
        return h5::nonnegative_index(tables_.component_block[component], "component block");
    }
    usize CanonicalLayout::component_product(usize component) const {
        if (component >= n_components()) throw std::out_of_range("canonical component out of range");
        return h5::nonnegative_index(tables_.component_product[component], "component product");
    }
    usize CanonicalLayout::component_slot(usize component) const {
        if (component >= n_components()) throw std::out_of_range("canonical component out of range");
        return h5::nonnegative_index(tables_.component_slot[component], "component slot");
    }
    usize CanonicalLayout::component_center_row(usize component) const {
        if (component >= n_components()) throw std::out_of_range("canonical component out of range");
        return h5::nonnegative_index(tables_.component_center_rows[component], "component center row");
    }
    i32 CanonicalLayout::component_frame(usize component) const {
        if (component >= n_components()) throw std::out_of_range("canonical component out of range");
        return tables_.component_frame[component];
    }
    usize CanonicalLayout::component_signature(usize component) const {
        if (component >= n_components()) throw std::out_of_range("canonical component out of range");
        return h5::nonnegative_index(tables_.component_signature[component], "component signature");
    }
    usize CanonicalLayout::component_n_values(usize component) const {
        if (component >= n_components()) throw std::out_of_range("canonical component out of range");
        return h5::nonnegative_index(tables_.component_n_values[component], "component n_values");
    }
    usize CanonicalLayout::component_value_offset(usize component) const {
        if (component > n_components()) throw std::out_of_range("canonical component out of range");
        return h5::nonnegative_index(tables_.component_value_offsets[component], "component value offset");
    }
    IndexRange CanonicalLayout::center_component_range(usize center_row) const {
        if (center_row + 1 >= tables_.center_offsets.size()) {
            throw std::out_of_range("center row out of range");
        }
        const usize begin = h5::nonnegative_index(tables_.center_offsets[center_row], "canonical center begin");
        const usize end   = h5::nonnegative_index(tables_.center_offsets[center_row + 1], "canonical center end");
        if (begin > end || end > n_components()) {
            throw std::runtime_error("canonical/center_offsets range is invalid");
        }
        return {begin, end};
    }
    usize CanonicalLayout::block_product_count(usize block_id) const {
        if (block_id + 1 >= tables_.block_product_offsets.size()) {
            throw std::out_of_range("block out of range");
        }
        return static_cast<usize>(tables_.block_product_offsets[block_id + 1]
                                  - tables_.block_product_offsets[block_id]);
    }
    i64 CanonicalLayout::block_slot_component_begin(usize block_id, usize slot) const {
        if (block_id >= tables_.block_slot_component_begin.extent(0) || slot > 1) {
            throw std::out_of_range("block slot out of range");
        }
        return tables_.block_slot_component_begin[block_id, slot];
    }
    IndexRange CanonicalLayout::signature_channel_range(usize signature) const {
        if (signature >= n_signatures()) {
            throw std::out_of_range("signature out of range");
        }
        return {h5::nonnegative_index(tables_.signature_offsets[signature], "signature begin"),
                h5::nonnegative_index(tables_.signature_offsets[signature + 1], "signature end")};
    }
    Channel CanonicalLayout::channel(usize index) const {
        if (index >= n_channels()) {
            throw std::out_of_range("channel out of range");
        }
        return Channel{.signed_order = tables_.channel_signed_order[index],
                       .coefficient  = tables_.channel_coefficient[index],
                       .l_begin      = tables_.channel_l_begin[index],
                       .l_end        = tables_.channel_l_end[index],
                       .l_step       = tables_.channel_l_step[index],
                       .value_offset = tables_.channel_value_offset[index]};
    }

    // ------------------------------------------------------------------
    // Validation
    // ------------------------------------------------------------------

    namespace {

        [[nodiscard]] vec<ArchiveField> read_fields(const CacheStorage& storage) {
            return storage.field_list;
        }

        void validate_structure(const PairCache& cache, const CacheStorage& storage) {
            const Metadata&       metadata  = cache.metadata;
            const Geometry&       geometry  = cache.geometry;
            const BasisSet&       basis     = cache.basis;
            const HarmonicLayout& harmonics = cache.harmonics;
            const PairLayout&     pairs     = cache.pairs;
            const BlockLayout&    blocks    = cache.blocks;
            const CacheSizes&     sizes     = metadata.sizes;

            const usize center_count    = geometry.size();
            const usize basis_count     = basis.size();
            const usize pair_count      = pairs.n_pairs();
            const usize component_count = pairs.n_components();
            const usize block_count     = blocks.size();
            const usize k_count         = cache.momentum.size();
            const usize harmonic_count  = harmonics.size();
            const usize lmax            = sizes.lmax;

            require_shape(storage, "radial/values", {sizes.n_radial_values});
            require_shape(storage, "momentum/k_nodes", {k_count});
            require_shape(storage, "momentum/theta_nodes", {k_count});
            require_shape(storage, "momentum/chebyshev_x", {k_count});
            const usize n_low = metadata.numerical.k_nodes;
            if (k_count != sizes.n_k || k_count != n_low + metadata.tail.n_nodes || n_low == 0) {
                throw std::runtime_error("momentum node count disagrees with metadata");
            }
            if (!std::ranges::is_sorted(cache.momentum.k()) || cache.momentum.k().front() <= 0.0) {
                throw std::runtime_error("k_nodes must be strictly ascending and positive");
            }
            for (usize i = 1; i < k_count; ++i) {
                if (!(cache.momentum.k()[i] > cache.momentum.k()[i - 1])) {
                    throw std::runtime_error("k_nodes must be strictly ascending");
                }
            }
            if (!(cache.momentum.k()[n_low - 1] < metadata.numerical.k_max)) {
                throw std::runtime_error("k_nodes must lie inside (0, k_max)");
            }
            if (metadata.tail.n_nodes > 0) {
                // The tail starts where the low band ends and lies above it.
                if (!(cache.momentum.k()[n_low] > metadata.numerical.k_max)) {
                    throw std::runtime_error("tail k_nodes must lie above k_max");
                }
                if (std::abs(metadata.tail.k_match - metadata.numerical.k_max) > 1e-12 * metadata.numerical.k_max) {
                    throw std::runtime_error("tail k_match disagrees with k_max");
                }
                if (!(metadata.tail.beta_cap > 0.0) || !(metadata.tail.scale2 > 0.0) || metadata.tail.method.empty()) {
                    throw std::runtime_error("tail extension metadata is incomplete");
                }
            }

            require_shape(storage, "harmonics/l", {harmonic_count});
            require_shape(storage, "harmonics/m", {harmonic_count});
            require_shape(storage, "harmonics/ell_offsets", {lmax + 2});
            if (harmonic_count != (lmax + 1) * (lmax + 1)) {
                throw std::runtime_error("n_harmonics != (lmax+1)^2");
            }
            h5::validate_offsets("harmonics/ell_offsets", harmonics.ell_offsets(), harmonic_count);
            for (usize degree = 0; degree <= lmax; ++degree) {
                const IndexRange range = harmonics.degree_range(degree);
                if (range.size() != 2 * degree + 1) {
                    throw std::runtime_error("invalid harmonic block width");
                }
                for (i32 magnetic = -static_cast<i32>(degree); magnetic <= static_cast<i32>(degree);
                     ++magnetic) {
                    const usize h = harmonics.index(degree, magnetic);
                    if (harmonics.ell()[h] != static_cast<i16>(degree)
                        || harmonics.m()[h] != static_cast<i16>(magnetic)) {
                        throw std::runtime_error("invalid harmonic ordering");
                    }
                }
            }

            require_shape(storage, "geometry/center_ids", {center_count});
            require_shape(storage, "geometry/center_elements", {center_count});
            require_shape(storage, "geometry/center_coordinates", {center_count, 3});
            require_shape(storage, "basis/orbital_indices", {basis_count});
            require_shape(storage, "basis/orbital_center_ids", {basis_count});
            require_shape(storage, "basis/orbital_n", {basis_count});
            require_shape(storage, "basis/orbital_l", {basis_count});
            require_shape(storage, "basis/orbital_m", {basis_count});
            require_shape(storage, "basis/orbital_alphas", {basis_count});
            require_shape(storage, "basis/orbital_norms", {basis_count});

            if (pair_count != basis_count * (basis_count + 1) / 2) {
                throw std::runtime_error("cache does not contain N(N+1)/2 pairs");
            }
            require_shape(storage, "pairs/orbitals", {pair_count, 2});
            require_shape(storage, "pairs/center_ids", {pair_count, 2});
            require_shape(storage, "pairs/index_lut", {basis_count, basis_count});
            require_shape(storage, "pairs/block_id", {pair_count});
            require_shape(storage, "pairs/component_ids", {pair_count, 2});
            require_shape(storage, "components/pair_ids", {component_count});
            require_shape(storage, "components/center_ids", {component_count});
            require_shape(storage, "components/center_rows", {component_count});
            require_shape(storage, "components/centers", {component_count, 3});
            require_shape(storage, "components/center_offsets", {center_count + 1});
            require_shape(storage, "blocks/center_ids", {block_count, 2});
            require_shape(storage, "blocks/center_rows", {block_count, 2});
            require_shape(storage, "blocks/pair_offsets", {block_count + 1});
            require_shape(storage, "blocks/center_component_ranges", {block_count, 2, 2});
            require_shape(storage, "blocks/center_separation", {block_count});
            require_shape(storage, "blocks/beta_min", {block_count});
            require_shape(storage, "blocks/r_max", {block_count});
            require_shape(storage, "blocks/radial_panel_edges",
                          {block_count, metadata.numerical.radial_panels + 1});

            h5::validate_offsets("blocks/pair_offsets", blocks.pair_offsets(), pair_count);
            h5::validate_offsets("components/center_offsets", pairs.center_component_offsets(),
                                 component_count);

            const auto block_ids             = pairs.pair_block_ids();
            const auto pair_centers          = pairs.pair_center_ids();
            const auto pair_components       = pairs.pair_component_ids();
            const auto component_center_ids  = pairs.component_center_ids();
            const auto component_pairs       = pairs.component_pair_ids();
            const auto component_center_rows = pairs.component_center_rows();

            for (usize center_row = 0; center_row < center_count; ++center_row) {
                const IndexRange components = pairs.center_component_range(center_row);
                for (usize component = components.begin; component < components.end; ++component) {
                    if (pairs.component_center_row(component) != center_row) {
                        throw std::runtime_error(
                            "center_component_offsets disagree with component_center_rows");
                    }
                    if (component > components.begin
                        && component_pairs[component] <= component_pairs[component - 1]) {
                        throw std::runtime_error(
                            "component pair IDs must be strictly increasing within a center");
                    }
                }
            }

            std::vector<bool> component_covered(component_count, false);
            for (usize block = 0; block < block_count; ++block) {
                const IndexRange pair_range = blocks.pair_range(block);
                const IndexPair  centers    = blocks.centers(block);
                const IndexPair  rows       = blocks.center_row_pair(block);
                for (usize slot = 0; slot < 2; ++slot) {
                    const IndexRange components = blocks.center_component_range(block, slot);
                    if (components.end > component_count) {
                        throw std::runtime_error("block center component range exceeds n_components");
                    }
                    if (components.empty()) {
                        if (slot == 0 || centers.first != centers.second) {
                            throw std::runtime_error(
                                "only a same-center block's slot 1 component range may be empty");
                        }
                        continue;
                    }
                    if (slot == 1 && centers.first == centers.second) {
                        throw std::runtime_error("same-center block has a second component range");
                    }
                    if (components.size() != pair_range.size()) {
                        throw std::runtime_error(
                            "block center component count does not match block pair count");
                    }
                    const i32 slot_center_id  = slot == 0 ? centers.first : centers.second;
                    const i32 slot_center_row = slot == 0 ? rows.first : rows.second;
                    for (usize local = 0; local < pair_range.size(); ++local) {
                        const usize pair      = pair_range.begin + local;
                        const usize component = components.begin + local;
                        if (pairs.owning_pair(component) != pair
                            || pair_components[pair, slot] != static_cast<i32>(component)
                            || component_center_ids[component] != slot_center_id
                            || component_center_rows[component] != slot_center_row) {
                            throw std::runtime_error("block center component mapping is inconsistent");
                        }
                        if (component_covered[component]) {
                            throw std::runtime_error("block center component ranges overlap");
                        }
                        component_covered[component] = true;
                    }
                }
                for (usize local = 0; local < pair_range.size(); ++local) {
                    const usize pair = pair_range.begin + local;
                    if (h5::nonnegative_index(block_ids[pair], "pair block id") != block) {
                        throw std::runtime_error("pair_block_id disagrees with block_pair_offsets");
                    }
                    if (pair_centers[pair, 0] != centers.first || pair_centers[pair, 1] != centers.second) {
                        throw std::runtime_error("pair_center_ids disagree with block_center_ids");
                    }
                    if (centers.first == centers.second && pair_components[pair, 1] != -1) {
                        throw std::runtime_error("same-center pair has an unexpected second component");
                    }
                }
            }
            for (usize component = 0; component < component_count; ++component) {
                if (!component_covered[component]) {
                    throw std::runtime_error("block center component ranges do not cover every component");
                }
            }

            if (sizes.n_centers != center_count || sizes.n_basis_functions != basis_count
                || sizes.n_pairs != pair_count || sizes.n_components != component_count
                || sizes.n_atom_pair_blocks != block_count || sizes.n_harmonics != harmonic_count
                || sizes.lmax != harmonics.lmax() || metadata.numerical.lmax != harmonics.lmax()) {
                throw std::runtime_error("metadata sizes disagree with the dataset shapes");
            }
            if (sizes.n_unique_eris != pair_count * (pair_count + 1) / 2) {
                throw std::runtime_error("metadata n_unique_eris is inconsistent");
            }

            const auto pair_lut = pairs.pair_index_lut();
            for (usize mu = 0; mu < basis_count; ++mu) {
                for (usize nu = 0; nu < basis_count; ++nu) {
                    if (pair_lut[mu, nu] != pair_lut[nu, mu]) {
                        throw std::runtime_error("pair_index_lut is not symmetric");
                    }
                }
            }
            const auto orbital_pairs = pairs.pair_orbitals();
            for (usize pair = 0; pair < pair_count; ++pair) {
                const i32 mu = orbital_pairs[pair, 0];
                const i32 nu = orbital_pairs[pair, 1];
                if (mu < 0 || nu < 0 || mu > nu || static_cast<usize>(nu) >= basis_count) {
                    throw std::runtime_error("invalid pair_orbitals entry");
                }
                if (pairs.pair_id(static_cast<usize>(mu), static_cast<usize>(nu)) != pair) {
                    throw std::runtime_error("pair_index_lut disagrees with pair_orbitals");
                }
            }

            for (usize component = 0; component < component_count; ++component) {
                const usize row      = geometry.row_for_id(component_center_ids[component]);
                const Vec3  expected = geometry.center(row);
                const Vec3  actual   = pairs.component_center(component);
                if (!nearly_equal(expected.x, actual.x) || !nearly_equal(expected.y, actual.y)
                    || !nearly_equal(expected.z, actual.z)) {
                    throw std::runtime_error("component_centers disagree with center_coordinates");
                }
                if (pairs.component_center_row(component) != row) {
                    throw std::runtime_error("component_center_rows disagree with component_center_ids");
                }
            }
            for (usize block = 0; block < block_count; ++block) {
                const IndexPair rows  = blocks.center_row_pair(block);
                const IndexPair ids   = blocks.centers(block);
                const usize     row_a = h5::nonnegative_index(rows.first, "block center row");
                const usize     row_b = h5::nonnegative_index(rows.second, "block center row");
                if (row_a >= center_count || row_b >= center_count
                    || geometry.center_ids()[row_a] != ids.first
                    || geometry.center_ids()[row_b] != ids.second) {
                    throw std::runtime_error("block_center_rows disagree with block_center_ids");
                }
            }

            // ---- rotations --------------------------------------------------
            const HarmonicRotations& rotations       = cache.rotations;
            const usize              rotation_count  = rotations.size();
            const usize              rotation_values = rotations.n_values();
            require_shape(storage, "rotations/index_lut", {center_count, center_count});
            require_shape(storage, "rotations/center_rows", {rotation_count, 2});
            require_shape(storage, "rotations/directions", {rotation_count, 3});
            require_shape(storage, "rotations/l_offsets", {lmax + 2});
            require_shape(storage, "rotations/real_to_u", {rotation_count, rotation_values});
            if (sizes.n_rotations != rotation_count
                || sizes.n_rotation_values_per_direction != rotation_values) {
                throw std::runtime_error("metadata rotation sizes disagree with the dataset shapes");
            }
            usize expected_offset = 0;
            for (usize degree = 0; degree <= rotations.lmax(); ++degree) {
                const IndexRange range = rotations.degree_range(degree);
                const usize      width = 2 * degree + 1;
                if (range.begin != expected_offset || range.size() != width * width) {
                    throw std::runtime_error("rotation l_offsets do not follow contiguous (2l+1)^2 blocks");
                }
                expected_offset = range.end;
            }
            if (expected_offset != rotation_values) {
                throw std::runtime_error("rotation l_offsets has an incorrect final offset");
            }
            const auto rotation_lut = rotations.index_lut();
            for (usize x_row = 0; x_row < center_count; ++x_row) {
                for (usize y_row = 0; y_row < center_count; ++y_row) {
                    const i32 record = rotation_lut[x_row, y_row];
                    if (x_row == y_row && record != -1) {
                        throw std::runtime_error("rotation index_lut diagonal must be -1");
                    }
                    if (record < -1 || record >= static_cast<i32>(rotation_count)) {
                        throw std::runtime_error("rotation index_lut entry out of range");
                    }
                }
            }
            for (usize record = 0; record < rotation_count; ++record) {
                const IndexPair rows  = rotations.record_rows(record);
                const usize     x_row = h5::nonnegative_index(rows.first, "rotation x row");
                const usize     y_row = h5::nonnegative_index(rows.second, "rotation y row");
                if (x_row >= center_count || y_row >= center_count || x_row == y_row) {
                    throw std::runtime_error("rotation center_rows entry is invalid");
                }
                if (rotation_lut[x_row, y_row] != static_cast<i32>(record)) {
                    throw std::runtime_error("rotation index_lut disagrees with rotation center_rows");
                }
                const Vec3 displacement = geometry.center(x_row) - geometry.center(y_row);
                const f64  distance     = displacement.norm();
                if (!(distance > 0.0)) {
                    throw std::runtime_error("rotation record has zero displacement");
                }
                const Vec3 direction = rotations.direction(record);
                if (!nearly_equal(direction.x, displacement.x / distance)
                    || !nearly_equal(direction.y, displacement.y / distance)
                    || !nearly_equal(direction.z, displacement.z / distance)
                    || !nearly_equal(direction.norm(), 1.0)) {
                    throw std::runtime_error("rotation directions disagree with center_coordinates");
                }
            }

            // ---- frames -----------------------------------------------------
            const Frames& frames = cache.frames;
            require_shape(storage, "frames/center_rows", {sizes.n_frames, 2});
            require_shape(storage, "frames/directions", {sizes.n_frames, 3});
            require_shape(storage, "frames/rotation_columns",
                          {sizes.n_frames, sizes.n_frame_rotation_values});
            require_shape(storage, "frames/column_offsets", {lmax + 2});
            {
                usize expected = 0;
                const usize width = 2 * sizes.m_max + 1;
                for (usize degree = 0; degree <= lmax; ++degree) {
                    if (static_cast<usize>(frames.column_offsets()[degree]) != expected) {
                        throw std::runtime_error("frames/column_offsets are inconsistent");
                    }
                    expected += (2 * degree + 1) * width;
                }
                if (static_cast<usize>(frames.column_offsets()[lmax + 1]) != expected
                    || expected != sizes.n_frame_rotation_values) {
                    throw std::runtime_error("frames/column_offsets final offset is inconsistent");
                }
            }
            for (usize frame = 0; frame < frames.size(); ++frame) {
                const auto rows  = frames.center_rows();
                const usize row_a = h5::nonnegative_index(rows[frame, 0], "frame row a");
                const usize row_b = h5::nonnegative_index(rows[frame, 1], "frame row b");
                if (row_a >= center_count || row_b >= center_count || row_a >= row_b) {
                    throw std::runtime_error("frame center rows must satisfy a < b");
                }
                const Vec3 displacement = geometry.center(row_b) - geometry.center(row_a);
                const f64  distance     = displacement.norm();
                const Vec3 direction    = frames.direction(frame);
                if (!(distance > 0.0) || !nearly_equal(direction.x, displacement.x / distance)
                    || !nearly_equal(direction.y, displacement.y / distance)
                    || !nearly_equal(direction.z, displacement.z / distance)) {
                    throw std::runtime_error("frame direction disagrees with its centre rows");
                }
            }

            // ---- canonical layout --------------------------------------------
            const CanonicalLayout& canonical = cache.canonical;
            const usize            n_canon   = sizes.n_canonical_components;
            require_shape(storage, "canonical/component_block", {n_canon});
            require_shape(storage, "canonical/component_product", {n_canon});
            require_shape(storage, "canonical/component_slot", {n_canon});
            require_shape(storage, "canonical/component_center_rows", {n_canon});
            require_shape(storage, "canonical/component_frame", {n_canon});
            require_shape(storage, "canonical/component_signature", {n_canon});
            require_shape(storage, "canonical/component_n_values", {n_canon});
            require_shape(storage, "canonical/component_value_offsets", {n_canon + 1});
            require_shape(storage, "canonical/center_offsets", {center_count + 1});
            require_shape(storage, "canonical/block_product_offsets", {block_count + 1});
            require_shape(storage, "canonical/block_slot_component_begin", {block_count, 2});
            require_shape(storage, "canonical/product_shell_a", {sizes.n_canonical_products});
            require_shape(storage, "canonical/product_shell_b", {sizes.n_canonical_products});
            require_shape(storage, "canonical/product_m_a", {sizes.n_canonical_products});
            require_shape(storage, "canonical/product_m_b", {sizes.n_canonical_products});
            require_shape(storage, "canonical/product_signature", {sizes.n_canonical_products});
            require_shape(storage, "channels/signature_offsets", {sizes.n_signatures + 1});
            require_shape(storage, "channels/signed_order", {sizes.n_channels});
            require_shape(storage, "channels/coefficient", {sizes.n_channels});
            require_shape(storage, "channels/l_begin", {sizes.n_channels});
            require_shape(storage, "channels/l_end", {sizes.n_channels});
            require_shape(storage, "channels/l_step", {sizes.n_channels});
            require_shape(storage, "channels/value_offset", {sizes.n_channels});
            require_shape(storage, "transforms/block_id", {sizes.n_transform_subblocks});
            require_shape(storage, "transforms/row_offsets", {sizes.n_transform_subblocks + 1});
            require_shape(storage, "transforms/column_begin", {sizes.n_transform_subblocks});
            require_shape(storage, "transforms/n_columns", {sizes.n_transform_subblocks});
            require_shape(storage, "transforms/value_offsets", {sizes.n_transform_subblocks + 1});
            require_shape(storage, "transforms/row_positions", {sizes.n_transform_rows});
            require_shape(storage, "transforms/values", {sizes.n_transform_values});
            require_shape(storage, "shells/center_rows", {sizes.n_shells});
            require_shape(storage, "shells/n", {sizes.n_shells});
            require_shape(storage, "shells/l", {sizes.n_shells});
            require_shape(storage, "shells/alpha", {sizes.n_shells});
            require_shape(storage, "shells/orbital_offsets", {sizes.n_shells + 1});
            require_shape(storage, "shells/orbital_by_m", {sizes.n_shell_orbital_slots});

            const auto& t = canonical.tables();
            h5::validate_offsets("canonical/center_offsets", t.center_offsets, n_canon);
            h5::validate_offsets("canonical/block_product_offsets", t.block_product_offsets,
                                 sizes.n_canonical_products);
            h5::validate_offsets("channels/signature_offsets", t.signature_offsets, sizes.n_channels);
            h5::validate_offsets("transforms/row_offsets", t.transform_row_offsets, sizes.n_transform_rows);
            h5::validate_offsets("transforms/value_offsets", t.transform_value_offsets,
                                 sizes.n_transform_values);
            if (t.component_value_offsets.front() != 0
                || static_cast<usize>(t.component_value_offsets.back()) != sizes.n_radial_values
                || cache.radial.size() != sizes.n_radial_values) {
                throw std::runtime_error("canonical value offsets disagree with radial/values");
            }
            usize max_order = 0;
            for (usize channel = 0; channel < sizes.n_channels; ++channel) {
                const Channel c = canonical.channel(channel);
                if (c.l_step < 1 || c.l_begin < 0 || c.l_end < c.l_begin
                    || static_cast<usize>(c.l_end) > lmax
                    || c.l_begin < std::abs(c.signed_order)) {
                    throw std::runtime_error("channel degree range is invalid");
                }
                max_order = std::max<usize>(max_order, static_cast<usize>(std::abs(c.signed_order)));
            }
            if (sizes.n_channels != 0 && max_order != sizes.m_max) {
                throw std::runtime_error("m_max disagrees with the channel orders");
            }
            vec<usize> signature_values(sizes.n_signatures, 0);
            for (usize signature = 0; signature < sizes.n_signatures; ++signature) {
                const IndexRange range = canonical.signature_channel_range(signature);
                usize            total = 0;
                for (usize channel = range.begin; channel < range.end; ++channel) {
                    const Channel c = canonical.channel(channel);
                    if (static_cast<usize>(c.value_offset) != total) {
                        throw std::runtime_error("channel value offsets are not contiguous");
                    }
                    total += c.n_values();
                }
                signature_values[signature] = total;
            }
            for (usize component = 0; component < n_canon; ++component) {
                const usize signature = canonical.component_signature(component);
                if (signature >= sizes.n_signatures) {
                    throw std::runtime_error("canonical component signature out of range");
                }
                if (canonical.component_n_values(component) != signature_values[signature]) {
                    throw std::runtime_error("component n_values disagree with its signature");
                }
                const i64 expected_offset =
                    t.component_value_offsets[component]
                    + static_cast<i64>(canonical.component_n_values(component) * k_count);
                if (t.component_value_offsets[component + 1] != expected_offset) {
                    throw std::runtime_error("component value offsets disagree with n_values * n_k");
                }
                const i32 frame = canonical.component_frame(component);
                if (frame < -1 || frame >= static_cast<i32>(sizes.n_frames)) {
                    throw std::runtime_error("canonical component frame out of range");
                }
                const usize block = canonical.component_block(component);
                if (block >= block_count) {
                    throw std::runtime_error("canonical component block out of range");
                }
                const IndexPair rows = blocks.center_row_pair(block);
                const usize slot     = canonical.component_slot(component);
                const usize expected_row =
                    slot == 0 ? h5::nonnegative_index(rows.first, "row") : h5::nonnegative_index(rows.second, "row");
                if (slot > 1 || canonical.component_center_row(component) != expected_row) {
                    throw std::runtime_error("canonical component slot/centre row are inconsistent");
                }
                if ((rows.first == rows.second) != (frame < 0)) {
                    throw std::runtime_error("same-centre components must use the global frame and vice versa");
                }
                if (canonical.component_product(component) >= canonical.block_product_count(block)) {
                    throw std::runtime_error("canonical component product index out of range");
                }
            }
            for (usize center_row = 0; center_row < center_count; ++center_row) {
                const IndexRange range = canonical.center_component_range(center_row);
                for (usize component = range.begin; component < range.end; ++component) {
                    if (canonical.component_center_row(component) != center_row) {
                        throw std::runtime_error("canonical center offsets disagree with component rows");
                    }
                }
            }
            for (usize block = 0; block < block_count; ++block) {
                const IndexPair rows  = blocks.center_row_pair(block);
                const usize count     = canonical.block_product_count(block);
                for (usize slot = 0; slot < 2; ++slot) {
                    const i64 begin = canonical.block_slot_component_begin(block, slot);
                    if (slot == 1 && rows.first == rows.second) {
                        if (begin != -1) {
                            throw std::runtime_error("same-centre block has a slot-1 canonical range");
                        }
                        continue;
                    }
                    if (begin < 0 || static_cast<usize>(begin) + count > n_canon) {
                        throw std::runtime_error("block slot canonical component range is invalid");
                    }
                    for (usize product = 0; product < count; ++product) {
                        const usize component = static_cast<usize>(begin) + product;
                        if (canonical.component_block(component) != block
                            || canonical.component_slot(component) != slot
                            || canonical.component_product(component) != product) {
                            throw std::runtime_error("canonical block slot components are not contiguous");
                        }
                    }
                    // Same-centre blocks: canonical products are the packed pairs (K = I).
                    if (rows.first == rows.second && count != blocks.pair_range(block).size()) {
                        throw std::runtime_error("same-centre block product count differs from its pair count");
                    }
                }
            }
            // Transforms: every pair of a two-centre block appears in exactly one row.
            {
                vec<i32> pair_rows(pair_count, 0);
                for (usize sub = 0; sub < sizes.n_transform_subblocks; ++sub) {
                    const usize block = h5::nonnegative_index(t.transform_block_id[sub], "transform block");
                    if (block >= block_count) {
                        throw std::runtime_error("transform block id out of range");
                    }
                    const IndexPair rows = blocks.center_row_pair(block);
                    if (rows.first == rows.second) {
                        throw std::runtime_error("same-centre blocks must not carry transforms");
                    }
                    const IndexRange pair_range = blocks.pair_range(block);
                    const usize n_rows = static_cast<usize>(t.transform_row_offsets[sub + 1] - t.transform_row_offsets[sub]);
                    const usize n_cols = h5::nonnegative_index(t.transform_n_columns[sub], "transform columns");
                    const usize column_begin = h5::nonnegative_index(t.transform_column_begin[sub], "transform column begin");
                    if (column_begin + n_cols > canonical.block_product_count(block)) {
                        throw std::runtime_error("transform columns exceed the block's products");
                    }
                    if (static_cast<usize>(t.transform_value_offsets[sub + 1] - t.transform_value_offsets[sub]) != n_rows * n_cols) {
                        throw std::runtime_error("transform value count disagrees with rows x columns");
                    }
                    for (usize r = 0; r < n_rows; ++r) {
                        const usize position = h5::nonnegative_index(
                            t.transform_row_positions[static_cast<usize>(t.transform_row_offsets[sub]) + r], "transform row");
                        if (position >= pair_range.size()) {
                            throw std::runtime_error("transform row position exceeds the block pair count");
                        }
                        ++pair_rows[pair_range.begin + position];
                    }
                }
                for (usize block = 0; block < block_count; ++block) {
                    const IndexPair  rows       = blocks.center_row_pair(block);
                    const IndexRange pair_range = blocks.pair_range(block);
                    const i32 expected = rows.first == rows.second ? 0 : 1;
                    for (usize pair = pair_range.begin; pair < pair_range.end; ++pair) {
                        if (pair_rows[pair] != expected) {
                            throw std::runtime_error("every two-centre pair needs exactly one transform row");
                        }
                    }
                }
            }
        }

        void validate_rotation_coverage(const PairCache& cache) {
            const HarmonicRotations& rotations    = cache.rotations;
            const Geometry&          geometry     = cache.geometry;
            const usize              center_count = geometry.size();
            const auto               rotation_lut = rotations.index_lut();
            for (usize x_row = 0; x_row < center_count; ++x_row) {
                for (usize y_row = 0; y_row < center_count; ++y_row) {
                    const i32 record = rotation_lut[x_row, y_row];
                    if (record < 0) {
                        continue;
                    }
                    const IndexPair rows = rotations.record_rows(static_cast<usize>(record));
                    if (rows.first != static_cast<i32>(x_row) || rows.second != static_cast<i32>(y_row)) {
                        throw std::runtime_error(
                            "rotation index_lut[" + std::to_string(x_row) + "," + std::to_string(y_row)
                            + "] aliases record " + std::to_string(record) + ", which belongs to rows ("
                            + std::to_string(rows.first) + "," + std::to_string(rows.second) + ")");
                    }
                }
            }
            std::vector<bool> active(center_count, false);
            for (const i32 row : cache.pairs.component_center_rows()) {
                active[h5::nonnegative_index(row, "component center row")] = true;
            }
            for (usize x_row = 0; x_row < center_count; ++x_row) {
                if (!active[x_row]) continue;
                for (usize y_row = 0; y_row < center_count; ++y_row) {
                    if (!active[y_row]) continue;
                    const Vec3 displacement = geometry.center(x_row) - geometry.center(y_row);
                    const i32  record       = rotation_lut[x_row, y_row];
                    if (displacement.norm() > 0.0) {
                        if (record < 0) {
                            throw std::runtime_error(
                                "active nonzero displacement (" + std::to_string(x_row) + ","
                                + std::to_string(y_row) + ") has no directed rotation record");
                        }
                    } else if (record != -1) {
                        throw std::runtime_error("zero displacement (" + std::to_string(x_row) + ","
                                                 + std::to_string(y_row)
                                                 + ") must have rotation index_lut entry -1");
                    }
                }
            }
        }

        void validate_rotation_finite(const PairCache& cache) {
            const HarmonicRotations& rotations = cache.rotations;
            const auto               values    = rotations.real_to_u();
            for (usize record = 0; record < rotations.size(); ++record) {
                for (usize value = 0; value < rotations.n_values(); ++value) {
                    const c128 z = values[record, value];
                    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
                        throw std::runtime_error("rotations/real_to_u contains NaN or infinity (record "
                                                 + std::to_string(record) + ", value "
                                                 + std::to_string(value) + ")");
                    }
                }
            }
            for (const f64 value : cache.frames.rotation_columns().data_handle() == nullptr
                                        ? span<const f64>{}
                                        : span<const f64>{cache.frames.rotation_columns().data_handle(),
                                                          cache.frames.size() * cache.frames.n_values()}) {
                if (!std::isfinite(value)) {
                    throw std::runtime_error("frames/rotation_columns contains NaN or infinity");
                }
            }
        }

        void validate_rotation_unitarity(const PairCache& cache) {
            const HarmonicRotations& rotations = cache.rotations;
            for (usize record = 0; record < rotations.size(); ++record) {
                for (usize degree = 0; degree <= rotations.lmax(); ++degree) {
                    const span<const c128> block = rotations.degree_block(record, degree);
                    const usize            width = 2 * degree + 1;
                    f64 max_deviation = 0.0;
                    for (usize column_a = 0; column_a < width; ++column_a) {
                        for (usize column_b = 0; column_b < width; ++column_b) {
                            c128 sum{0.0, 0.0};
                            for (usize row = 0; row < width; ++row) {
                                sum += std::conj(block[row * width + column_a]) * block[row * width + column_b];
                            }
                            const f64 expected  = column_a == column_b ? 1.0 : 0.0;
                            max_deviation       = std::max(max_deviation, std::abs(sum - c128{expected, 0.0}));
                        }
                    }
                    if (!(max_deviation <= kRotationUnitarityTolerance)) {
                        throw std::runtime_error(
                            "rotation block is not unitary: record " + std::to_string(record)
                            + ", degree " + std::to_string(degree) + ", max elementwise |G^H G - I| = "
                            + std::to_string(max_deviation) + " exceeds "
                            + std::to_string(kRotationUnitarityTolerance));
                    }
                }
            }
            // Frame columns: orthonormal columns within |M'| <= min(L, m_max).
            const Frames& frames = cache.frames;
            for (usize frame = 0; frame < frames.size(); ++frame) {
                for (usize degree = 0; degree <= frames.lmax(); ++degree) {
                    const i32 ell   = static_cast<i32>(degree);
                    const i32 bound = std::min<i32>(ell, static_cast<i32>(frames.m_max()));
                    for (i32 a = -bound; a <= bound; ++a) {
                        for (i32 b = -bound; b <= bound; ++b) {
                            f64 sum = 0.0;
                            for (i32 m = -ell; m <= ell; ++m) {
                                sum += frames.rotation(frame, degree, m, a) * frames.rotation(frame, degree, m, b);
                            }
                            const f64 expected = a == b ? 1.0 : 0.0;
                            if (!(std::abs(sum - expected) <= kRotationUnitarityTolerance)) {
                                throw std::runtime_error("frame rotation columns are not orthonormal (frame "
                                                         + std::to_string(frame) + ", degree "
                                                         + std::to_string(degree) + ")");
                            }
                        }
                    }
                }
            }
        }

    } // namespace

    PairCache::PairCache(const std::filesystem::path& path) :
        storage_(load_storage(path)),
        format_name(read_format_name(storage_)),
        format_version(read_format_version(storage_)),
        metadata(read_metadata(storage_)),
        geometry(read_geometry(storage_)),
        basis(read_basis(storage_)),
        momentum(read_momentum(storage_, metadata)),
        harmonics(read_harmonics(storage_)),
        pairs(read_pairs(storage_)),
        blocks(read_blocks(storage_)),
        radial(storage_.radial),
        rotations(read_rotations(storage_)),
        frames(read_frames(storage_, metadata)),
        canonical(read_canonical(storage_)),
        fields(read_fields(storage_)) {
        const bool trusted = trusted_hash_tag(path, metadata.definition_sha256);
        validate_structure(*this, storage_);
        if (!trusted) {
            validate_rotation_coverage(*this);
            validate_rotation_finite(*this);
            validate_rotation_unitarity(*this);
        }
    }

    PairCache::PairCache(CacheStorage storage, Metadata metadata_in) :
        storage_(std::move(storage)),
        format_name(kExpectedFormatName),
        format_version(kSupportedFormatVersion),
        metadata(std::move(metadata_in)),
        geometry(read_geometry(storage_)),
        basis(read_basis(storage_)),
        momentum(read_momentum(storage_, metadata)),
        harmonics(read_harmonics(storage_)),
        pairs(read_pairs(storage_)),
        blocks(read_blocks(storage_)),
        radial(storage_.radial),
        rotations(read_rotations(storage_)),
        frames(read_frames(storage_, metadata)),
        canonical(read_canonical(storage_)),
        fields(read_fields(storage_)) {
        if (metadata.convention_version != kSupportedConventionVersion) {
            throw std::runtime_error("in-memory cache declares convention version "
                                     + std::to_string(metadata.convention_version) + "; expected "
                                     + std::to_string(kSupportedConventionVersion));
        }
        validate_structure(*this, storage_);
        if (!storage_.payload_detached) {
            validate_rotation_coverage(*this);
            validate_rotation_finite(*this);
            validate_rotation_unitarity(*this);
        }
    }

    void record_dataset_shapes(CacheStorage& storage, const Metadata& metadata) {
        const CacheSizes&       s = metadata.sizes;
        const NumericalOptions& o = metadata.numerical;
        const auto record = [&](const char* path, std::initializer_list<usize> shape) {
            storage.shapes[path] = std::vector<u64>(shape.begin(), shape.end());
        };
        record("radial/values", {s.n_radial_values});
        record("momentum/k_nodes", {s.n_k});
        record("momentum/theta_nodes", {s.n_k});
        record("momentum/chebyshev_x", {s.n_k});
        record("harmonics/l", {s.n_harmonics});
        record("harmonics/m", {s.n_harmonics});
        record("harmonics/ell_offsets", {s.lmax + 2});
        record("geometry/center_ids", {s.n_centers});
        record("geometry/center_elements", {s.n_centers});
        record("geometry/center_coordinates", {s.n_centers, 3});
        record("basis/orbital_indices", {s.n_basis_functions});
        record("basis/orbital_center_ids", {s.n_basis_functions});
        record("basis/orbital_n", {s.n_basis_functions});
        record("basis/orbital_l", {s.n_basis_functions});
        record("basis/orbital_m", {s.n_basis_functions});
        record("basis/orbital_alphas", {s.n_basis_functions});
        record("basis/orbital_norms", {s.n_basis_functions});
        record("pairs/orbitals", {s.n_pairs, 2});
        record("pairs/center_ids", {s.n_pairs, 2});
        record("pairs/index_lut", {s.n_basis_functions, s.n_basis_functions});
        record("pairs/block_id", {s.n_pairs});
        record("pairs/component_ids", {s.n_pairs, 2});
        record("components/pair_ids", {s.n_components});
        record("components/center_ids", {s.n_components});
        record("components/center_rows", {s.n_components});
        record("components/centers", {s.n_components, 3});
        record("components/center_offsets", {s.n_centers + 1});
        record("blocks/center_ids", {s.n_atom_pair_blocks, 2});
        record("blocks/center_rows", {s.n_atom_pair_blocks, 2});
        record("blocks/pair_offsets", {s.n_atom_pair_blocks + 1});
        record("blocks/center_component_ranges", {s.n_atom_pair_blocks, 2, 2});
        record("blocks/center_separation", {s.n_atom_pair_blocks});
        record("blocks/beta_min", {s.n_atom_pair_blocks});
        record("blocks/r_max", {s.n_atom_pair_blocks});
        record("blocks/radial_panel_edges", {s.n_atom_pair_blocks, o.radial_panels + 1});
        record("rotations/index_lut", {s.n_centers, s.n_centers});
        record("rotations/center_rows", {s.n_rotations, 2});
        record("rotations/directions", {s.n_rotations, 3});
        record("rotations/l_offsets", {s.lmax + 2});
        record("rotations/real_to_u", {s.n_rotations, s.n_rotation_values_per_direction});
        record("frames/center_rows", {s.n_frames, 2});
        record("frames/directions", {s.n_frames, 3});
        record("frames/rotation_columns", {s.n_frames, s.n_frame_rotation_values});
        record("frames/column_offsets", {s.lmax + 2});
        record("shells/center_rows", {s.n_shells});
        record("shells/n", {s.n_shells});
        record("shells/l", {s.n_shells});
        record("shells/alpha", {s.n_shells});
        record("shells/orbital_offsets", {s.n_shells + 1});
        record("shells/orbital_by_m", {s.n_shell_orbital_slots});
        record("canonical/component_block", {s.n_canonical_components});
        record("canonical/component_product", {s.n_canonical_components});
        record("canonical/component_slot", {s.n_canonical_components});
        record("canonical/component_center_rows", {s.n_canonical_components});
        record("canonical/component_frame", {s.n_canonical_components});
        record("canonical/component_signature", {s.n_canonical_components});
        record("canonical/component_n_values", {s.n_canonical_components});
        record("canonical/component_value_offsets", {s.n_canonical_components + 1});
        record("canonical/center_offsets", {s.n_centers + 1});
        record("canonical/block_product_offsets", {s.n_atom_pair_blocks + 1});
        record("canonical/block_slot_component_begin", {s.n_atom_pair_blocks, 2});
        record("canonical/product_shell_a", {s.n_canonical_products});
        record("canonical/product_shell_b", {s.n_canonical_products});
        record("canonical/product_m_a", {s.n_canonical_products});
        record("canonical/product_m_b", {s.n_canonical_products});
        record("canonical/product_signature", {s.n_canonical_products});
        record("channels/signature_offsets", {s.n_signatures + 1});
        record("channels/signed_order", {s.n_channels});
        record("channels/coefficient", {s.n_channels});
        record("channels/l_begin", {s.n_channels});
        record("channels/l_end", {s.n_channels});
        record("channels/l_step", {s.n_channels});
        record("channels/value_offset", {s.n_channels});
        record("transforms/block_id", {s.n_transform_subblocks});
        record("transforms/row_offsets", {s.n_transform_subblocks + 1});
        record("transforms/column_begin", {s.n_transform_subblocks});
        record("transforms/n_columns", {s.n_transform_subblocks});
        record("transforms/value_offsets", {s.n_transform_subblocks + 1});
        record("transforms/row_positions", {s.n_transform_rows});
        record("transforms/values", {s.n_transform_values});
    }

    usize PairCache::n_centers() const noexcept { return geometry.size(); }
    usize PairCache::n_basis() const noexcept { return basis.size(); }
    usize PairCache::n_pairs() const noexcept { return pairs.n_pairs(); }
    usize PairCache::n_components() const noexcept { return pairs.n_components(); }
    usize PairCache::n_canonical_components() const noexcept { return canonical.n_components(); }
    usize PairCache::n_blocks() const noexcept { return blocks.size(); }
    usize PairCache::n_k() const noexcept { return momentum.size(); }
    usize PairCache::n_harmonics() const noexcept { return harmonics.size(); }
    usize PairCache::n_rotations() const noexcept { return rotations.size(); }
    usize PairCache::lmax() const { return harmonics.lmax(); }

    Vec3 PairCache::displacement(usize component_x, usize component_y) const {
        return pairs.component_center(component_x) - pairs.component_center(component_y);
    }

    void PairCache::describe(std::ostream& output) const {
        const usize dense_values = n_components() * n_k() * n_harmonics();
        output << "Fourier STO canonical pair cache\n"
               << "--------------------------------\n"
               << "format                 : " << format_name << '\n'
               << "format version         : " << format_version << '\n'
               << "package version        : " << metadata.package_version << '\n'
               << "definition SHA-256     : " << metadata.definition_sha256 << '\n'
               << "centers                : " << n_centers() << '\n'
               << "basis functions        : " << n_basis() << '\n'
               << "canonical pairs        : " << n_pairs() << '\n'
               << "global components      : " << n_components() << '\n'
               << "canonical components   : " << n_canonical_components() << '\n'
               << "atom-pair blocks       : " << n_blocks() << '\n'
               << "frames                 : " << frames.size() << " (m_max " << frames.m_max() << ")\n"
               << "Lmax                   : " << lmax() << '\n'
               << "Filon rule             : K " << momentum.k_max() << ", s " << momentum.scale()
               << ", N " << metadata.numerical.k_nodes << '\n'
               << "infinite tail          : "
               << (metadata.tail.n_nodes == 0
                       ? std::string{"none (low band only)"}
                       : std::to_string(metadata.tail.n_nodes) + " nodes, " + metadata.tail.method + ", beta_cap "
                             + std::to_string(metadata.tail.beta_cap) + ", a^2 " + std::to_string(metadata.tail.scale2))
               << '\n'
               << "stored radial values   : " << radial.size() << " (" << radial.size_bytes()
               << " bytes; " << 100.0 * static_cast<f64>(radial.size()) / static_cast<f64>(std::max<usize>(1, dense_values))
               << "% of a dense [C][N][H] table)\n"
               << "directed rotations     : " << n_rotations() << '\n'
               << "rotation values/record : " << rotations.n_values() << '\n';
    }

} // namespace fourier_sto
