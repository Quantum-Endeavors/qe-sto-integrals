#include "ft_eri/cache_assembly.hpp"

#include "ft_eri/wigner.hpp"
#include "fourier_sto/threads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace ft_eri {

    namespace {

        using Clock = std::chrono::steady_clock;

        [[nodiscard]] double since_ms(Clock::time_point start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        [[nodiscard]] fourier_sto::NumericalOptions numerical_options(const NumericalOptions& options) {
            fourier_sto::NumericalOptions out;
            out.lmax             = static_cast<usize>(options.lmax_value());
            out.k_max            = options.k_max_value();
            out.k_scale          = options.k_scale_value();
            out.k_nodes          = static_cast<usize>(options.k_nodes_value());
            out.projection_n_u   = static_cast<usize>(options.projection_n_u_value());
            out.radial_panels    = static_cast<usize>(options.radial_panels_value());
            out.radial_order     = static_cast<usize>(options.radial_order_value());
            out.tail_exponent    = options.tail_exponent_value();
            out.becke_iterations = static_cast<usize>(options.becke_iterations_value());
            out.omega            = options.omega_value();
            return out;
        }

        /** Every frame's Rreal^(L)(Q_f) columns, frames split over host threads. */
        [[nodiscard]] std::vector<double> all_frame_columns(const CanonicalLayout& canon, size_t threads) {
            const size_t n_frames = canon.n_frames();
            const size_t n_values = static_cast<size_t>(frame_column_offsets(canon.lmax, canon.m_max).back());
            std::vector<double> columns(n_frames * n_values);
            if (n_frames == 0) {
                return columns;
            }
            if (threads == 0) {
                threads = fourier_sto::effective_hardware_threads();
            }
            threads = std::max<size_t>(1, std::min(threads, n_frames));
            std::vector<std::thread> pool;
            std::exception_ptr       failure;
            std::mutex               failure_mutex;
            for (size_t t = 0; t < threads; ++t) {
                pool.emplace_back([&, t] {
                    try {
                        for (size_t frame = t; frame < n_frames; frame += threads) {
                            const std::vector<double> row =
                                frame_rotation_columns(canon.frames_directions.data() + 3 * frame, canon.lmax, canon.m_max);
                            std::copy(row.begin(), row.end(), columns.begin() + static_cast<std::ptrdiff_t>(frame * n_values));
                        }
                    } catch (...) {
                        const std::lock_guard<std::mutex> lock(failure_mutex);
                        failure = std::current_exception();
                    }
                });
            }
            for (std::thread& worker : pool) {
                worker.join();
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
            return columns;
        }

    } // namespace

    fourier_sto::CacheSizes cache_sizes(const PlanData& plan, const GlobalLayout& global, const CanonicalLayout& canonical,
                                        const RotationSchedule& rotations) {
        fourier_sto::CacheSizes s;
        const usize             lmax         = static_cast<usize>(canonical.lmax);
        s.n_centers                          = plan.n_centers();
        s.n_basis_functions                  = plan.n_orbitals();
        s.n_pairs                            = global.n_pairs();
        s.n_components                       = global.n_components();
        s.n_atom_pair_blocks                 = global.n_blocks();
        s.n_unique_eris                      = s.n_pairs * (s.n_pairs + 1) / 2;
        s.lmax                               = lmax;
        s.n_harmonics                        = (lmax + 1) * (lmax + 1);
        s.n_k                                = static_cast<usize>(canonical.n_k);
        s.n_projection_directions            = static_cast<usize>(plan.options.projection_n_u_value());
        s.n_radial_nodes_per_block           = static_cast<usize>(plan.options.radial_panels_value())
                                               * static_cast<usize>(plan.options.radial_order_value());
        s.n_rotations                        = rotations.n_records();
        s.n_rotation_values_per_direction    = static_cast<usize>(rotations.l_offsets.back());
        s.n_canonical_components             = canonical.n_components();
        s.n_canonical_products               = canonical.products.size();
        s.n_frames                           = canonical.n_frames();
        s.n_frame_rotation_values            = static_cast<usize>(frame_column_offsets(canonical.lmax, canonical.m_max).back());
        s.n_shells                           = canonical.shells.size();
        s.n_shell_orbital_slots              = canonical.n_shell_orbital_slots();
        s.n_signatures                       = canonical.signatures.size();
        s.n_channels                         = canonical.n_channels();
        s.n_transform_subblocks              = canonical.transforms.size();
        s.n_transform_rows                   = canonical.n_transform_rows();
        s.n_transform_values                 = canonical.n_transform_values();
        s.m_max                              = static_cast<usize>(canonical.m_max);
        s.n_radial_values                    = static_cast<usize>(canonical.total_values());
        return s;
    }

    AssembledCache assemble_cache(const PlanData& plan, const AssemblyOptions& options) {
        AssembledCache out;
        const auto     layout_start = Clock::now();

        out.grid      = fourier_sto::FilonGrid::make(plan.options.k_max_value(), plan.options.k_scale_value(),
                                                     static_cast<usize>(plan.options.k_nodes_value()),
                                                     plan.options.omega_value());
        if (options.tail != nullptr) {
            if (plan.options.long_range()) {
                throw std::invalid_argument("the long-range operator takes no momentum tail");
            }
            if (std::abs(options.tail->map.k_match - out.grid.k_max) > 1e-12 * out.grid.k_max) {
                throw std::invalid_argument("the tail rule's matching point must equal the plan's k_max");
            }
            out.tail = *options.tail;
        }
        const int n_k_total = static_cast<int>(out.grid.n_nodes + out.n_tail());
        out.global    = build_global_layout(plan);
        out.canonical = build_canonical_layout(plan, out.global, plan.options.lmax_value(), n_k_total);
        out.rotations = enumerate_rotation_records(plan, out.global, out.canonical.lmax);
        out.blocks.reserve(out.global.n_blocks());
        for (size_t block = 0; block < out.global.n_blocks(); ++block) {
            out.blocks.push_back(block_geometry(plan, out.global, block, plan.options));
        }
        out.timings.layout_ms = since_ms(layout_start);

        const auto          frames_start = Clock::now();
        std::vector<double> frame_columns =
            options.frame_columns
                ? options.frame_columns(out.canonical.frames_directions.data(), out.canonical.n_frames(),
                                        out.canonical.lmax, out.canonical.m_max)
                : all_frame_columns(out.canonical, options.threads);
        const size_t expected_values = out.canonical.n_frames()
                                       * static_cast<size_t>(frame_column_offsets(out.canonical.lmax, out.canonical.m_max).back());
        if (frame_columns.size() != expected_values) {
            throw std::runtime_error("frame column provider returned the wrong number of values");
        }
        out.timings.frames_ms = since_ms(frames_start);

        // ---- metadata -----------------------------------------------------------
        fourier_sto::Metadata& metadata = out.metadata;
        metadata.package_version         = kPackageVersion;
        metadata.definition_sha256       = plan.definition_sha256;
        metadata.numpy_version           = "none (ft-eri)";
        metadata.scipy_version           = "none (ft-eri)";
        metadata.h5py_version            = "none (ft-eri)";
        metadata.convention_version      = 1;
        metadata.numerical               = numerical_options(plan.options);
        metadata.sizes                   = cache_sizes(plan, out.global, out.canonical, out.rotations);

        // ---- storage ------------------------------------------------------------
        const auto               validate_start = Clock::now();
        fourier_sto::CacheStorage storage;
        const GlobalLayout&     global = out.global;
        const CanonicalLayout&  canon  = out.canonical;
        const int               lmax   = canon.lmax;

        storage.center_ids         = plan.center_ids;
        storage.center_elements    = plan.center_elements;
        storage.center_coordinates = plan.center_coordinates;
        storage.orbital_indices    = plan.orbital_indices;
        storage.orbital_center_ids = plan.orbital_center_ids;
        storage.orbital_n          = plan.orbital_n;
        storage.orbital_l          = plan.orbital_l;
        storage.orbital_m          = plan.orbital_m;
        storage.orbital_alphas     = plan.orbital_alphas;
        storage.orbital_norms      = plan.orbital_norms;

        storage.k_nodes     = out.grid.k;
        storage.theta_nodes = out.grid.theta;
        storage.chebyshev_x = out.grid.x;
        if (out.tail) {
            // Tail nodes continue the axis above K; their theta/x are the same
            // map formulas evaluated outside the band (theta > theta_K, x > 1)
            // so the three momentum datasets stay one consistent set.
            const double theta_max = out.grid.theta_max();
            for (const double k : out.tail->k) {
                const double theta = std::atan(k / out.grid.scale);
                storage.k_nodes.push_back(k);
                storage.theta_nodes.push_back(theta);
                storage.chebyshev_x.push_back(2.0 * theta / theta_max - 1.0);
            }
            metadata.tail.n_nodes     = static_cast<usize>(out.tail->n_nodes);
            metadata.tail.k_match     = out.tail->map.k_match;
            metadata.tail.beta_cap    = out.tail->map.beta_cap;
            metadata.tail.scale2      = out.tail->map.a2();
            metadata.tail.method      = kTailMethod;
            metadata.tail.rule_sha256 = out.tail->sha256();
        }

        storage.ell_offsets.resize(static_cast<size_t>(lmax) + 2);
        for (int degree = 0; degree <= lmax; ++degree) {
            storage.ell_offsets[static_cast<size_t>(degree)] = static_cast<i64>(degree) * degree;
            for (int m = -degree; m <= degree; ++m) {
                storage.harmonic_l.push_back(static_cast<i16>(degree));
                storage.harmonic_m.push_back(static_cast<i16>(m));
            }
        }
        storage.ell_offsets[static_cast<size_t>(lmax) + 1] = static_cast<i64>(lmax + 1) * (lmax + 1);

        storage.pair_orbitals            = global.pair_orbitals;
        storage.pair_center_ids          = global.pair_center_ids;
        storage.pair_index_lut           = global.pair_index_lut;
        storage.pair_block_id            = global.pair_block_id;
        storage.pair_component_ids       = global.pair_component_ids;
        storage.component_pair_ids       = global.component_pair_ids;
        storage.component_center_ids     = global.component_center_ids;
        storage.component_center_rows    = global.component_center_rows;
        storage.component_centers        = global.component_centers;
        storage.center_component_offsets = global.center_component_offsets;

        storage.block_center_ids              = global.block_center_ids;
        storage.block_center_rows             = global.block_center_rows;
        storage.block_pair_offsets            = global.block_pair_offsets;
        storage.block_center_component_ranges = global.block_center_component_ranges;
        const size_t n_edges                  = static_cast<size_t>(plan.options.radial_panels_value()) + 1;
        for (const BlockGeometry& geometry : out.blocks) {
            storage.block_center_separation.push_back(geometry.separation);
            storage.block_beta_min.push_back(geometry.beta_min);
            storage.block_r_max.push_back(geometry.r_max);
            if (geometry.grid.edges.size() != n_edges) {
                throw std::runtime_error("block radial grid has an unexpected panel count");
            }
            storage.block_radial_panel_edges.insert(storage.block_radial_panel_edges.end(), geometry.grid.edges.begin(),
                                                    geometry.grid.edges.end());
        }

        storage.rotation_index_lut   = out.rotations.index_lut;
        storage.rotation_center_rows = out.rotations.center_rows;
        storage.rotation_directions  = out.rotations.directions;
        storage.rotation_l_offsets   = out.rotations.l_offsets;
        // rotation_real_to_u stays empty: records are generated on demand (payload_detached).

        storage.frame_center_rows      = canon.frames_center_rows;
        storage.frame_directions       = canon.frames_directions;
        storage.frame_rotation_columns = std::move(frame_columns);
        storage.frame_column_offsets   = frame_column_offsets(lmax, canon.m_max);

        storage.shell_orbital_offsets.push_back(0);
        for (const Shell& shell : canon.shells) {
            storage.shell_center_rows.push_back(shell.center_row);
            storage.shell_n.push_back(shell.n);
            storage.shell_l.push_back(shell.l);
            storage.shell_alpha.push_back(shell.alpha);
            storage.shell_orbital_by_m.insert(storage.shell_orbital_by_m.end(), shell.orbital_by_m.begin(),
                                              shell.orbital_by_m.end());
            storage.shell_orbital_offsets.push_back(static_cast<i64>(storage.shell_orbital_by_m.size()));
        }

        storage.canonical_component_block           = canon.component_block;
        storage.canonical_component_product         = canon.component_product;
        storage.canonical_component_slot            = canon.component_slot;
        storage.canonical_component_center_rows     = canon.component_center_rows;
        storage.canonical_component_frame           = canon.component_frame;
        storage.canonical_component_signature       = canon.component_signature;
        storage.canonical_component_n_values        = canon.component_n_values;
        storage.canonical_component_value_offsets   = canon.component_value_offsets;
        storage.canonical_center_offsets            = canon.center_component_offsets;
        storage.canonical_block_product_offsets     = canon.block_product_offsets;
        storage.canonical_block_slot_component_begin = canon.block_slot_component_begin;
        for (const CanonicalProduct& product : canon.products) {
            storage.canonical_product_shell_a.push_back(product.shell_a);
            storage.canonical_product_shell_b.push_back(product.shell_b);
            storage.canonical_product_m_a.push_back(product.m_a);
            storage.canonical_product_m_b.push_back(product.m_b);
            storage.canonical_product_signature.push_back(product.signature_id);
        }

        storage.channel_signature_offsets.push_back(0);
        for (const Signature& signature : canon.signatures) {
            for (const Channel& channel : signature.channels) {
                storage.channel_signed_order.push_back(channel.signed_order);
                storage.channel_coefficient.push_back(channel.coefficient);
                storage.channel_l_begin.push_back(channel.l_begin);
                storage.channel_l_end.push_back(channel.l_end);
                storage.channel_l_step.push_back(channel.l_step);
                storage.channel_value_offset.push_back(channel.value_offset);
            }
            storage.channel_signature_offsets.push_back(static_cast<i64>(storage.channel_signed_order.size()));
        }

        storage.transform_row_offsets.push_back(0);
        storage.transform_value_offsets.push_back(0);
        for (const TransformSubblock& transform : canon.transforms) {
            storage.transform_block_id.push_back(transform.block_id);
            storage.transform_column_begin.push_back(transform.column_product_begin);
            storage.transform_n_columns.push_back(transform.n_columns);
            storage.transform_row_positions.insert(storage.transform_row_positions.end(),
                                                   transform.row_pair_positions.begin(), transform.row_pair_positions.end());
            storage.transform_values.insert(storage.transform_values.end(), transform.values.begin(), transform.values.end());
            storage.transform_row_offsets.push_back(static_cast<i64>(storage.transform_row_positions.size()));
            storage.transform_value_offsets.push_back(static_cast<i64>(storage.transform_values.size()));
        }

        storage.radial           = fourier_sto::RadialValues{static_cast<usize>(canon.total_values())};
        storage.payload_detached = true;
        fourier_sto::record_dataset_shapes(storage, metadata);

        out.cache                = std::make_unique<fourier_sto::PairCache>(std::move(storage), metadata);
        out.timings.validate_ms = since_ms(validate_start);
        return out;
    }

} // namespace ft_eri
