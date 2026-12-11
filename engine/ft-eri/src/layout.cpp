#include "ft_eri/layout.hpp"

#include "ft_eri/wigner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace ft_eri {

    namespace {

        /** canonical.build_shells: group orbitals into magnetic shells; orbital -> shell map. */
        [[nodiscard]] std::vector<Shell> build_shells(const PlanData& plan, std::vector<int32_t>& orbital_shell) {
            using Key = std::tuple<int32_t, int32_t, int32_t, double>; // (centre row, n, l, alpha)
            std::map<Key, int32_t> keys;
            std::vector<Shell>     shells;
            orbital_shell.assign(plan.n_orbitals(), -1);
            for (size_t orbital = 0; orbital < plan.n_orbitals(); ++orbital) {
                const Key key{plan.orbital_center_rows[orbital], plan.orbital_n[orbital], plan.orbital_l[orbital],
                              plan.orbital_alphas[orbital]};
                auto found = keys.find(key);
                if (found == keys.end()) {
                    Shell shell;
                    shell.center_row = plan.orbital_center_rows[orbital];
                    shell.n          = plan.orbital_n[orbital];
                    shell.l          = plan.orbital_l[orbital];
                    shell.alpha      = plan.orbital_alphas[orbital];
                    shell.norm       = plan.orbital_norms[orbital];
                    shell.orbital_by_m.assign(static_cast<size_t>(2 * shell.l + 1), -1);
                    found = keys.emplace(key, static_cast<int32_t>(shells.size())).first;
                    shells.push_back(std::move(shell));
                }
                Shell&    shell = shells[static_cast<size_t>(found->second)];
                const int m     = plan.orbital_m[orbital];
                int32_t&  slot  = shell.orbital_by_m[static_cast<size_t>(m + shell.l)];
                if (slot >= 0) {
                    throw std::runtime_error("orbitals " + std::to_string(slot) + " and " + std::to_string(orbital)
                                             + " duplicate the same (centre, n, l, alpha, m) basis function");
                }
                slot                   = static_cast<int32_t>(orbital);
                orbital_shell[orbital] = found->second;
            }
            return shells;
        }

        [[nodiscard]] Signature make_signature(int m_a, int m_b, int l_a, int l_b, int lmax, bool same_center) {
            Signature signature;
            int32_t   offset = 0;
            for (const AzimuthalChannel& azimuthal : azimuthal_product_coefficients(m_a, m_b)) {
                const DegreeRange degrees =
                    channel_degree_range(std::abs(azimuthal.signed_order), l_a, l_b, lmax, same_center);
                if (!degrees.found) {
                    continue;
                }
                Channel channel;
                channel.signed_order = azimuthal.signed_order;
                channel.coefficient  = azimuthal.coefficient;
                channel.l_begin      = degrees.begin;
                channel.l_end        = degrees.end;
                channel.l_step       = degrees.step;
                channel.value_offset = offset;
                offset += channel.n_values();
                signature.channels.push_back(channel);
            }
            return signature;
        }

    } // namespace

    // ------------------------------------------------------------------
    // Channel rules
    // ------------------------------------------------------------------

    std::vector<AzimuthalChannel> azimuthal_product_coefficients(int m_a, int m_b) {
        // int_0^{2pi} tau_{M_s} tau_{m_a} tau_{m_b} dphi in closed form (the
        // original Python implementation integrates the same trigonometric polynomial on an
        // exact uniform grid; the values agree to rounding):
        //   tau_a tau_b with a = |m_a|, b = |m_b| > 0 splits into the orders
        //   a + b and |a - b| with unit coefficients, up to the signs
        //   cos cos = +cos(a+b) + cos(a-b),  sin sin = -cos(a+b) + cos(a-b),
        //   cos(a) sin(b) = sin(a+b) + sin(b-a); against sqrt2 cos / sqrt2 sin
        //   of the same order each term integrates to sqrt2 pi, against tau_0 =
        //   1 (order 0, only when a = b) to 2 pi. One zero order gives 2 pi.
        constexpr double kTwoPi    = 2.0 * std::numbers::pi;
        constexpr double kSqrt2Pi  = std::numbers::sqrt2 * std::numbers::pi;
        const int        a         = std::abs(m_a);
        const int        b         = std::abs(m_b);
        const bool       sine      = (m_a < 0) != (m_b < 0);
        std::set<int>    orders{a + b, std::abs(a - b)};
        std::vector<AzimuthalChannel> result;
        for (const int order : orders) {
            if (order == 0 && sine) {
                continue;
            }
            const int32_t signed_order = sine ? -order : order;
            double        value;
            if (a == 0 || b == 0) {
                value = kTwoPi;
            } else if (order == 0) {
                value = kTwoPi; // a == b: the constant term of cos cos / sin sin
            } else if (!sine) {
                const bool both_sine = m_a < 0 && m_b < 0;
                value = (order == a + b && both_sine) ? -kSqrt2Pi : kSqrt2Pi;
            } else if (order == a + b) {
                value = kSqrt2Pi;
            } else {
                // The sin((b - a) phi) term carries the sign of (|m_negative| - |m_positive|).
                const int negative_order = m_a < 0 ? a : b;
                const int positive_order = m_a < 0 ? b : a;
                value = negative_order > positive_order ? kSqrt2Pi : -kSqrt2Pi;
            }
            result.push_back(AzimuthalChannel{signed_order, value});
        }
        return result;
    }

    DegreeRange channel_degree_range(int order, int l_a, int l_b, int lmax, bool same_center) {
        DegreeRange range;
        if (!same_center) {
            if (order <= lmax) {
                range = DegreeRange{order, lmax, 1, true};
            }
            return range;
        }
        int       low    = std::max(order, std::abs(l_a - l_b));
        const int parity = (l_a + l_b) % 2;
        if (low % 2 != parity) {
            low += 1;
        }
        int high = std::min(l_a + l_b, lmax);
        if (high % 2 != parity) {
            high -= 1;
        }
        if (low > high) {
            return range;
        }
        return DegreeRange{low, high, 2, true};
    }

    // ------------------------------------------------------------------
    // Global layout (layout.build_pair_layout)
    // ------------------------------------------------------------------

    GlobalLayout build_global_layout(const PlanData& plan) {
        const size_t n_centers  = plan.n_centers();
        const size_t n_orbitals = plan.n_orbitals();

        std::vector<std::vector<int32_t>> center_orbitals(n_centers);
        for (size_t orbital = 0; orbital < n_orbitals; ++orbital) {
            center_orbitals[static_cast<size_t>(plan.orbital_center_rows[orbital])].push_back(
                static_cast<int32_t>(orbital));
        }

        GlobalLayout layout;
        layout.block_pair_offsets.push_back(0);
        for (size_t a = 0; a < n_centers; ++a) {
            const std::vector<int32_t>& orbitals_a = center_orbitals[a];
            if (orbitals_a.empty()) {
                continue;
            }
            for (size_t b = a; b < n_centers; ++b) {
                const std::vector<int32_t>& orbitals_b = center_orbitals[b];
                if (orbitals_b.empty()) {
                    continue;
                }
                std::vector<std::pair<int32_t, int32_t>> current;
                if (a == b) {
                    for (size_t i = 0; i < orbitals_a.size(); ++i) {
                        for (size_t j = i; j < orbitals_a.size(); ++j) {
                            current.emplace_back(orbitals_a[i], orbitals_a[j]);
                        }
                    }
                } else {
                    for (const int32_t mu : orbitals_a) {
                        for (const int32_t nu : orbitals_b) {
                            current.emplace_back(std::min(mu, nu), std::max(mu, nu));
                        }
                    }
                }
                std::sort(current.begin(), current.end());

                const int32_t block_id = static_cast<int32_t>(layout.block_center_rows.size() / 2);
                layout.block_center_rows.push_back(static_cast<int32_t>(a));
                layout.block_center_rows.push_back(static_cast<int32_t>(b));
                layout.block_center_ids.push_back(plan.center_ids[a]);
                layout.block_center_ids.push_back(plan.center_ids[b]);
                for (const auto& [mu, nu] : current) {
                    layout.pair_orbitals.push_back(mu);
                    layout.pair_orbitals.push_back(nu);
                    layout.pair_center_rows.push_back(static_cast<int32_t>(a));
                    layout.pair_center_rows.push_back(static_cast<int32_t>(b));
                    layout.pair_center_ids.push_back(plan.center_ids[a]);
                    layout.pair_center_ids.push_back(plan.center_ids[b]);
                    layout.pair_block_id.push_back(block_id);
                }
                layout.block_pair_offsets.push_back(static_cast<int64_t>(layout.pair_block_id.size()));
            }
        }

        const size_t n_pairs = layout.n_pairs();
        if (n_pairs != n_orbitals * (n_orbitals + 1) / 2) {
            throw std::runtime_error("pair-layout construction did not enumerate every unique pair");
        }
        layout.pair_index_lut.assign(n_orbitals * n_orbitals, -1);
        for (size_t pair = 0; pair < n_pairs; ++pair) {
            const size_t mu                             = static_cast<size_t>(layout.pair_orbitals[2 * pair]);
            const size_t nu                             = static_cast<size_t>(layout.pair_orbitals[2 * pair + 1]);
            layout.pair_index_lut[mu * n_orbitals + nu] = static_cast<int32_t>(pair);
            layout.pair_index_lut[nu * n_orbitals + mu] = static_cast<int32_t>(pair);
        }
        if (std::any_of(layout.pair_index_lut.begin(), layout.pair_index_lut.end(), [](int32_t v) { return v < 0; })) {
            throw std::runtime_error("pair_index_lut is incomplete");
        }

        // Component descriptors, centre-major: lexicographic by (centre row, owning pair).
        struct Descriptor {
            int32_t center;
            int32_t pair;
            int32_t slot;
        };
        std::vector<Descriptor> descriptors;
        descriptors.reserve(2 * n_pairs);
        for (size_t pair = 0; pair < n_pairs; ++pair) {
            const int32_t first  = layout.pair_center_rows[2 * pair];
            const int32_t second = layout.pair_center_rows[2 * pair + 1];
            descriptors.push_back(Descriptor{first, static_cast<int32_t>(pair), 0});
            if (second != first) {
                descriptors.push_back(Descriptor{second, static_cast<int32_t>(pair), 1});
            }
        }
        std::sort(descriptors.begin(), descriptors.end(), [](const Descriptor& x, const Descriptor& y) {
            return std::tie(x.center, x.pair) < std::tie(y.center, y.pair);
        });
        const size_t n_components = descriptors.size();
        layout.pair_component_ids.assign(2 * n_pairs, -1);
        layout.component_pair_ids.reserve(n_components);
        layout.component_center_rows.reserve(n_components);
        layout.component_center_ids.reserve(n_components);
        layout.component_centers.reserve(3 * n_components);
        for (size_t component = 0; component < n_components; ++component) {
            const Descriptor& d = descriptors[component];
            layout.component_pair_ids.push_back(d.pair);
            layout.component_center_rows.push_back(d.center);
            layout.component_center_ids.push_back(plan.center_ids[static_cast<size_t>(d.center)]);
            const double* xyz = plan.center(static_cast<size_t>(d.center));
            layout.component_centers.insert(layout.component_centers.end(), xyz, xyz + 3);
            layout.pair_component_ids[2 * static_cast<size_t>(d.pair) + static_cast<size_t>(d.slot)] =
                static_cast<int32_t>(component);
        }
        layout.center_component_offsets.assign(n_centers + 1, 0);
        for (const int32_t row : layout.component_center_rows) {
            layout.center_component_offsets[static_cast<size_t>(row) + 1] += 1;
        }
        for (size_t row = 0; row < n_centers; ++row) {
            layout.center_component_offsets[row + 1] += layout.center_component_offsets[row];
        }

        const size_t n_blocks = layout.n_blocks();
        layout.block_center_component_ranges.assign(4 * n_blocks, 0);
        for (size_t block = 0; block < n_blocks; ++block) {
            const size_t pair_begin = static_cast<size_t>(layout.block_pair_offsets[block]);
            const size_t pair_end   = static_cast<size_t>(layout.block_pair_offsets[block + 1]);
            const bool   same       = layout.block_same_center(block);
            for (size_t slot = 0; slot < 2; ++slot) {
                int32_t* range = layout.block_center_component_ranges.data() + 4 * block + 2 * slot;
                if (slot == 1 && same) {
                    const int32_t empty = layout.block_center_component_ranges[4 * block + 1];
                    range[0]            = empty;
                    range[1]            = empty;
                    continue;
                }
                const int32_t begin = layout.pair_component_ids[2 * pair_begin + slot];
                const int32_t end   = layout.pair_component_ids[2 * (pair_end - 1) + slot] + 1;
                for (size_t pair = pair_begin; pair < pair_end; ++pair) {
                    if (layout.pair_component_ids[2 * pair + slot] != begin + static_cast<int32_t>(pair - pair_begin)) {
                        throw std::runtime_error("block components at one center are not contiguous; "
                                                 "center-major assignment is inconsistent");
                    }
                }
                range[0] = begin;
                range[1] = end;
            }
        }
        return layout;
    }

    // ------------------------------------------------------------------
    // Canonical layout (canonical.build_canonical_layout)
    // ------------------------------------------------------------------

    CanonicalLayout build_canonical_layout(const PlanData& plan, const GlobalLayout& layout, int lmax, int n_k) {
        CanonicalLayout      canon;
        std::vector<int32_t> orbital_shell;
        canon.shells   = build_shells(plan, orbital_shell);
        canon.lmax     = lmax;
        canon.n_k      = n_k;
        const size_t n_blocks  = layout.n_blocks();
        const size_t n_centers = plan.n_centers();

        // ---- frames: one per distinct bond direction (exact vector equality) ----
        std::map<std::array<double, 3>, int32_t> frame_index;
        canon.block_frame_ids.assign(n_blocks, kGlobalFrame);
        for (size_t block = 0; block < n_blocks; ++block) {
            const size_t row_a = static_cast<size_t>(layout.block_center_rows[2 * block]);
            const size_t row_b = static_cast<size_t>(layout.block_center_rows[2 * block + 1]);
            if (row_a == row_b) {
                continue;
            }
            std::array<double, 3> displacement{};
            for (size_t axis = 0; axis < 3; ++axis) {
                displacement[axis] = plan.center(row_b)[axis] - plan.center(row_a)[axis];
            }
            const double distance = norm3(displacement.data());
            if (distance == 0.0) {
                throw std::runtime_error(
                    "distinct center IDs occupy the same coordinates; two-center partition is undefined");
            }
            const std::array<double, 3> direction{displacement[0] / distance, displacement[1] / distance,
                                                  displacement[2] / distance};
            auto found = frame_index.find(direction);
            if (found == frame_index.end()) {
                found = frame_index.emplace(direction, static_cast<int32_t>(canon.n_frames())).first;
                canon.frames_center_rows.push_back(static_cast<int32_t>(row_a));
                canon.frames_center_rows.push_back(static_cast<int32_t>(row_b));
                canon.frames_directions.insert(canon.frames_directions.end(), direction.begin(), direction.end());
            }
            canon.block_frame_ids[block] = found->second;
        }

        // ---- canonical products per block, signatures, transforms -------------
        using SignatureKey = std::tuple<int, int, int, int, bool>;
        std::map<SignatureKey, int32_t> signature_ids;
        const auto signature_id = [&](int m_a, int m_b, int l_a, int l_b, bool same) {
            const SignatureKey key{m_a, m_b, l_a, l_b, same};
            auto               found = signature_ids.find(key);
            if (found == signature_ids.end()) {
                found = signature_ids.emplace(key, static_cast<int32_t>(canon.signatures.size())).first;
                canon.signatures.push_back(make_signature(m_a, m_b, l_a, l_b, lmax, same));
            }
            return found->second;
        };

        canon.block_product_offsets.assign(n_blocks + 1, 0);
        for (size_t block = 0; block < n_blocks; ++block) {
            const int32_t row_a      = layout.block_center_rows[2 * block];
            const int32_t row_b      = layout.block_center_rows[2 * block + 1];
            const size_t  pair_begin = static_cast<size_t>(layout.block_pair_offsets[block]);
            const size_t  pair_end   = static_cast<size_t>(layout.block_pair_offsets[block + 1]);
            if (row_a == row_b) {
                // Same centre: canonical products are the packed global pairs, in
                // pair-ID order, in the global frame; K = I.
                for (size_t pair = pair_begin; pair < pair_end; ++pair) {
                    const size_t  mu       = static_cast<size_t>(layout.pair_orbitals[2 * pair]);
                    const size_t  nu       = static_cast<size_t>(layout.pair_orbitals[2 * pair + 1]);
                    const int32_t shell_mu = orbital_shell[mu];
                    const int32_t shell_nu = orbital_shell[nu];
                    CanonicalProduct product;
                    product.block_id      = static_cast<int32_t>(block);
                    product.product_index = static_cast<int32_t>(pair - pair_begin);
                    product.shell_a       = shell_mu;
                    product.shell_b       = shell_nu;
                    product.m_a           = plan.orbital_m[mu];
                    product.m_b           = plan.orbital_m[nu];
                    product.signature_id  = signature_id(product.m_a, product.m_b,
                                                         canon.shells[static_cast<size_t>(shell_mu)].l,
                                                         canon.shells[static_cast<size_t>(shell_nu)].l, true);
                    canon.products.push_back(product);
                }
            } else {
                const double* direction = canon.frames_directions.data()
                                          + 3 * static_cast<size_t>(canon.block_frame_ids[block]);
                std::set<int32_t> block_shells;
                for (size_t pair = pair_begin; pair < pair_end; ++pair) {
                    block_shells.insert(orbital_shell[static_cast<size_t>(layout.pair_orbitals[2 * pair])]);
                    block_shells.insert(orbital_shell[static_cast<size_t>(layout.pair_orbitals[2 * pair + 1])]);
                }
                std::vector<int32_t> shells_on_a, shells_on_b;
                for (const int32_t shell : block_shells) {
                    if (canon.shells[static_cast<size_t>(shell)].center_row == row_a) shells_on_a.push_back(shell);
                    if (canon.shells[static_cast<size_t>(shell)].center_row == row_b) shells_on_b.push_back(shell);
                }
                std::map<int, std::vector<double>> rotations; // Rreal^(l)(Q_f) per degree of this frame
                const auto rotation_for = [&](int l) -> const std::vector<double>& {
                    auto found = rotations.find(l);
                    if (found == rotations.end()) {
                        found = rotations.emplace(l, real_harmonic_rotation(l, direction)).first;
                    }
                    return found->second;
                };
                int32_t product_index = 0;
                for (const int32_t shell_a_id : shells_on_a) {
                    const Shell& shell_a = canon.shells[static_cast<size_t>(shell_a_id)];
                    const int    l_a     = shell_a.l;
                    const int    dim_a   = 2 * l_a + 1;
                    const std::vector<double>& rot_a = rotation_for(l_a);
                    for (const int32_t shell_b_id : shells_on_b) {
                        const Shell& shell_b = canon.shells[static_cast<size_t>(shell_b_id)];
                        const int    l_b     = shell_b.l;
                        const int    dim_b   = 2 * l_b + 1;
                        const std::vector<double>& rot_b = rotation_for(l_b);
                        const int32_t column_begin = product_index;
                        for (int m_a = -l_a; m_a <= l_a; ++m_a) {
                            for (int m_b = -l_b; m_b <= l_b; ++m_b) {
                                CanonicalProduct product;
                                product.block_id      = static_cast<int32_t>(block);
                                product.product_index = product_index++;
                                product.shell_a       = shell_a_id;
                                product.shell_b       = shell_b_id;
                                product.m_a           = static_cast<int16_t>(m_a);
                                product.m_b           = static_cast<int16_t>(m_b);
                                product.signature_id  = signature_id(m_a, m_b, l_a, l_b, false);
                                canon.products.push_back(product);
                            }
                        }
                        // K rows: the block's pairs whose orbitals belong to this shell pair.
                        TransformSubblock transform;
                        transform.block_id             = static_cast<int32_t>(block);
                        transform.column_product_begin = column_begin;
                        transform.n_columns            = dim_a * dim_b;
                        for (size_t pair = pair_begin; pair < pair_end; ++pair) {
                            size_t mu = static_cast<size_t>(layout.pair_orbitals[2 * pair]);
                            size_t nu = static_cast<size_t>(layout.pair_orbitals[2 * pair + 1]);
                            // The block's slot-0 centre is row_a; orient (mu, nu) accordingly.
                            if (plan.orbital_center_rows[mu] != row_a) {
                                std::swap(mu, nu);
                            }
                            if (orbital_shell[mu] != shell_a_id || orbital_shell[nu] != shell_b_id) {
                                continue;
                            }
                            const int m_mu = plan.orbital_m[mu];
                            const int m_nu = plan.orbital_m[nu];
                            transform.row_pair_positions.push_back(static_cast<int32_t>(pair - pair_begin));
                            for (int ia = 0; ia < dim_a; ++ia) {
                                const double left = rot_a[static_cast<size_t>((m_mu + l_a) * dim_a + ia)];
                                for (int ib = 0; ib < dim_b; ++ib) {
                                    transform.values.push_back(left * rot_b[static_cast<size_t>((m_nu + l_b) * dim_b + ib)]);
                                }
                            }
                        }
                        if (!transform.row_pair_positions.empty()) {
                            canon.transforms.push_back(std::move(transform));
                        }
                    }
                }
            }
            canon.block_product_offsets[block + 1] = static_cast<int64_t>(canon.products.size());
        }

        // ---- canonical components, centre-major ---------------------------------
        // Ordered by (centre row, block id, product index, slot); a block meets a
        // centre row in exactly one slot, so emitting blocks in id order per centre
        // is that tuple order.
        for (size_t center = 0; center < n_centers; ++center) {
            for (size_t block = 0; block < n_blocks; ++block) {
                const int32_t row_a = layout.block_center_rows[2 * block];
                const int32_t row_b = layout.block_center_rows[2 * block + 1];
                const int32_t count = static_cast<int32_t>(canon.block_product_offsets[block + 1]
                                                           - canon.block_product_offsets[block]);
                const int     slot  = row_a == static_cast<int32_t>(center) ? 0
                                      : (row_b == static_cast<int32_t>(center) && row_a != row_b) ? 1
                                                                                                    : -1;
                if (slot < 0) {
                    continue;
                }
                for (int32_t product = 0; product < count; ++product) {
                    canon.component_center_rows.push_back(static_cast<int32_t>(center));
                    canon.component_block.push_back(static_cast<int32_t>(block));
                    canon.component_product.push_back(product);
                    canon.component_slot.push_back(slot);
                }
            }
        }
        const size_t n_components = canon.n_components();
        canon.component_frame.resize(n_components);
        canon.component_signature.resize(n_components);
        canon.component_n_values.resize(n_components);
        canon.component_value_offsets.assign(n_components + 1, 0);
        for (size_t component = 0; component < n_components; ++component) {
            const size_t block     = static_cast<size_t>(canon.component_block[component]);
            const size_t product   = static_cast<size_t>(canon.block_product_offsets[block])
                                   + static_cast<size_t>(canon.component_product[component]);
            const int32_t signature              = canon.products[product].signature_id;
            canon.component_frame[component]     = canon.block_frame_ids[block];
            canon.component_signature[component] = signature;
            canon.component_n_values[component]  = canon.signatures[static_cast<size_t>(signature)].n_values();
            canon.component_value_offsets[component + 1] =
                canon.component_value_offsets[component]
                + static_cast<int64_t>(canon.component_n_values[component]) * static_cast<int64_t>(n_k);
        }
        canon.center_component_offsets.assign(n_centers + 1, 0);
        for (const int32_t row : canon.component_center_rows) {
            canon.center_component_offsets[static_cast<size_t>(row) + 1] += 1;
        }
        for (size_t row = 0; row < n_centers; ++row) {
            canon.center_component_offsets[row + 1] += canon.center_component_offsets[row];
        }
        canon.block_slot_component_begin.assign(2 * n_blocks, -1);
        for (size_t component = 0; component < n_components; ++component) {
            if (canon.component_product[component] == 0) {
                canon.block_slot_component_begin[2 * static_cast<size_t>(canon.component_block[component])
                                                 + static_cast<size_t>(canon.component_slot[component])] =
                    static_cast<int64_t>(component);
            }
        }
        for (size_t block = 0; block < n_blocks; ++block) {
            for (size_t slot = 0; slot < 2; ++slot) {
                const int64_t begin = canon.block_slot_component_begin[2 * block + slot];
                if (begin < 0) {
                    continue;
                }
                const int64_t count = canon.block_product_offsets[block + 1] - canon.block_product_offsets[block];
                for (int64_t product = 0; product < count; ++product) {
                    const size_t component = static_cast<size_t>(begin + product);
                    if (component >= n_components || canon.component_product[component] != product
                        || canon.component_block[component] != static_cast<int32_t>(block)
                        || canon.component_slot[component] != static_cast<int32_t>(slot)) {
                        throw std::runtime_error("canonical components of one block slot are not contiguous");
                    }
                }
            }
        }

        canon.m_max = 0;
        for (const Signature& signature : canon.signatures) {
            for (const Channel& channel : signature.channels) {
                canon.m_max = std::max(canon.m_max, std::abs(channel.signed_order));
            }
        }
        return canon;
    }

    // ------------------------------------------------------------------
    // Block geometry (canonical_builder.block_geometry)
    // ------------------------------------------------------------------

    BlockGeometry block_geometry(const PlanData& plan, const GlobalLayout& layout, size_t block,
                                 const NumericalOptions& options) {
        BlockGeometry geometry;
        geometry.row_a = layout.block_center_rows[2 * block];
        geometry.row_b = layout.block_center_rows[2 * block + 1];
        std::array<double, 3> displacement{};
        for (size_t axis = 0; axis < 3; ++axis) {
            displacement[axis] = plan.center(static_cast<size_t>(geometry.row_a))[axis]
                                 - plan.center(static_cast<size_t>(geometry.row_b))[axis];
        }
        geometry.separation = norm3(displacement.data());
        if (geometry.row_a != geometry.row_b && geometry.separation == 0.0) {
            throw std::runtime_error(
                "distinct center IDs occupy the same coordinates; two-center partition is undefined");
        }
        const size_t pair_begin = static_cast<size_t>(layout.block_pair_offsets[block]);
        const size_t pair_end   = static_cast<size_t>(layout.block_pair_offsets[block + 1]);
        geometry.beta_min       = std::numeric_limits<double>::infinity();
        for (size_t pair = pair_begin; pair < pair_end; ++pair) {
            const double sum = plan.orbital_alphas[static_cast<size_t>(layout.pair_orbitals[2 * pair])]
                               + plan.orbital_alphas[static_cast<size_t>(layout.pair_orbitals[2 * pair + 1])];
            geometry.beta_min = std::min(geometry.beta_min, sum);
        }
        geometry.r_max = geometry.separation + options.tail_exponent_value() / geometry.beta_min;
        std::vector<double> breakpoints;
        if (geometry.separation > 0.0) {
            breakpoints.push_back(geometry.separation);
        }
        geometry.grid = panelled_legendre_grid(0.0, geometry.r_max, options.radial_panels_value(),
                                               options.radial_order_value(), breakpoints);
        return geometry;
    }

    // ------------------------------------------------------------------
    // Directed rotation schedule (rotation.enumerate_rotation_records)
    // ------------------------------------------------------------------

    RotationSchedule enumerate_rotation_records(const PlanData& plan, const GlobalLayout& layout, int lmax) {
        const size_t      n_centers = plan.n_centers();
        std::set<int32_t> active(layout.component_center_rows.begin(), layout.component_center_rows.end());
        RotationSchedule  schedule;
        schedule.index_lut.assign(n_centers * n_centers, -1);
        for (const int32_t x_row : active) {
            for (const int32_t y_row : active) {
                if (x_row == y_row) {
                    continue;
                }
                std::array<double, 3> displacement{};
                for (size_t axis = 0; axis < 3; ++axis) {
                    displacement[axis] = plan.center(static_cast<size_t>(x_row))[axis]
                                         - plan.center(static_cast<size_t>(y_row))[axis];
                }
                const double distance = norm3(displacement.data());
                if (distance == 0.0) {
                    continue;
                }
                schedule.index_lut[static_cast<size_t>(x_row) * n_centers + static_cast<size_t>(y_row)] =
                    static_cast<int32_t>(schedule.n_records());
                schedule.center_rows.push_back(x_row);
                schedule.center_rows.push_back(y_row);
                for (size_t axis = 0; axis < 3; ++axis) {
                    schedule.directions.push_back(displacement[axis] / distance);
                }
            }
        }
        schedule.l_offsets = rotation_l_offsets(lmax);
        return schedule;
    }

} // namespace ft_eri
