#pragma once

/*
 * One atom triple of the (AA|BC) pass, fully described for an evaluator (internal header):
 * the grid (radial nodes + a shared table of angular grids), the A orbital pairs' potentials
 * (only the pairs selected for this triple), and the B and C orbitals. Built on the host by
 * three_centre_eri.cpp; evaluated there or by the CUDA evaluator (cuda/three_centre.cu).
 *
 * result[q * nb * nc + u * nc + v] = int V_q(r) phi_u(r) phi_v(r) d^3r over the grid, where q
 * runs over the selected A pairs, u over B's orbitals and v over C's.
 */

#include "fourier_sto/three_centre_eri.hpp"
#include "three_centre_math.hpp"

#include <array>
#include <memory>

namespace fourier_sto::three_centre {

    /** Angular product grids for every theta count 1..max_theta (Gauss-Legendre x 2n uniform phi). */
    struct DirectionTable {
        usize          max_theta = 0;
        vec<Direction> dirs;
        vec<int>       first; // first[nt] = start of the nt grid (2 nt^2 directions)
    };

    struct TripleSpec {
        // ---- grid
        std::shared_ptr<const DirectionTable> directions;
        vec<Node>                             nodes;        // in order: centre, then radius
        u64                                   n_candidates = 0;
        f64                                   xyz[3][3]{};  // A, B, C
        f64                                   inv_sep[3][3]{};
        int                                   becke_iterations = 4;
        f64                                   screen           = 1e-20;
        // ---- A potentials: pair q has terms [term_first[q], term_first[q+1])
        vec<Radial> radials;
        vec<Term>   terms;
        vec<int>    term_first;
        vec<int>    pair_radial_first, pair_radial_count; // per pair: its shell pair's radials (L = 0, 1, ...)
        int         big_lmax = 0;
        // ---- B and C
        vec<Shell>   shells_b, shells_c;
        vec<Orbital> orbitals_b, orbitals_c;
        int          lmax_b = 0, lmax_c = 0;
        // ---- shared constants
        std::array<f64, kNormRow * kNormRow> norm{}; // see real_harmonics

        [[nodiscard]] usize n_a() const { return term_first.empty() ? 0 : term_first.size() - 1; }
        [[nodiscard]] usize n_bc() const { return orbitals_b.size() * orbitals_c.size(); }

        [[nodiscard]] GridView view(const Direction* dirs, const Node* node_data, const Shell* sb, const Shell* sc) const {
            GridView g{};
            g.nodes   = node_data;
            g.n_nodes = static_cast<int>(nodes.size());
            g.dirs    = dirs;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    g.xyz[i][j]     = xyz[i][j];
                    g.inv_sep[i][j] = inv_sep[i][j];
                }
            }
            g.becke_iterations = becke_iterations;
            g.screen           = screen;
            g.shells_b         = sb;
            g.n_shells_b       = static_cast<int>(shells_b.size());
            g.shells_c         = sc;
            g.n_shells_c       = static_cast<int>(shells_c.size());
            return g;
        }
    };

} // namespace fourier_sto::three_centre

namespace fourier_sto {

    /** Something that evaluates triples (the CUDA evaluator; three_centre_eri.cpp has the host one). */
    class ThreeCentreDevice {
      public:
        virtual ~ThreeCentreDevice() = default;
        /** result has spec.n_a() * spec.n_bc() entries; returns the grid points kept. */
        virtual usize evaluate(const three_centre::TripleSpec& spec, f64* result) = 0;
    };

} // namespace fourier_sto
