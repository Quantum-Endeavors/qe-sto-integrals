#pragma once

/* The long-running mode of sto-dft-matrices: one JSON request per line in, one JSON reply per line out. */

#include "sto_dft/matrix_store.hpp"

#include <nlohmann/json_fwd.hpp>

#include <iosfwd>
#include <string>

namespace sto_dft {

    /** The energies of a matrix, as they are reported. */
    nlohmann::json energies(const Potential& potential);

    /** Writes the output file of one matrix and returns energies(). */
    nlohmann::json write_potential(const std::string& path, const Potential& potential, const std::string& functional,
                                   const std::string& grid);

    /**
     * Answers requests until `in` ends; docs/kohn-sham-matrices.md lists them. A request that fails is
     * answered and changes nothing else. Returns the exit code: 1 when the GPU became unusable.
     */
    [[nodiscard]] int serve(const StoreOptions& options, std::istream& in, std::ostream& out);

} // namespace sto_dft
