#pragma once

/* HDF5 input and output of sto-dft-matrices and its tests. */

#include "sto_dft/basis.hpp"
#include "sto_dft/grid.hpp"
#include "sto_dft/packed_eri.hpp"
#include "sto_dft/x2c.hpp"
#include "types.hpp"

#include <memory>
#include <span>
#include <string>

namespace H5 {
    class H5File;
}

namespace sto_dft {

    /** Read access to one HDF5 file (docs/result-format.md for result files). */
    class InputFile {
      public:
        explicit InputFile(const std::string& path);
        ~InputFile();
        InputFile(InputFile&&) noexcept;

        [[nodiscard]] bool     has(const std::string& dataset) const;
        [[nodiscard]] vec<f64> doubles(const std::string& dataset) const;
        [[nodiscard]] vec<i32> integers(const std::string& dataset) const;
        [[nodiscard]] f64      attribute(const std::string& object, const std::string& name) const;

        [[nodiscard]] Molecule  molecule() const;     // /geometry
        [[nodiscard]] Basis     slater_basis() const; // /basis
        /** /H_x2c with what it was made from when the file has it (`run --x2c`), else /H. */
        [[nodiscard]] CoreHamiltonian core_hamiltonian() const;
        [[nodiscard]] std::optional<f64> speed_of_light() const; // of /H_x2c; empty without it
        [[nodiscard]] EriSource eri(const std::string& dataset, usize functions) const;

      private:
        std::shared_ptr<H5::H5File> file_;
        std::string                 path_;
    };

    /** Writes `<path>.partial` and renames it when closed by finish(). */
    class OutputFile {
      public:
        explicit OutputFile(std::string path);
        ~OutputFile();
        OutputFile(const OutputFile&)            = delete;
        OutputFile& operator=(const OutputFile&) = delete;

        void matrix(const std::string& name, usize rows, usize columns, std::span<const f64> values);
        /** One N x N matrix as such, two of them as 2 x N x N. */
        void spin_matrices(const std::string& name, usize functions, std::span<const f64> values);
        void attribute(const std::string& name, f64 value);
        void attribute(const std::string& name, const std::string& value);
        void finish();

      private:
        void write(const std::string& name, std::span<const u64> extent, std::span<const f64> values);

        std::string                 path_;
        std::unique_ptr<H5::H5File> file_;
    };

} // namespace sto_dft
