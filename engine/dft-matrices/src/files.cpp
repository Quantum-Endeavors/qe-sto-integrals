#include "sto_dft/files.hpp"

#include "sto_dft/spin_density.hpp"

#include <H5Cpp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <filesystem>
#include <stdexcept>

namespace sto_dft {

    namespace {
        [[noreturn]] void fail(const std::string& path, const std::string& what, const H5::Exception& e) {
            throw std::runtime_error(path + ": " + what + " (" + e.getDetailMsg() + ")");
        }

        template<typename T>
        vec<T> read_all(const H5::H5File& file, const std::string& path, const std::string& name, const H5::PredType& type) {
            try {
                const H5::DataSet set = file.openDataSet(name);
                vec<T>            out(static_cast<usize>(set.getSpace().getSimpleExtentNpoints()));
                if (!out.empty()) set.read(out.data(), type);
                return out;
            } catch (const H5::Exception& e) {
                fail(path, "cannot read " + name, e);
            }
        }

        /**
         * Reads a 1-D dataset of plain little-endian doubles straight from the file, with several threads.
         * HDF5 reads with one, which is several times slower than main memory or a fast disk.
         */
        class DirectReader {
          public:
            /** Null when the values are not stored as they are (compressed, another type, not all written). */
            static std::shared_ptr<const DirectReader> open(const std::string& path, const H5::H5File& file, const H5::DataSet& set) {
                const H5::DSetCreatPropList layout = set.getCreatePlist();
                hsize_t                     user_block = 0;
                H5Pget_userblock(file.getCreatePlist().getId(), &user_block);
                if (!(set.getDataType() == H5::PredType::IEEE_F64LE) || layout.getNfilters() != 0 || user_block != 0
                    || set.getSpace().getSimpleExtentNdims() != 1)
                    return nullptr;
                const u64 total  = static_cast<u64>(set.getSpace().getSimpleExtentNpoints());
                auto      reader = std::make_shared<DirectReader>();
                if (layout.getLayout() == H5D_CONTIGUOUS) {
                    reader->chunk_ = std::max<u64>(total, 1);
                    reader->address_.push_back(H5Dget_offset(set.getId()));
                } else if (layout.getLayout() == H5D_CHUNKED) {
                    hsize_t chunk = 0;
                    layout.getChunk(1, &chunk);
                    reader->chunk_ = chunk;
                    reader->address_.assign((total + chunk - 1) / chunk, HADDR_UNDEF);
                    const auto visit = [](const hsize_t* offset, unsigned, haddr_t address, hsize_t, void* self) -> herr_t {
                        auto&       r = *static_cast<DirectReader*>(self);
                        const usize c = offset[0] / r.chunk_;
                        if (c < r.address_.size()) r.address_[c] = address;
                        return 0;
                    };
                    if (H5Dchunk_iter(set.getId(), H5P_DEFAULT, visit, reader.get()) < 0) return nullptr;
                } else
                    return nullptr;
                if (std::ranges::find(reader->address_, HADDR_UNDEF) != reader->address_.end()) return nullptr;
                reader->file_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                return reader->file_ < 0 ? nullptr : reader;
            }

            DirectReader() = default;
            ~DirectReader() {
                if (file_ >= 0) ::close(file_);
            }
            DirectReader(const DirectReader&)            = delete;
            DirectReader& operator=(const DirectReader&) = delete;

            /** False on an I/O error or a truncated file. */
            [[nodiscard]] bool read(u64 first, std::span<f64> out) const {
                constexpr u64    kPiece = u64{1} << 18; // values, 2 MiB
                const i64        pieces = static_cast<i64>((out.size() + kPiece - 1) / kPiece);
                std::atomic<bool> good{true};
#pragma omp parallel for schedule(dynamic) num_threads(8) if (pieces > 1)
                for (i64 i = 0; i < pieces; ++i) {
                    const u64 begin = static_cast<u64>(i) * kPiece;
                    if (!read_piece(first + begin, out.subspan(begin, std::min<u64>(kPiece, out.size() - begin)))) good = false;
                }
                return good;
            }

          private:
            [[nodiscard]] bool read_piece(u64 first, std::span<f64> out) const {
                while (!out.empty()) { // chunk by chunk
                    const u64 c = first / chunk_, inside = first % chunk_;
                    const u64 count = std::min<u64>(out.size(), chunk_ - inside);
                    char*     to    = reinterpret_cast<char*>(out.data());
                    off_t     from  = static_cast<off_t>(address_[c] + inside * sizeof(f64));
                    for (usize left = count * sizeof(f64); left > 0;) {
                        const ssize_t got = ::pread(file_, to, left, from);
                        if (got < 0 && errno == EINTR) continue;
                        if (got <= 0) return false;
                        to += got;
                        from += got;
                        left -= static_cast<usize>(got);
                    }
                    out = out.subspan(count);
                    first += count;
                }
                return true;
            }

            int          file_  = -1;
            u64          chunk_ = 1; // values
            vec<haddr_t> address_;   // of every chunk
        };
    } // namespace

    InputFile::InputFile(const std::string& path) : path_(path) {
        H5::Exception::dontPrint();
        try {
            file_ = std::make_shared<H5::H5File>(path, H5F_ACC_RDONLY);
        } catch (const H5::Exception& e) {
            fail(path, "cannot open", e);
        }
    }
    InputFile::~InputFile()                    = default;
    InputFile::InputFile(InputFile&&) noexcept = default;

    bool     InputFile::has(const std::string& dataset) const { return file_->nameExists(dataset); }
    vec<f64> InputFile::doubles(const std::string& dataset) const {
        return read_all<f64>(*file_, path_, dataset, H5::PredType::NATIVE_DOUBLE);
    }
    vec<i32> InputFile::integers(const std::string& dataset) const {
        return read_all<i32>(*file_, path_, dataset, H5::PredType::NATIVE_INT32);
    }

    f64 InputFile::attribute(const std::string& object, const std::string& name) const {
        try {
            f64 value = 0.0;
            file_->openDataSet(object).openAttribute(name).read(H5::PredType::NATIVE_DOUBLE, &value);
            return value;
        } catch (const H5::Exception& e) {
            fail(path_, "cannot read attribute " + name + " of " + object, e);
        }
    }

    Molecule InputFile::molecule() const {
        Molecule m{integers("geometry/Z"), doubles("geometry/coordinates")};
        if (m.coordinates.size() != 3 * m.elements.size() || m.elements.empty())
            throw std::runtime_error(path_ + ": malformed /geometry");
        return m;
    }

    Basis InputFile::slater_basis() const {
        const vec<i32> n = integers("basis/n"), l = integers("basis/l"), m = integers("basis/m");
        if (l.size() != n.size() || m.size() != n.size()) throw std::runtime_error(path_ + ": malformed /basis");
        vec<i32> quantum;
        for (usize i = 0; i < n.size(); ++i) quantum.insert(quantum.end(), {n[i], l[i], m[i]});
        return make_slater_basis(molecule(), integers("basis/atom"), std::move(quantum), doubles("basis/zeta"));
    }

    std::optional<f64> InputFile::speed_of_light() const {
        return has("H_x2c") ? std::optional{attribute("H_x2c", "speed_of_light")} : std::nullopt;
    }

    CoreHamiltonian InputFile::core_hamiltonian() const {
        if (!has("H_x2c")) return {doubles("H"), {}};
        return {doubles("H_x2c"), X2cMatrices{doubles("S"), doubles("T"), doubles("V"), doubles("W"), *speed_of_light()}};
    }

    EriSource InputFile::eri(const std::string& dataset, usize functions) const {
        EriSource source;
        source.functions = functions;
        try {
            auto       set    = std::make_shared<H5::DataSet>(file_->openDataSet(dataset));
            const auto stored = set->getSpace().getSimpleExtentNpoints();
            if (static_cast<u64>(stored) != source.size())
                throw std::runtime_error(path_ + ": /" + dataset + " does not have the size this basis needs");
            source.read = [file = file_, set, path = path_, dataset, direct = DirectReader::open(path_, *file_, *set)](
                              u64 first, std::span<f64> out) {
                if (direct) {
                    if (!direct->read(first, out)) throw std::runtime_error(path + ": cannot read /" + dataset);
                    return;
                }
                try {
                    const hsize_t start = first, count = out.size();
                    H5::DataSpace from = set->getSpace(), to(1, &count);
                    from.selectHyperslab(H5S_SELECT_SET, &count, &start);
                    set->read(out.data(), H5::PredType::NATIVE_DOUBLE, to, from);
                } catch (const H5::Exception& e) {
                    fail(path, "cannot read " + dataset, e);
                }
            };
        } catch (const H5::Exception& e) {
            fail(path_, "cannot open " + dataset, e);
        }
        return source;
    }

    OutputFile::OutputFile(std::string path) : path_(std::move(path)) {
        H5::Exception::dontPrint();
        try {
            file_ = std::make_unique<H5::H5File>(path_ + ".partial", H5F_ACC_TRUNC);
        } catch (const H5::Exception& e) {
            fail(path_, "cannot create", e);
        }
    }

    OutputFile::~OutputFile() {
        if (file_ == nullptr) return; // finished
        file_.reset();
        std::remove((path_ + ".partial").c_str());
    }

    void OutputFile::matrix(const std::string& name, usize rows, usize columns, std::span<const f64> values) {
        write(name, std::array<u64, 2>{rows, columns}, values);
    }

    void OutputFile::spin_matrices(const std::string& name, usize functions, std::span<const f64> values) {
        const usize spins = spin_count(values, functions);
        if (spins == 1) matrix(name, functions, functions, values);
        else write(name, std::array<u64, 3>{spins, functions, functions}, values);
    }

    void OutputFile::write(const std::string& name, std::span<const u64> extent, std::span<const f64> values) {
        try {
            const vec<hsize_t> size(extent.begin(), extent.end());
            file_->createDataSet(name, H5::PredType::IEEE_F64LE, H5::DataSpace(static_cast<int>(size.size()), size.data()))
                .write(values.data(), H5::PredType::NATIVE_DOUBLE);
        } catch (const H5::Exception& e) {
            fail(path_, "cannot write " + name, e);
        }
    }

    void OutputFile::attribute(const std::string& name, f64 value) {
        file_->createAttribute(name, H5::PredType::IEEE_F64LE, H5::DataSpace(H5S_SCALAR)).write(H5::PredType::NATIVE_DOUBLE, &value);
    }

    void OutputFile::attribute(const std::string& name, const std::string& value) {
        const H5::StrType type(H5::PredType::C_S1, H5T_VARIABLE);
        file_->createAttribute(name, type, H5::DataSpace(H5S_SCALAR)).write(type, value);
    }

    void OutputFile::finish() {
        try {
            file_->close();
        } catch (const H5::Exception& e) {
            fail(path_, "cannot finish", e);
        }
        file_.reset();
        std::filesystem::rename(path_ + ".partial", path_);
    }

} // namespace sto_dft
