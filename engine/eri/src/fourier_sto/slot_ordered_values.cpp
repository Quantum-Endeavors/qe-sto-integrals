#include "fourier_sto/slot_ordered_values.hpp"

#include "fourier_sto/threads.hpp"

#include <H5Cpp.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

namespace fourier_sto {

    namespace {

        /** Create the dataset with its storage allocated and return the storage's offset in the file. */
        [[nodiscard]] haddr_t create_dataset(const std::filesystem::path& path, const std::string& name,
                                             usize n_values) {
            try {
                H5::H5File file{path.string(),
                                static_cast<unsigned>(std::filesystem::exists(path) ? H5F_ACC_RDWR : H5F_ACC_EXCL)};
                H5::DSetCreatPropList create;
                create.setAllocTime(H5D_ALLOC_TIME_EARLY);
                create.setFillTime(H5D_FILL_TIME_NEVER);
                const hsize_t     length[1] = {n_values};
                const H5::DataSet values =
                    file.createDataSet(name, H5::PredType::IEEE_F64LE, H5::DataSpace{1, length}, create);
                return values.getOffset();
            } catch (const H5::Exception& error) {
                throw std::runtime_error("cannot create " + name + " in " + path.string() + ": " + error.getDetailMsg());
            }
        }

        /** work(first, last) over [0, count) on host threads, a contiguous part each. */
        template<typename Work>
        void on_threads(usize count, const Work& work) {
            constexpr usize kMinPerThread = usize{1} << 16;
            const usize     threads = std::clamp<usize>(count / kMinPerThread, 1, effective_hardware_threads());
            vec<std::thread> pool;
            for (usize t = 1; t < threads; ++t) {
                pool.emplace_back(work, count * t / threads, count * (t + 1) / threads);
            }
            work(0, count / threads);
            for (std::thread& thread : pool) {
                thread.join();
            }
        }

    } // namespace

    SlotOrderedValues::SlotOrderedValues(const std::filesystem::path& file, const std::string& dataset,
                                         std::span<const i32> pair_index_lut, usize n_basis) :
        name_(dataset),
        n_pairs_(n_basis * (n_basis + 1) / 2),
        n_values_(n_pairs_ * (n_pairs_ + 1) / 2),
        pair_(n_pairs_, std::numeric_limits<u32>::max()) {
        if (n_basis == 0 || pair_index_lut.size() != n_basis * n_basis) {
            throw std::invalid_argument("the pair table does not match the basis");
        }
        for (usize a = 0; a < n_basis; ++a) {
            for (usize b = 0; b <= a; ++b) {
                const i32 id = pair_index_lut[a * n_basis + b];
                if (id < 0 || static_cast<usize>(id) >= n_pairs_ || pair_[id] != std::numeric_limits<u32>::max()) {
                    throw std::invalid_argument("the pair table is not one-to-one");
                }
                pair_[id] = static_cast<u32>(a * (a + 1) / 2 + b);
            }
        }

        const haddr_t begin      = create_dataset(file, dataset, n_values_);
        const auto    page       = static_cast<haddr_t>(::sysconf(_SC_PAGESIZE));
        const haddr_t map_begin  = begin / page * page;
        const usize   bytes      = n_values_ * sizeof(f64);
        const int     descriptor = ::open(file.c_str(), O_RDWR);
        if (descriptor < 0) {
            throw std::runtime_error("cannot open " + file.string() + ": " + std::strerror(errno));
        }
        // Take the disk space now: running out of it later would be a SIGBUS, not an error.
        const int space = ::posix_fallocate(descriptor, static_cast<off_t>(begin), static_cast<off_t>(bytes));
        map_bytes_      = static_cast<usize>(begin - map_begin) + bytes;
        void* mapping   = space != 0 ? MAP_FAILED
                                     : ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, descriptor,
                                              static_cast<off_t>(map_begin));
        const int reason = space != 0 ? space : errno;
        ::close(descriptor);
        if (mapping == MAP_FAILED) {
            throw std::runtime_error("cannot write " + std::to_string(bytes) + " bytes to " + file.string() + ": "
                                     + std::strerror(reason));
        }
        mapping_ = mapping;
        values_  = reinterpret_cast<f64*>(static_cast<char*>(mapping) + (begin - map_begin));
    }

    SlotOrderedValues::~SlotOrderedValues() {
        unmap();
    }

    void SlotOrderedValues::unmap() noexcept {
        if (mapping_ != nullptr) {
            ::munmap(std::exchange(mapping_, nullptr), map_bytes_);
            values_ = nullptr;
        }
    }

    usize SlotOrderedValues::row_of(usize packed_index) const noexcept {
        usize low = 0, high = n_pairs_; // row_begin(low) <= packed_index < row_begin(high)
        while (high - low > 1) {
            const usize middle = (low + high) / 2;
            (row_begin(middle) <= packed_index ? low : high) = middle;
        }
        return low;
    }

    void SlotOrderedValues::write(usize offset, std::span<const f64> values) {
        if (values_ == nullptr || offset + values.size() > n_values_) {
            throw std::out_of_range("the ERI range lies outside the tensor");
        }
        std::atomic<usize> non_finite = 0;
        on_threads(values.size(), [&](usize first, usize last) {
            usize       at    = offset + first;
            const usize end   = offset + last;
            usize       wrong = 0;
            for (usize row = row_of(at); at < end; ++row) {
                const usize stop  = std::min(end, row_begin(row + 1));
                const usize bra   = pair_[row];
                const usize bra_0 = bra * (bra + 1) / 2;
                const u32*  ket   = pair_.data() + row + (at - row_begin(row));
                const f64*  from  = values.data() + (at - offset);
                for (usize i = 0; i < stop - at; ++i) {
                    const usize other = ket[i];
                    const f64   value = from[i];
                    wrong += std::isfinite(value) ? 0 : 1;
                    values_[other <= bra ? bra_0 + other : other * (other + 1) / 2 + bra] = value;
                }
                at = stop;
            }
            non_finite += wrong;
        });
        non_finite_ += non_finite;
        written_ += values.size();
    }

    void SlotOrderedValues::overwrite(std::span<const u64> packed_indices, std::span<const f64> values) {
        if (values.empty()) {
            return;
        }
        if (values_ == nullptr || packed_indices.size() != values.size()
            || packed_indices.back() >= n_values_) {
            throw std::out_of_range("the entries lie outside the tensor");
        }
        std::atomic<usize> non_finite = 0;
        on_threads(values.size(), [&](usize first, usize last) {
            usize row = row_of(packed_indices[first]);
            for (usize i = first; i < last; ++i) {
                while (packed_indices[i] >= row_begin(row + 1)) {
                    ++row;
                }
                const usize bra = pair_[row];
                const usize ket = pair_[row + (packed_indices[i] - row_begin(row))];
                const auto [low, high] = std::minmax(bra, ket);
                values_[high * (high + 1) / 2 + low] = values[i];
                non_finite += std::isfinite(values[i]) ? 0 : 1;
            }
        });
        non_finite_ += non_finite;
    }

    void SlotOrderedValues::finish() {
        unmap();
        if (written_ != n_values_) {
            throw std::runtime_error(name_ + ": " + std::to_string(written_) + " of " + std::to_string(n_values_)
                                     + " ERIs were written");
        }
        if (non_finite_ > 0) {
            throw std::runtime_error(name_ + " holds " + std::to_string(non_finite_) + " non-finite values");
        }
    }

} // namespace fourier_sto
