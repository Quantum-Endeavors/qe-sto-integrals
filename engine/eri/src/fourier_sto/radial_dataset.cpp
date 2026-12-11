#include "fourier_sto/radial_dataset.hpp"
#include "hdf5_file.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace fourier_sto {

    namespace {

        [[nodiscard]] std::runtime_error fail(const std::string& what) {
            return std::runtime_error(what);
        }

    } // namespace

    RadialValues::RadialValues(const H5::H5File& file, const std::string& path,
                               usize rdcc_bytes) :
        file_(file) {
        try {
            H5::DSetAccPropList access;
            access.setChunkCache(10007, rdcc_bytes, 1.0);
            dataset_ = file_.openDataSet(path, access);
        } catch (const H5::Exception& error) {
            throw fail("cache is missing the dataset '" + path + "': " + error.getDetailMsg());
        }

        const H5::DataSpace space = dataset_.getSpace();
        if (space.getSimpleExtentNdims() != 1) {
            throw fail("radial/values must have rank 1");
        }
        hsize_t dims[1] = {};
        (void)space.getSimpleExtentDims(dims);
        size_ = static_cast<usize>(dims[0]);

        if (!(dataset_.getDataType() == H5::PredType::IEEE_F64LE)) {
            throw fail("radial/values has file dtype " + h5::type_string(dataset_.getDataType())
                       + "; expected <f8");
        }

        const H5::DSetCreatPropList create = dataset_.getCreatePlist();
        if (create.getLayout() != H5D_CHUNKED) {
            throw fail("radial/values must use chunked storage");
        }
        hsize_t chunk_dims[1] = {};
        if (create.getChunk(1, chunk_dims) != 1) {
            throw fail("could not read the radial/values chunk extent");
        }
        chunk_ = static_cast<usize>(chunk_dims[0]);

        const int filter_count = create.getNfilters();
        bool      has_fletcher = false;
        for (int index = 0; index < filter_count; ++index) {
            unsigned int       flags    = 0;
            size_t             elements = 0;
            unsigned int       config   = 0;
            char               name[1]  = {};
            const H5Z_filter_t id =
                create.getFilter(index, flags, elements, nullptr, 0, name, config);
            if (id == H5Z_FILTER_FLETCHER32) {
                has_fletcher = true;
            } else {
                throw fail("radial/values carries unsupported filter id " + std::to_string(id)
                           + " (compression and transforms are forbidden)");
            }
        }
        if (!has_fletcher) {
            throw fail("radial/values must carry the Fletcher32 checksum filter");
        }
        if (create.isFillValueDefined() != H5D_FILL_VALUE_USER_DEFINED) {
            throw fail("radial/values must define a NaN fill value");
        }
        f64 fill = 0.0;
        create.getFillValue(H5::PredType::NATIVE_DOUBLE, &fill);
        if (!std::isnan(fill)) {
            throw fail("radial/values fill value must be NaN");
        }
        opened_ = true;
    }

    RadialValues::RadialValues(usize detached_size) : size_(detached_size) { }

    usize RadialValues::size() const noexcept {
        return size_;
    }
    usize RadialValues::size_bytes() const noexcept {
        return size_ * sizeof(f64);
    }
    usize RadialValues::chunk_extent() const noexcept {
        return chunk_;
    }

    void RadialValues::read_all(std::span<f64> destination) const {
        if (!opened_) {
            throw fail("radial/values is not host-readable (empty handle or a device-resident payload)");
        }
        if (destination.size() != size_) {
            throw std::invalid_argument("read_all destination has the wrong size");
        }
        if (size_ == 0) {
            return;
        }
        try {
            dataset_.read(destination.data(), H5::PredType::NATIVE_DOUBLE);
        } catch (const H5::Exception& error) {
            throw fail("reading radial/values failed (corrupted chunk or truncated file?): "
                       + error.getDetailMsg());
        }
        ++read_calls_;
    }

    void RadialValues::read_range(usize begin, std::span<f64> destination) const {
        if (!opened_) {
            throw fail("radial/values is not host-readable (empty handle or a device-resident payload)");
        }
        if (begin + destination.size() > size_) {
            throw std::invalid_argument("radial/values range out of bounds");
        }
        if (destination.empty()) {
            return;
        }
        try {
            H5::DataSpace file_space = dataset_.getSpace();
            const hsize_t start[1]   = {begin};
            const hsize_t extent[1]  = {destination.size()};
            file_space.selectHyperslab(H5S_SELECT_SET, extent, start);
            const H5::DataSpace memory_space{1, extent};
            dataset_.read(destination.data(), H5::PredType::NATIVE_DOUBLE, memory_space,
                          file_space);
        } catch (const H5::Exception& error) {
            throw fail("reading a radial/values range failed (corrupted chunk?): "
                       + error.getDetailMsg());
        }
        ++read_calls_;
    }

    void require_finite_values(std::span<const f64> values, usize flat_begin,
                               std::span<const i64> component_value_offsets,
                               std::span<const i32> component_n_values) {
        for (usize index = 0; index < values.size(); ++index) {
            if (std::isfinite(values[index])) {
                continue;
            }
            const i64  flat = static_cast<i64>(flat_begin + index);
            const auto it   = std::upper_bound(component_value_offsets.begin(),
                                             component_value_offsets.end(), flat);
            const usize component =
                static_cast<usize>(it - component_value_offsets.begin()) - 1;
            const i64 local = flat - component_value_offsets[component];
            const i64 width = component_n_values[component];
            throw fail("radial/values contains a non-finite value at canonical component "
                       + std::to_string(component) + ", k " + std::to_string(local / width)
                       + ", value " + std::to_string(local % width));
        }
    }

} // namespace fourier_sto
