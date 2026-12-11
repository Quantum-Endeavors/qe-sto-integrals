#include "hdf5_file.hpp"

#include <limits>
#include <sstream>
#include <stdexcept>

namespace fourier_sto::h5 {

    namespace {

        [[nodiscard]] std::runtime_error fail(const std::string& what) {
            return std::runtime_error(what);
        }

        /**
         * H5::Exception is not a std::exception; run every H5Cpp operation
         * through this so callers only ever see std::runtime_error carrying
         * both our context and HDF5's own detail message.
         */
        template<typename Operation>
        [[nodiscard]] auto guarded(std::string_view context, Operation&& operation) {
            try {
                return operation();
            } catch (const H5::Exception& error) {
                throw fail(std::string{context} + ": " + error.getDetailMsg());
            }
        }

        /** Silence HDF5's stderr error stack; exceptions carry the context. */
        void silence_error_stack() {
            static const bool once = [] {
                H5::Exception::dontPrint();
                return true;
            }();
            (void)once;
        }

        [[nodiscard]] H5::Attribute open_attribute(const H5::H5File& file,
                                                   std::string_view object_path,
                                                   std::string_view name) {
            return guarded("missing attribute '" + std::string{name} + "' on '"
                               + std::string{object_path} + "'",
                           [&] {
                               const H5::Group object =
                                   file.openGroup(std::string{object_path});
                               return object.openAttribute(std::string{name});
                           });
        }

    } // namespace

    H5::H5File open_file(const std::filesystem::path& path) {
        silence_error_stack();
        try {
            return H5::H5File{path.string(), H5F_ACC_RDONLY};
        } catch (const H5::Exception& error) {
            throw fail("could not open HDF5 file '" + path.string() + "': "
                       + error.getDetailMsg());
        }
    }

    bool has_attribute(const H5::H5File& file, std::string_view object_path,
                       std::string_view name) {
        try {
            const H5::Group object = file.openGroup(std::string{object_path});
            return object.attrExists(std::string{name});
        } catch (const H5::Exception&) {
            return false;
        }
    }

    i64 read_int_attribute(const H5::H5File& file, std::string_view object_path,
                           std::string_view name) {
        const H5::Attribute attribute = open_attribute(file, object_path, name);
        if (attribute.getDataType().getClass() != H5T_INTEGER) {
            throw fail("attribute '" + std::string{name} + "' is not an integer");
        }
        i64 value = 0;
        (void)guarded("could not read attribute '" + std::string{name} + "'", [&] {
            attribute.read(H5::PredType::NATIVE_INT64, &value);
            return 0;
        });
        return value;
    }

    f64 read_float_attribute(const H5::H5File& file, std::string_view object_path,
                             std::string_view name) {
        const H5::Attribute attribute  = open_attribute(file, object_path, name);
        const H5T_class_t   type_class = attribute.getDataType().getClass();
        if (type_class != H5T_FLOAT && type_class != H5T_INTEGER) {
            throw fail("attribute '" + std::string{name} + "' is not numeric");
        }
        f64 value = 0.0;
        (void)guarded("could not read attribute '" + std::string{name} + "'", [&] {
            attribute.read(H5::PredType::NATIVE_DOUBLE, &value);
            return 0;
        });
        return value;
    }

    std::string read_string_attribute(const H5::H5File& file, std::string_view object_path,
                                      std::string_view name) {
        const H5::Attribute attribute = open_attribute(file, object_path, name);
        const H5::DataType  type      = attribute.getDataType();
        if (type.getClass() != H5T_STRING) {
            throw fail("attribute '" + std::string{name} + "' is not a string");
        }
        std::string buffer = guarded(
            "could not read attribute '" + std::string{name} + "'", [&] {
                std::string result;
                attribute.read(type, result);
                return result;
            });
        if (const usize terminator = buffer.find('\0'); terminator != std::string::npos) {
            buffer.resize(terminator);
        }
        for (const char value : buffer) {
            if (static_cast<unsigned char>(value) > 0x7fU) {
                throw fail("attribute '" + std::string{name} + "' contains non-ASCII bytes");
            }
        }
        return buffer;
    }

    std::string type_string(const H5::DataType& type) {
        const H5T_class_t type_class = type.getClass();
        const usize       width      = type.getSize();
        std::string       kind;
        switch (type_class) {
            case H5T_FLOAT: kind = "f"; break;
            case H5T_INTEGER:
                kind = H5Tget_sign(type.getId()) == H5T_SGN_NONE ? "u" : "i";
                break;
            case H5T_COMPOUND: kind = "compound"; break;
            case H5T_STRING: kind = "S"; break;
            default: kind = "?"; break;
        }
        if (type_class == H5T_FLOAT || type_class == H5T_INTEGER) {
            const H5T_order_t order = H5Tget_order(type.getId());
            const std::string prefix =
                order == H5T_ORDER_LE ? "<" : (order == H5T_ORDER_BE ? ">" : "|");
            return prefix + kind + std::to_string(width);
        }
        return kind + std::to_string(width);
    }

    bool is_complex128_file_type(const H5::DataType& type) {
        if (type.getClass() != H5T_COMPOUND || type.getSize() != 16) {
            return false;
        }
        const H5::CompType compound{type.getId()};
        // CompType(hid_t) does not bump the reference; keep `type` alive and
        // detach by re-opening through a copy id instead: use the C queries
        // directly on the id, which is simplest and copy-free.
        const hid_t id = type.getId();
        if (H5Tget_nmembers(id) != 2) {
            return false;
        }
        for (unsigned member = 0; member < 2; ++member) {
            const hid_t member_type = H5Tget_member_type(id, member);
            const bool  ok = H5Tget_member_offset(id, member) == member * 8
                            && H5Tequal(member_type, H5T_IEEE_F64LE) > 0;
            (void)H5Tclose(member_type);
            if (!ok) {
                return false;
            }
        }
        return true;
    }

    H5::CompType complex128_memory_type() {
        H5::CompType type{sizeof(c128)};
        type.insertMember("r", 0, H5::PredType::NATIVE_DOUBLE);
        type.insertMember("i", sizeof(f64), H5::PredType::NATIVE_DOUBLE);
        return type;
    }

    usize checked_product(std::span<const u64> extents) {
        usize result = 1;
        for (const u64 extent : extents) {
            if (extent != 0 && result > std::numeric_limits<usize>::max() / extent) {
                throw fail("dataset element count overflow");
            }
            result *= static_cast<usize>(extent);
        }
        return result;
    }

    std::string shape_string(std::span<const u64> shape) {
        std::ostringstream output;
        output << '(';
        for (usize axis = 0; axis < shape.size(); ++axis) {
            output << shape[axis];
            if (axis + 1 != shape.size()) {
                output << ", ";
            }
        }
        output << ')';
        return output.str();
    }

    namespace {

        struct OpenDataset {
            H5::DataSet      dataset;
            std::vector<u64> shape;
        };

        [[nodiscard]] OpenDataset open_checked(const H5::H5File& file, std::string_view path,
                                               usize rank) {
            H5::DataSet dataset =
                guarded("file is missing required dataset '" + std::string{path} + "'",
                        [&] { return file.openDataSet(std::string{path}); });

            const H5::DataSpace space      = dataset.getSpace();
            const int           shape_rank = space.getSimpleExtentNdims();
            if (shape_rank < 0 || static_cast<usize>(shape_rank) != rank) {
                throw fail("dataset '" + std::string{path} + "' has rank "
                           + std::to_string(shape_rank) + "; expected "
                           + std::to_string(rank));
            }
            std::vector<hsize_t> dims(rank);
            (void)space.getSimpleExtentDims(dims.data());
            return {std::move(dataset), {dims.begin(), dims.end()}};
        }

    } // namespace

    template<typename T>
    std::vector<T> read_dataset(const H5::H5File& file, std::string_view path, usize rank,
                                std::vector<u64>& shape_out) {
        OpenDataset open = open_checked(file, path, rank);

        if (!(open.dataset.getDataType() == expected_file_type<T>())) {
            throw fail("dataset '" + std::string{path} + "' has file dtype "
                       + type_string(open.dataset.getDataType()) + "; expected "
                       + type_string(expected_file_type<T>()));
        }

        const usize    count = checked_product(open.shape);
        std::vector<T> values(count);
        if (count != 0) {
            (void)guarded("could not read dataset '" + std::string{path} + "'", [&] {
                open.dataset.read(values.data(), native_memory_type<T>());
                return 0;
            });
        }
        shape_out = std::move(open.shape);
        return values;
    }

    template std::vector<f64> read_dataset<f64>(const H5::H5File&, std::string_view, usize,
                                                std::vector<u64>&);
    template std::vector<i64> read_dataset<i64>(const H5::H5File&, std::string_view, usize,
                                                std::vector<u64>&);
    template std::vector<i32> read_dataset<i32>(const H5::H5File&, std::string_view, usize,
                                                std::vector<u64>&);
    template std::vector<i16> read_dataset<i16>(const H5::H5File&, std::string_view, usize,
                                                std::vector<u64>&);

    std::vector<c128> read_complex_dataset(const H5::H5File& file, std::string_view path,
                                           usize rank, std::vector<u64>& shape_out) {
        OpenDataset open = open_checked(file, path, rank);

        if (!is_complex128_file_type(open.dataset.getDataType())) {
            throw fail("dataset '" + std::string{path} + "' has file dtype "
                       + type_string(open.dataset.getDataType())
                       + "; expected the complex128 compound (two <f8 members at "
                         "offsets 0 and 8)");
        }

        const usize       count = checked_product(open.shape);
        std::vector<c128> values(count);
        if (count != 0) {
            const H5::CompType memory_type = complex128_memory_type();
            (void)guarded("could not read dataset '" + std::string{path} + "'", [&] {
                open.dataset.read(values.data(), memory_type);
                return 0;
            });
        }
        shape_out = std::move(open.shape);
        return values;
    }

    usize nonnegative_index(i64 value, std::string_view description) {
        if (value < 0) {
            throw fail(std::string{description} + " is negative");
        }
        return static_cast<usize>(value);
    }

} // namespace fourier_sto::h5
