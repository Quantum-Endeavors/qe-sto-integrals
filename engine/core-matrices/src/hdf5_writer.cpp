#include "sto_core/hdf5_writer.hpp"

#include <hdf5.h>
#include <stdexcept>

namespace sto_core {

namespace {

void check(hid_t id, const char* what) {
    if (id < 0) throw std::runtime_error(std::string("HDF5 error: ") + what);
}

void write_matrix(hid_t file, const char* name, const std::vector<double>& flat, int n) {
    hsize_t dims[2] = {static_cast<hsize_t>(n), static_cast<hsize_t>(n)};
    hid_t space = H5Screate_simple(2, dims, nullptr);
    hid_t dset = H5Dcreate2(file, name, H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(dset, name);
    H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, flat.data());
    H5Dclose(dset);
    H5Sclose(space);
}

void write_coordinates(hid_t file, const char* name, const std::vector<double>& flat, int n_rows) {
    hsize_t dims[2] = {static_cast<hsize_t>(n_rows), 3};
    hid_t space = H5Screate_simple(2, dims, nullptr);
    hid_t dset = H5Dcreate2(file, name, H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(dset, name);
    H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, flat.data());
    H5Dclose(dset);
    H5Sclose(space);
}

void write_double_vector(hid_t file, const char* name, const std::vector<double>& values) {
    hsize_t dims[1] = {values.size()};
    hid_t space = H5Screate_simple(1, dims, nullptr);
    hid_t dset = H5Dcreate2(file, name, H5T_NATIVE_DOUBLE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(dset, name);
    H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
    H5Dclose(dset);
    H5Sclose(space);
}

void write_int_vector(hid_t file, const char* name, const std::vector<int>& values) {
    hsize_t dims[1] = {values.size()};
    hid_t space = H5Screate_simple(1, dims, nullptr);
    hid_t dset = H5Dcreate2(file, name, H5T_NATIVE_INT, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(dset, name);
    H5Dwrite(dset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
    H5Dclose(dset);
    H5Sclose(space);
}

void write_string_attr(hid_t file, const char* name, const std::string& value) {
    hid_t str_type = H5Tcopy(H5T_C_S1);
    H5Tset_size(str_type, value.size() + 1);
    hid_t space = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(file, name, str_type, space, H5P_DEFAULT, H5P_DEFAULT);
    check(attr, name);
    H5Awrite(attr, str_type, value.c_str());
    H5Aclose(attr);
    H5Sclose(space);
    H5Tclose(str_type);
}

} // namespace

void write_hdf5(const std::string& path, const CoreMatrices& matrices, const PlanData& data) {
    hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    check(file, path.c_str());

    write_matrix(file, "S", matrices.S, matrices.n);
    write_matrix(file, "H_core", matrices.H_core, matrices.n);
    write_matrix(file, "T", matrices.T, matrices.n);
    write_matrix(file, "V_ne", matrices.V_ne, matrices.n);
    // <mu|x_k|nu>, origin (0, 0, 0), bohr. Absent from files written before 2026-10.
    write_matrix(file, "dipole_x", matrices.dipole_x, matrices.n);
    write_matrix(file, "dipole_y", matrices.dipole_y, matrices.n);
    write_matrix(file, "dipole_z", matrices.dipole_z, matrices.n);

    if (!matrices.W.empty()) write_matrix(file, "W", matrices.W, matrices.n); // <grad mu|V_ne|grad nu>

    write_int_vector(file, "center_ids", data.center_ids);
    write_int_vector(file, "center_elements", data.center_elements);
    write_coordinates(file, "center_coordinates", data.center_coordinates, data.n_centers());
    write_int_vector(file, "orbital_center_ids", data.orbital_center_rows);
    write_int_vector(file, "orbital_n", data.orbital_n);
    write_int_vector(file, "orbital_l", data.orbital_l);
    write_int_vector(file, "orbital_m", data.orbital_m);
    write_double_vector(file, "orbital_alphas", data.orbital_alphas);
    write_double_vector(file, "orbital_norms", data.orbital_norms);

    write_string_attr(file, "format_name", "sto_core_matrices_cpp");
    write_string_attr(file, "format_version", "1");
    write_string_attr(
        file, "metadata_json",
        "{\"n_basis_functions\":" + std::to_string(matrices.n) + ",\"n_centers\":" + std::to_string(data.n_centers())
            + ",\"r_max\":" + std::to_string(matrices.r_max) + "}"
    );

    H5Fclose(file);
}

} // namespace sto_core
