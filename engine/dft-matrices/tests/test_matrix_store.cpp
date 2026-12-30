/*
 * Several molecules sharing the device: whatever is loaded, evicted or released in between, every matrix must
 * equal the one a fresh MatrixBuilder gives, and the integrals must be read only when they are not there.
 * Also the parts underneath (reading integrals from HDF5, sharing memory) and the request protocol on top.
 *
 *   test_matrix_store host|cuda <scratch directory>
 */

#include "sto_dft/files.hpp"
#include "sto_dft/serve.hpp"
#include "sto_dft/spin_density.hpp"
#include "test_backend.hpp"

#include <H5Cpp.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace sto_dft;

namespace {

    int failures = 0;

    void check(bool ok, const std::string& what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        failures += ok ? 0 : 1;
    }

    template<typename Call>
    bool refuses(Call&& call) {
        try {
            call();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    }

    /** Hydrogen atoms with one 1s function each and made-up integrals: enough to tell molecules apart. */
    struct Fixture {
        Molecule molecule;
        vec<f64> zeta, eri, eri_long, density;

        explicit Fixture(usize atoms, f64 seed) {
            for (usize a = 0; a < atoms; ++a) {
                const f64 t = static_cast<f64>(a);
                molecule.elements.push_back(1);
                molecule.coordinates.insert(molecule.coordinates.end(), {1.5 * t, 0.4 * std::sin(seed + t), seed * 0.1 * t});
                zeta.push_back(1.0 + 0.1 * seed + 0.05 * t);
            }
            const u64 count = EriSource{atoms, {}}.size();
            for (u64 i = 0; i < count; ++i) {
                eri.push_back(1.0 / (1.0 + seed + static_cast<f64>(i)));
                eri_long.push_back(0.3 * std::cos(seed + static_cast<f64>(i)));
            }
            for (usize i = 0; i < atoms; ++i)
                for (usize j = 0; j < atoms; ++j) density.push_back(i == j ? 1.0 : 0.1 / (1.0 + std::abs(static_cast<f64>(i) - static_cast<f64>(j))));
        }

        [[nodiscard]] Basis basis() const {
            vec<i32> atom, quantum;
            for (usize a = 0; a < zeta.size(); ++a) {
                atom.push_back(static_cast<i32>(a));
                quantum.insert(quantum.end(), {1, 0, 0});
            }
            return make_slater_basis(molecule, atom, quantum, zeta);
        }

        static EriSource source(const vec<f64>& values, usize functions, u64* reads = nullptr) {
            return {functions, [&values, reads](u64 first, std::span<f64> out) {
                        std::copy_n(values.begin() + static_cast<i64>(first), out.size(), out.begin());
                        if (reads != nullptr) *reads += out.size();
                    }};
        }

        [[nodiscard]] MoleculeSource stored(u64* reads = nullptr) const {
            return {molecule, basis(), source(eri, zeta.size(), reads), source(eri_long, zeta.size(), reads), 0.3};
        }

        /** More electrons of one spin than of the other. */
        [[nodiscard]] Fixture open_shell() const {
            Fixture     out = *this;
            const usize nn  = density.size();
            out.density.resize(2 * nn);
            for (usize i = 0; i < nn; ++i) {
                out.density[i]      = 0.8 * density[i];
                out.density[nn + i] = 0.2 * density[i];
            }
            return out;
        }

        [[nodiscard]] Potential fresh(const std::string& functional, const BuilderOptions& options) const {
            MatrixInput input{molecule, basis(), build_grid(molecule, grid_preset("coarse")), {}, source(eri, zeta.size()), {}};
            if (functional == "wb97m-v") {
                input.nonlocal_grid = build_grid(molecule, nonlocal_shape(grid_preset("coarse")));
                input.eri_long      = source(eri_long, zeta.size());
            }
            return MatrixBuilder(std::move(input), functional, options, static_cast<int>(spin_count(density, zeta.size()))).build(density);
        }

        /** A result file with what the program reads; `compress` stores the integrals in a form that needs HDF5. */
        void write(const std::string& path, bool compress, bool with_eri = true) const {
            H5::H5File file(path, H5F_ACC_TRUNC);
            const auto put = [&](const std::string& name, const void* data, const H5::PredType& type, vec<hsize_t> extent) {
                file.createDataSet(name, type, H5::DataSpace(static_cast<int>(extent.size()), extent.data())).write(data, type);
            };
            const hsize_t n = zeta.size();
            vec<i32>      atom, one(n, 1), zero(n, 0);
            vec<f64>      overlap(n * n, 0.0), kinetic(n * n, 0.0);
            for (usize i = 0; i < n; ++i) {
                atom.push_back(static_cast<i32>(i));
                overlap[i * n + i] = 1.0; // the starting density uses only the blocks of single atoms
                kinetic[i * n + i] = 0.5 * zeta[i] * zeta[i];
            }
            file.createGroup("geometry");
            file.createGroup("basis");
            put("geometry/Z", molecule.elements.data(), H5::PredType::NATIVE_INT32, {n});
            put("geometry/coordinates", molecule.coordinates.data(), H5::PredType::NATIVE_DOUBLE, {n, 3});
            put("basis/atom", atom.data(), H5::PredType::NATIVE_INT32, {n});
            put("basis/n", one.data(), H5::PredType::NATIVE_INT32, {n});
            put("basis/l", zero.data(), H5::PredType::NATIVE_INT32, {n});
            put("basis/m", zero.data(), H5::PredType::NATIVE_INT32, {n});
            put("basis/zeta", zeta.data(), H5::PredType::NATIVE_DOUBLE, {n});
            put("S", overlap.data(), H5::PredType::NATIVE_DOUBLE, {n, n});
            put("T", kinetic.data(), H5::PredType::NATIVE_DOUBLE, {n, n});
            put("H", kinetic.data(), H5::PredType::NATIVE_DOUBLE, {n, n});
            if (!with_eri) return;
            for (const auto& [name, values] : {std::pair{"eri", &eri}, std::pair{"eri_lr", &eri_long}}) {
                H5::DSetCreatPropList layout;
                const hsize_t         chunk = 13, count = values->size();
                layout.setChunk(1, &chunk);
                if (compress) layout.setDeflate(4);
                H5::DataSet set = file.createDataSet(name, H5::PredType::IEEE_F64LE, H5::DataSpace(1, &count), layout);
                set.write(values->data(), H5::PredType::NATIVE_DOUBLE);
                const f64 omega = 0.3;
                set.createAttribute("omega", H5::PredType::IEEE_F64LE, H5::DataSpace(H5S_SCALAR)).write(H5::PredType::NATIVE_DOUBLE, &omega);
            }
        }
    };

    f64 largest_difference(const vec<f64>& a, const vec<f64>& b) {
        if (a.size() != b.size()) return INFINITY;
        f64 worst = 0.0;
        for (usize i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
        return worst;
    }

    void check_sharing() {
        const auto      gigabytes = [](f64 x) { return static_cast<usize>(x * static_cast<f64>(usize{1} << 30)); };
        const EriSource small{100, {}}, large{400, {}}; // 0.1 and 24 GiB
        const usize     s = small.size() * sizeof(f64), l = large.size() * sizeof(f64);
        const auto      both = share_device_memory(2 * l, large, large);
        check(both.first == l && both.second == l, "two sets that fit stay whole");
        const auto one = share_device_memory(l + gigabytes(5), large, large);
        check(one.first == l && one.second == gigabytes(5), "the second set gives way first");
        const auto tight = share_device_memory(l, large, large);
        check(tight.first == l - gigabytes(1) && tight.second == gigabytes(1), "but keeps enough to be streamed");
        const auto tiny = share_device_memory(s, small, large);
        check(tiny.first + tiny.second <= s && tiny.second > 0, "never more than there is");
    }

    void check_files(const std::string& directory, const Fixture& fixture) {
        for (const bool compress : {false, true}) {
            const std::string path = directory + (compress ? "/compressed.h5" : "/plain.h5");
            fixture.write(path, compress);
            const EriSource source = InputFile{path}.eri("eri", fixture.zeta.size());
            bool            same   = true;
            for (const auto& [first, count] : {std::pair<u64, u64>{0, source.size()}, {5, 1}, {12, 2}, {7, 40}, {source.size() - 3, 3}}) {
                vec<f64> got(count);
                source.read(first, got);
                same = same && std::equal(got.begin(), got.end(), fixture.eri.begin() + static_cast<i64>(first));
            }
            check(same, compress ? "integrals from a compressed file" : "integrals from a plain file");
        }
    }

    void check_store(const BuilderOptions& backend, const vec<Fixture>& fixtures) {
        const auto same = [&](MatrixStore& store, usize i, const std::string& functional, const std::string& when, bool open_shell = false) {
            const Fixture   fixture = open_shell ? fixtures[i].open_shell() : fixtures[i];
            const Potential want    = fixture.fresh(functional, backend);
            const Potential got     = store.build(std::to_string(i), functional, "coarse", fixture.density).potential;
            check(largest_difference(want.effective, got.effective) < 1e-12 && std::abs(want.exchange_correlation - got.exchange_correlation) < 1e-12
                      && std::abs(want.coulomb - got.coulomb) < 1e-12,
                  "molecule " + std::to_string(i) + ", " + functional + ", " + when);
        };
        const auto on_device = [](const MatrixStore& store, usize i) { return store.state().at(std::to_string(i)).device_bytes; };
        vec<u64>   reads(fixtures.size(), 0);
        const auto fill = [&](MatrixStore& store) {
            for (usize i = 0; i < fixtures.size(); ++i) store.open(std::to_string(i), fixtures[i].stored(&reads[i]));
        };

        MatrixStore all{{.backend = backend.backend}};
        fill(all);
        check(all.device_bytes() == 0, "opening loads nothing");
        for (const auto name : functional_names()) same(all, 0, std::string{name}, "functionals in turn");
        const u64 tensor = fixtures[0].eri.size();
        for (const auto name : functional_names()) same(all, 0, std::string{name}, "open shell", true);
        same(all, 0, "pbe0", "closed shell again");
        check(reads[0] == 2 * tensor, "each set of integrals was read once for five functionals, closed and open shell");
        for (usize i = 1; i < fixtures.size(); ++i) same(all, i, "pbe0", "with others on the device");
        same(all, 0, "pbe0", "again");
        check(reads[0] == 2 * tensor && on_device(all, 0) > 0 && on_device(all, 1) > 0 && on_device(all, 2) > 0, "all stay on the device when they fit");

        check(refuses([&] { (void)all.build("0", "lda", "coarse", fixtures[0].density); }), "refuses an unknown functional");
        check(refuses([&] { (void)all.build("0", "pbe0", "huge", fixtures[0].density); }), "refuses an unknown grid");
        check(refuses([&] { (void)all.build("9", "pbe0", "coarse", fixtures[0].density); }), "refuses an unknown molecule");
        check(refuses([&] { all.open("0", fixtures[0].stored()); }), "refuses a name in use");
        check(refuses([&] { (void)all.build("0", "pbe0", "coarse", fixtures[1].density); }), "refuses a density of another size");
        MoleculeSource short_range = fixtures[0].stored();
        short_range.eri_long       = {};
        all.open("short", std::move(short_range));
        check(refuses([&] { (void)all.build("short", "wb97m-v", "coarse", fixtures[0].density); }), "refuses wb97m-v without long-range integrals");
        same(all, 0, "pbe0", "after refusals");
        check(reads[0] == 2 * tensor, "and nothing was read again");

        const usize one = std::max({on_device(all, 0), on_device(all, 1), on_device(all, 2)});
        all.release();
        check(all.device_bytes() == 0, "release frees everything");
        same(all, 1, "wb97m-v", "after release");
        all.close("1");
        check(all.device_bytes() == 0 && refuses([&] { all.close("1"); }), "closing frees the molecule");

        // room for two: the one used longest ago gives way. The estimates are upper bounds, hence the margin.
        std::ranges::fill(reads, 0);
        MatrixStore two{{.backend = backend.backend, .device_bytes = 5 * one / 2}};
        fill(two);
        for (const usize i : {0, 1, 0, 2}) {
            same(two, i, "pbe0", "room for two");
            check(two.device_bytes() <= 5 * one / 2, "within the limit");
        }
        check(on_device(two, 0) > 0 && on_device(two, 1) == 0 && on_device(two, 2) > 0, "the least recently used one is evicted");
        same(two, 1, "pbe0", "back after eviction");
        check(on_device(two, 0) == 0 && reads[1] == 2 * fixtures[1].eri.size(), "evicting the next, reading its integrals again");
    }

    void check_protocol(const BuilderOptions& backend, const std::string& directory, const Fixture& fixture) {
        using nlohmann::json;
        const std::string path = directory + "/plain.h5", start = directory + "/start.h5", output = directory + "/potential.h5";
        const json requests[] = {
            {{"command", "open"}, {"molecule", "h"}, {"result", path}, {"id", 1}},
            {{"command", "starting_density"}, {"molecule", "h"}, {"output", start}},
            {{"command", "build"}, {"molecule", "h"}, {"functional", "wb97m-v"}, {"grid", "coarse"}, {"density", start}, {"output", output}, {"parts", true}},
            {{"command", "build"}, {"molecule", "x"}, {"functional", "pbe"}, {"density", start}, {"output", output}},
            {{"command", "build"}, {"molecule", "h"}, {"functional", "pbe"}, {"density", directory + "/none.h5"}, {"output", output}},
            {{"command", "release"}},
            {{"command", "close"}, {"molecule", "h"}},
            {{"command", "dance"}, {"id", "last"}},
        };
        std::stringstream in, out;
        in << "not json\n\n";
        for (const json& r : requests) in << r.dump() << "\n";
        const int code = serve({.backend = backend.backend}, in, out);
        vec<json> replies;
        for (std::string line; std::getline(out, line);) replies.push_back(json::parse(line));
        check(code == 0 && replies.size() == 9, "one reply per request, blank lines skipped");
        if (replies.size() != 9) return;
        const bool expected[] = {false, true, true, true, false, false, true, true, false};
        for (usize i = 0; i < 9; ++i) check(replies[i]["ok"] == expected[i], "reply " + std::to_string(i) + ": " + replies[i].dump());
        check(replies[1]["id"] == 1 && replies[1]["n_basis_functions"] == fixture.zeta.size() && replies[8]["id"] == "last", "ids come back");
        check(replies[4]["kind"] == "request" && replies[5]["kind"] == "failed", "kinds of errors");
        check(replies[3]["device_bytes"] > 0 && replies[3]["integrals_on_device"] == 1.0 && replies[6]["device_bytes"] == 0, "memory is reported");

        Fixture at_start = fixture;
        at_start.density = InputFile{start}.doubles("density");
        const Potential want = at_start.fresh("wb97m-v", backend);
        const InputFile written{output};
        check(largest_difference(written.doubles("veff"), want.effective) < 1e-12 && written.has("K_long")
                  && std::abs(replies[3]["energy_xc"].get<f64>() - want.exchange_correlation) < 1e-12,
              "the matrix of a request");
    }

    /** The same molecules once more, with the density split between the spins. */
    void check_open_shell_requests(const BuilderOptions& backend, const std::string& start, const std::string& output, const std::string& without,
                                   const std::string& with) {
        using nlohmann::json;
        const vec<f64>    total = InputFile{start}.doubles("density");
        const usize       n     = static_cast<usize>(std::lround(std::sqrt(static_cast<f64>(total.size()))));
        const std::string halves = output + ".halves", one_spin = output + ".one_spin", odd = output + ".odd";
        const auto        write  = [&](const std::string& path, f64 alpha, f64 beta) {
            vec<f64> both;
            for (const f64 share : {alpha, beta})
                for (const f64 d : total) both.push_back(share * d);
            OutputFile file{path};
            file.spin_matrices("density", n, both);
            file.finish();
        };
        write(halves, 0.5, 0.5);
        write(one_spin, 1.0, 0.0);
        OutputFile wrong{odd};
        wrong.matrix("density", 3, n * n, vec<f64>(3 * n * n, 0.0));
        wrong.finish();
        const auto request = [&](const char* command, const char* molecule, const char* functional, const std::string& density) {
            return json{{"command", command}, {"molecule", molecule}, {"functional", functional}, {"grid", "coarse"}, {"density", density}, {"output", output}};
        };
        std::stringstream in, out;
        for (const json& r : {json{{"command", "open"}, {"molecule", "h"}, {"result", with}}, json{{"command", "open"}, {"molecule", "n"}, {"result", without}},
                              request("forces", "h", "wb97m-v", start), request("forces", "h", "wb97m-v", halves), request("forces", "n", "r2scan", start),
                              request("forces", "n", "r2scan", halves), request("forces", "h", "pbe0", one_spin), request("build", "h", "pbe0", odd),
                              request("build", "h", "pbe0", one_spin)})
            in << r.dump() << "\n";
        (void)serve({.backend = backend.backend}, in, out);
        vec<json> replies;
        for (std::string line; std::getline(out, line);) replies.push_back(json::parse(line));
        check(replies.size() == 9, "one reply per open-shell request");
        if (replies.size() != 9) return;
        for (const usize i : {2, 3, 4, 5, 6, 8}) check(replies[i]["ok"] == true, "open shell, reply " + std::to_string(i) + ": " + replies[i].dump().substr(0, 200));
        check(replies[7]["ok"] == false && replies[7]["kind"] == "request", "refuses three densities");
        for (const usize i : {2, 4}) {
            f64 worst = std::abs(replies[i]["energy_total"].get<f64>() - replies[i + 1]["energy_total"].get<f64>());
            for (usize a = 0; a < n; ++a)
                for (usize d = 0; d < 3; ++d) worst = std::max(worst, std::abs(replies[i]["forces"][a][d].get<f64>() - replies[i + 1]["forces"][a][d].get<f64>()));
            check(worst < 1e-10, "equal spins give the closed shell's energy and forces");
        }
        const auto extent = [&] {
            const H5::H5File file(output, H5F_ACC_RDONLY);
            hsize_t          size[3] = {};
            const auto       space   = file.openDataSet("veff").getSpace();
            return space.getSimpleExtentNdims() == 3 && space.getSimpleExtentDims(size) == 3 && size[0] == 2 && size[1] == n && size[2] == n;
        };
        check(extent(), "one matrix per spin");
    }

    /** The forces themselves are checked in test_forces and check_slater_forces.py; here, what a request does around them. */
    void check_force_requests(const BuilderOptions& backend, const std::string& directory, const Fixture& fixture) {
        using nlohmann::json;
        const std::string with = directory + "/plain.h5", without = directory + "/without.h5", start = directory + "/start.h5",
                          output = directory + "/potential.h5";
        fixture.write(without, false, false);
        const auto build = [&](const char* molecule, const char* functional) {
            return json{{"command", "build"}, {"molecule", molecule}, {"functional", functional}, {"grid", "coarse"}, {"density", start}, {"output", output}};
        };
        const auto forces = [&](const char* molecule, const char* functional) {
            return json{{"command", "forces"}, {"molecule", molecule}, {"functional", functional}, {"grid", "coarse"}, {"density", start}};
        };
        std::stringstream in, out;
        for (const json& r : {json{{"command", "open"}, {"molecule", "h"}, {"result", with}}, json{{"command", "open"}, {"molecule", "n"}, {"result", without}},
                              json{{"command", "starting_density"}, {"molecule", "h"}, {"output", start}}, build("h", "pbe0"), forces("h", "pbe0"),
                              build("h", "pbe0"), forces("h", "wb97m-v"), build("n", "pbe"), forces("n", "pbe"), forces("n", "pbe0")})
            in << r.dump() << "\n";
        (void)serve({.backend = backend.backend}, in, out);
        vec<json> replies;
        for (std::string line; std::getline(out, line);) replies.push_back(json::parse(line));
        check(replies.size() == 10, "one reply per force request");
        if (replies.size() != 10) return;
        for (usize i = 0; i < 9; ++i) check(replies[i]["ok"] == true, "forces, reply " + std::to_string(i) + ": " + replies[i].dump().substr(0, 200));
        check(replies[9]["ok"] == false && replies[9]["kind"] == "request", "refuses exact exchange without integrals");
        const auto same = [&](usize a, usize b) {
            return std::abs(replies[a]["energy_xc"].get<f64>() - replies[b]["energy_xc"].get<f64>()) < 1e-12
                   && std::abs(replies[a]["energy_coulomb"].get<f64>() - replies[b]["energy_coulomb"].get<f64>()) < 1e-12;
        };
        check(same(3, 4) && same(7, 8), "forces belong to the energies of the matrix");
        check(same(3, 5), "the matrix after forces is the same");
        for (const usize i : {4, 6, 8}) check(replies[i]["forces"].size() == fixture.zeta.size() && replies[i]["forces"][0].size() == 3, "one row per atom");
        check_open_shell_requests(backend, start, output, without, with);
        check(replies[4].contains("exchange_grid_error") && !replies[8].contains("exchange_grid_error"), "the exchange error comes with exact exchange");
    }

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    BuilderOptions options;
    if (!select_backend(argv[1], options)) return 77;
    const std::string directory = std::string{argv[2]} + "/matrix_store_" + argv[1];
    std::filesystem::create_directories(directory);

    const vec<Fixture> fixtures = {Fixture{4, 0.5}, Fixture{3, 1.5}, Fixture{4, 2.5}};
    check_sharing();
    check_files(directory, fixtures[0]);
    check_store(options, fixtures);
    check_protocol(options, directory, fixtures[0]);
    check_force_requests(options, directory, fixtures[0]);
    std::filesystem::remove_all(directory);
    return failures == 0 ? 0 : 1;
}
