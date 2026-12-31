#include "sto_dft/serve.hpp"

#include "sto_dft/files.hpp"
#include "sto_dft/starting_density.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <istream>
#include <ostream>
#include <stdexcept>

#ifdef STO_DFT_HAVE_CUDA
#include "cudax/runtime.hpp"
#endif

namespace sto_dft {

    namespace {

        using nlohmann::json;

        std::string text(const json& request, const char* key) {
            const auto it = request.find(key);
            if (it == request.end() || !it->is_string()) throw std::invalid_argument(std::string{key} + " is missing or not a string");
            return it->get<std::string>();
        }

        class Server {
          public:
            explicit Server(const StoreOptions& options) : cuda_(options.backend == Backend::cuda), store_(options) { }

            json answer(const json& request) {
                const std::string command = text(request, "command");
                if (command == "open") return open(request);
                if (command == "build") return build(request);
                if (command == "forces") return forces(request);
                if (command == "starting_density") return start(request);
                if (command == "status") return status();
                if (command == "close") {
                    const std::string name = text(request, "molecule");
                    store_.close(name);
                    results_.erase(name);
                    return json::object();
                }
                if (command == "release") {
                    store_.release();
                    return status();
                }
                throw std::invalid_argument("unknown command '" + command + "'");
            }

            /** False when CUDA reports an error that every later call would report too. */
            [[nodiscard]] bool usable() const {
#ifdef STO_DFT_HAVE_CUDA
                try {
                    if (cuda_) (void)cudax::device_info();
                } catch (const std::exception&) {
                    return false;
                }
#endif
                return true;
            }

          private:
            json open(const json& request) {
                const std::string name = text(request, "molecule"), path = text(request, "result");
                const InputFile   file{path};
                MoleculeSource    source;
                source.molecule = file.molecule();
                source.basis    = file.slater_basis();
                const usize n   = static_cast<usize>(source.basis.size());
                if (file.has("eri")) source.eri = file.eri("eri", n);
                if (file.has("eri_lr")) {
                    source.eri_long = file.eri("eri_lr", n);
                    source.omega    = file.attribute("eri_lr", "omega");
                }
                store_.open(name, std::move(source));
                results_[name] = path;
                return {{"n_basis_functions", n}, {"integral_bytes", store_.state().at(name).integral_bytes},
                        {"hamiltonian", file.speed_of_light() ? "x2c" : "nonrelativistic"}};
            }

            json start(const json& request) {
                const std::string name = text(request, "molecule"), output = text(request, "output");
                const auto        path = results_.find(name);
                if (path == results_.end()) throw std::invalid_argument("'" + name + "' is not open");
                const InputFile file{path->second};
                const Basis     basis = file.slater_basis();
                const usize     n     = static_cast<usize>(basis.size());
                OutputFile      out{output};
                out.matrix("density", n, n, starting_density(file.molecule(), basis, file.doubles("S"), file.doubles("T"), file.speed_of_light()));
                out.finish();
                return {{"n_basis_functions", n}};
            }

            json build(const json& request) {
                const std::string name = text(request, "molecule"), functional = text(request, "functional");
                const std::string grid  = request.contains("grid") ? text(request, "grid") : "medium";
                const std::string input = text(request, "density"), output = text(request, "output");
                const bool        parts = request.value("parts", false);

                const vec<f64>        density = InputFile{input}.doubles("density");
                const StoredPotential built   = store_.build(name, functional, grid, density, parts);
                json                  reply   = write_potential(output, built.potential, functional, grid);

                const MoleculeState state    = store_.state().at(name);
                reply["load_seconds"]        = built.load_seconds;
                reply["exchange_seconds"]    = built.seconds.exchange;
                reply["grid_seconds"]        = built.seconds.grid;
                reply["integrals_on_device"] = state.resident;
                reply["device_bytes"]        = state.device_bytes;
                return reply;
            }

            json forces(const json& request) {
                const std::string name = text(request, "molecule"), functional = text(request, "functional");
                const std::string grid = request.contains("grid") ? text(request, "grid") : "medium";
                const vec<f64>    density = InputFile{text(request, "density")}.doubles("density");
                const auto        path    = results_.find(name);
                if (path == results_.end()) throw std::invalid_argument("'" + name + "' is not open");
                const StoredForces f = store_.forces(name, functional, grid, density, InputFile{path->second}.core_hamiltonian());

                json rows = json::array();
                for (usize a = 0; a < f.forces.size(); a += 3) rows.push_back({f.forces[a], f.forces[a + 1], f.forces[a + 2]});
                json reply              = energies(f.potential);
                reply["forces"]         = rows;
                reply["energy_total"]   = f.energy;
                reply["net_force"]      = f.net_force;
                if (f.potential.exact_exchange != 0.0) reply["exchange_grid_error"] = f.exchange_grid_error;
                reply["load_seconds"]   = f.load_seconds;
                reply["matrix_seconds"] = f.seconds.exchange + f.seconds.grid;
                reply["force_seconds"]  = f.force_seconds;
                return reply;
            }

            json status() const {
                json molecules = json::object();
                for (const auto& [name, s] : store_.state())
                    molecules[name] = {{"n_basis_functions", s.functions}, {"integral_bytes", s.integral_bytes},
                                       {"device_bytes", s.device_bytes}, {"integrals_on_device", s.resident}};
                json reply = {{"molecules", molecules}, {"device_bytes", store_.device_bytes()}};
#ifdef STO_DFT_HAVE_CUDA
                if (cuda_) {
                    const auto info             = cudax::device_info();
                    reply["device"]             = info.name;
                    reply["device_bytes_free"]  = info.free_bytes;
                    reply["device_bytes_total"] = info.total_bytes;
                }
#endif
                return reply;
            }

            [[maybe_unused]] bool              cuda_;
            MatrixStore                        store_;
            std::map<std::string, std::string> results_; // molecule -> result file
        };

    } // namespace

    json energies(const Potential& v) {
        return {{"energy_coulomb", v.coulomb},     {"energy_xc", v.exchange_correlation}, {"energy_exact_exchange", v.exact_exchange},
                {"energy_semilocal", v.semilocal}, {"energy_nonlocal", v.nonlocal},       {"grid_electrons", v.grid_electrons}};
    }

    json write_potential(const std::string& path, const Potential& v, const std::string& functional, const std::string& grid) {
        const usize n = static_cast<usize>(std::llround(std::sqrt(static_cast<f64>(v.effective.size() / v.spins))));
        OutputFile  out{path};
        out.spin_matrices("veff", n, v.effective);
        const std::pair<const char*, const vec<f64>*> parts[] = {{"J", &v.j}, {"K", &v.k}, {"K_long", &v.k_long}, {"vxc", &v.xc}};
        for (const auto& [name, matrix] : parts)
            if (!matrix->empty()) out.spin_matrices(name, n, *matrix);
        out.attribute("functional", functional);
        out.attribute("grid", grid);
        out.attribute("libxc_version", libxc_version());
        const json report = energies(v);
        for (const auto& [name, value] : report.items()) out.attribute(name, value.get<f64>());
        out.finish();
        return report;
    }

    int serve(const StoreOptions& options, std::istream& in, std::ostream& out) {
#ifdef STO_DFT_HAVE_CUDA
        cudax::clear_device_memory_on_free(); // the molecules may belong to different people
#endif
        Server server{options};
        for (std::string line; std::getline(in, line);) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            json id, reply;
            bool usable = true;
            const auto failed = [&](const char* kind, const std::exception& e) {
                reply = {{"ok", false}, {"error", e.what()}, {"kind", kind}};
            };
            try {
                const json request = json::parse(line);
                if (!request.is_object()) throw std::invalid_argument("a request is a JSON object");
                if (request.contains("id")) id = request["id"];
                reply       = server.answer(request);
                reply["ok"] = true;
            } catch (const std::invalid_argument& e) {
                failed("request", e);
            } catch (const json::exception& e) {
                failed("request", e);
            } catch (const std::exception& e) {
                usable = server.usable();
                failed(usable ? "failed" : "gpu_lost", e);
            }
            if (!id.is_null()) reply["id"] = id;
            out << reply.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
            if (!usable) return 1;
        }
        return 0;
    }

} // namespace sto_dft
