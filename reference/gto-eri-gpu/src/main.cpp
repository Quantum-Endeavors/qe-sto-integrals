/*
 * gto-eri-gpu: gto-eri's STO ERIs on the GPU, shell quartet by shell quartet.
 *
 *   gto-eri-gpu clusters clusters.jsonl -o out_dir [--streams 4] [--devices 0,1] [--shard i/n]
 *   gto-eri-gpu blocks plan.json quartets.json [-o out.json] [--streams 4] [--device 0]
 *   gto-eri-gpu request request.json          (one JSON list of single integrals; results on stdout)
 *   gto-eri-gpu bench [--l 3,3,3,3] [--zeta 1.0] [--levels 0..6]
 *
 * clusters: one JSON object per line, {"cluster_id", "centers": [{center_id, coordinates}],
 * "orbitals": [{orbital_index, center_id, n, l, m, zeta}]} -- the planner's plan document (orbitals
 * in its order: atoms, shells ascending, m = -l..l). For every canonical shell quartet touching
 * >= --min-centres distinct centres it computes all components and keeps the canonical
 * entries (mu >= nu, lam >= sig, pair(mu,nu) >= pair(lam,sig)), each with the planner's packed
 * slot index. Output per cluster, written atomically: <out_dir>/<cluster_id>.bin --
 *     char[8] "GTOGPU1\0", uint64 n, uint64 slot[n], double value[n], double error[n],
 *     uint8 level[n], uint8 converged[n]
 * sorted by slot, plus one line in <out_dir>/done.jsonl. Clusters whose .bin exists are skipped.
 *
 * blocks: a plan document (the same format, "cluster_id" optional) and a list of shell quartets,
 * {"shell_quartets": [[a, b, c, d], ...]} with shells numbered in plan order, or
 * {"orbital_quartets": [[mu, nu, lam, sig], ...]} (each mapped to the shell quartet holding it;
 * duplicates computed once). Every component of every block is written, as JSON:
 *     {"method", "options", "blocks": [{"shells", "first_orbitals", "l", "values", "errors",
 *      "level", "converged", "seconds"}]}
 * --omega W (> 0) computes the long-range integrals, erf(W r12)/r12 instead of 1/r12, in every mode.
 *
 * values[(((ia * nb + ib) * nc + ic) * nd + id)] is (first_a + ia, first_b + ib | first_c + ic,
 * first_d + id), i_x = m_x + l_x. Exit status 3 if any block did not converge.
 */

#include "engine.hpp"
#include "gto_expansion.hpp"
#include "json_lite.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

    namespace json = json_lite;
    namespace fs   = std::filesystem;
    using gto_eri_gpu::Shell;

    void usage() {
        std::fprintf(stderr,
                     "usage: gto-eri-gpu clusters <clusters.jsonl> -o <dir> [--streams N] [--devices 0,1,..] [--shard i/n]\n"
                     "                   [--min-centres 3] [--limit N] [options]\n"
                     "       gto-eri-gpu blocks <plan.json> <quartets.json> [-o out.json] [--streams N] [--device D] [options]\n"
                     "       gto-eri-gpu request <request.json | -> [options]\n"
                     "       gto-eri-gpu bench [--l a,b,c,d] [--zeta z] [--start-level k] [options]\n"
                     "options: --rel-tol X --abs-tol X --confirm N --omega W --screen-tol X --start-level K --max-level K --r-bytes B\n");
    }

    std::string num(double x) {
        if (!std::isfinite(x)) return "null";
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.17g", x);
        return buf;
    }

    double as_double(const json::Value& v) {
        if (!v.is_number()) throw std::invalid_argument("expected a number");
        return v.number().value;
    }
    int as_int(const json::Value& v) {
        if (!v.is_number() || !v.number().is_integer) throw std::invalid_argument("expected an integer");
        return static_cast<int>(v.number().integer);
    }

    std::uint64_t pair_index(std::uint64_t a, std::uint64_t b) {
        if (a < b) std::swap(a, b);
        return a * (a + 1) / 2 + b;
    }

    // ---- clusters ----------------------------------------------------------------------------

    struct ClusterShell {
        Shell shell;
        int   first = 0; // orbital index of m = -l
        int   center = 0;
    };

    struct Cluster {
        std::string               id;
        std::vector<ClusterShell> shells;
    };

    Cluster parse_cluster(const std::string& line) {
        const json::Value doc = json::parse(line);
        Cluster           c;
        if (doc.contains("cluster_id")) c.id = doc.at("cluster_id").string();
        std::map<int, std::array<double, 3>> centers;
        for (const auto& ce : doc.at("centers").array()) {
            std::array<double, 3> xyz{};
            for (size_t d = 0; d < 3; ++d) xyz[d] = as_double(ce.at("coordinates").array()[d]);
            centers[as_int(ce.at("center_id"))] = xyz;
        }
        const auto& orbs = doc.at("orbitals").array();
        for (size_t i = 0; i < orbs.size();) {
            const auto& o = orbs[i];
            ClusterShell s;
            s.center       = as_int(o.at("center_id"));
            s.shell.n      = as_int(o.at("n"));
            s.shell.l      = as_int(o.at("l"));
            s.shell.zeta   = as_double(o.contains("zeta") ? o.at("zeta") : o.at("alpha"));
            s.shell.center = centers.at(s.center);
            s.first        = as_int(o.at("orbital_index"));
            if (s.first != static_cast<int>(i)) throw std::invalid_argument("orbital_index out of order");
            for (int m = -s.shell.l; m <= s.shell.l; ++m, ++i) {
                if (i >= orbs.size()) throw std::invalid_argument("truncated shell");
                const auto& om = orbs[i];
                if (as_int(om.at("m")) != m || as_int(om.at("l")) != s.shell.l || as_int(om.at("n")) != s.shell.n ||
                    as_int(om.at("center_id")) != s.center ||
                    as_double(om.contains("zeta") ? om.at("zeta") : om.at("alpha")) != s.shell.zeta)
                    throw std::invalid_argument("orbitals of a shell must be consecutive with m = -l..l");
            }
            gto_eri_gpu::validate(s.shell);
            c.shells.push_back(s);
        }
        return c;
    }

    struct Task {
        std::array<int, 4> s{};
        double             cost = 0.0;
        size_t             order = 0;
    };

    struct Record {
        std::uint64_t slot;
        double        value, error;
        std::uint8_t  level, converged;
    };

    double task_cost(const Cluster& c, const std::array<int, 4>& s) {
        auto nt = [](int L) { return (L + 1) * (L + 2) * (L + 3) / 6.0; };
        const int l0 = c.shells[s[0]].shell.l, l1 = c.shells[s[1]].shell.l, l2 = c.shells[s[2]].shell.l, l3 = c.shells[s[3]].shell.l;
        return nt(l0 + l1) * nt(l2 + l3) * (2 * l2 + 1) * (2 * l3 + 1) + 50.0;
    }

    std::vector<Task> cluster_tasks(const Cluster& c, int min_centres) {
        std::vector<Task> tasks;
        const int         ns = static_cast<int>(c.shells.size());
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b <= a; ++b)
                for (int cc = 0; cc <= a; ++cc)
                    for (int d = 0; d <= cc; ++d) {
                        if (pair_index(a, b) < pair_index(cc, d)) continue;
                        std::set<int> centres{c.shells[a].center, c.shells[b].center, c.shells[cc].center, c.shells[d].center};
                        if (static_cast<int>(centres.size()) < min_centres) continue;
                        Task t;
                        t.s     = {a, b, cc, d};
                        t.cost  = task_cost(c, t.s);
                        t.order = tasks.size();
                        tasks.push_back(t);
                    }
        return tasks;
    }

    void extract(const Cluster& c, const Task& t, const gto_eri_gpu::ShellQuartetResult& r, std::vector<Record>& out) {
        const auto& A = c.shells[t.s[0]];
        const auto& B = c.shells[t.s[1]];
        const auto& C = c.shells[t.s[2]];
        const auto& D = c.shells[t.s[3]];
        const int   nA = 2 * A.shell.l + 1, nB = 2 * B.shell.l + 1, nC = 2 * C.shell.l + 1, nD = 2 * D.shell.l + 1;
        const bool  same_ab = t.s[0] == t.s[1], same_cd = t.s[2] == t.s[3];
        const bool  same_pair = t.s[0] == t.s[2] && t.s[1] == t.s[3];
        for (int i = 0; i < nA; ++i)
            for (int j = 0; j < nB; ++j)
                for (int k = 0; k < nC; ++k)
                    for (int l = 0; l < nD; ++l) {
                        const std::uint64_t mu = A.first + i, nu = B.first + j, lam = C.first + k, sig = D.first + l;
                        if (same_ab && mu < nu) continue;
                        if (same_cd && lam < sig) continue;
                        const std::uint64_t P = pair_index(mu, nu), Q = pair_index(lam, sig);
                        if (same_pair && P < Q) continue;
                        const size_t idx = ((static_cast<size_t>(i) * nB + j) * nC + k) * nD + l;
                        out.push_back({pair_index(P, Q), r.value[idx], r.estimated_error[idx], static_cast<std::uint8_t>(r.level),
                                       static_cast<std::uint8_t>(r.converged)});
                    }
    }

    template <class T>
    void write_array(std::ofstream& f, const std::vector<Record>& recs, T Record::*field) {
        std::vector<T> v;
        v.reserve(recs.size());
        for (const auto& r : recs) v.push_back(r.*field);
        f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    }

    int run_clusters(int argc, char** argv, gto_eri_gpu::Options opt, int i0) {
        std::string      input, out_dir;
        int              streams = 4, min_centres = 3, shard = 0, n_shards = 1;
        long             limit = -1;
        std::vector<int> devices{0};
        for (int i = i0; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
                return argv[++i];
            };
            if (arg == "-o") out_dir = value();
            else if (arg == "--streams") streams = std::stoi(value());
            else if (arg == "--min-centres") min_centres = std::stoi(value());
            else if (arg == "--limit") limit = std::stol(value());
            else if (arg == "--shard") {
                const std::string v = value();
                shard               = std::stoi(v.substr(0, v.find('/')));
                n_shards            = std::stoi(v.substr(v.find('/') + 1));
            } else if (arg == "--devices") {
                devices.clear();
                std::stringstream ss(value());
                for (std::string tok; std::getline(ss, tok, ',');) devices.push_back(std::stoi(tok));
            } else if (input.empty()) input = arg;
            else throw std::invalid_argument("unexpected argument " + arg);
        }
        if (input.empty() || out_dir.empty()) {
            usage();
            return 2;
        }
        fs::create_directories(out_dir);

        // One engine (stream) per worker thread, spread over the devices.
        const int n_workers = streams * static_cast<int>(devices.size());
        std::vector<std::unique_ptr<gto_eri_gpu::Engine>> engines;
        for (int w = 0; w < n_workers; ++w) engines.push_back(std::make_unique<gto_eri_gpu::Engine>(devices[static_cast<size_t>(w) % devices.size()]));

        std::ifstream in(input);
        if (!in) throw std::runtime_error("cannot read " + input);
        std::ofstream done(fs::path(out_dir) / "done.jsonl", std::ios::app);
        std::string   line;
        long          index = -1, processed = 0;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            ++index;
            if (index % n_shards != shard) continue;
            if (limit >= 0 && processed >= limit) break;
            Cluster   c    = parse_cluster(line);
            const fs::path bin = fs::path(out_dir) / (c.id + ".bin");
            if (fs::exists(bin)) continue;
            ++processed;
            const auto start = std::chrono::steady_clock::now();

            std::vector<Task> tasks = cluster_tasks(c, min_centres);
            std::vector<size_t> by_cost(tasks.size());
            std::iota(by_cost.begin(), by_cost.end(), size_t{0});
            std::stable_sort(by_cost.begin(), by_cost.end(), [&](size_t x, size_t y) { return tasks[x].cost > tasks[y].cost; });
            std::vector<std::vector<Record>> per_task(tasks.size());
            std::atomic<size_t>              next{0};
            std::atomic<long long>           quartets{0}, not_converged{0};
            std::mutex                       err_mu;
            std::string                      error;
            auto work = [&](int w) {
                for (;;) {
                    const size_t n = next.fetch_add(1);
                    if (n >= by_cost.size()) return;
                    const Task& t = tasks[by_cost[n]];
                    try {
                        const auto r = engines[static_cast<size_t>(w)]->compute(
                            {c.shells[t.s[0]].shell, c.shells[t.s[1]].shell, c.shells[t.s[2]].shell, c.shells[t.s[3]].shell}, opt);
                        for (const auto& lv : r.levels) quartets += lv.quartets;
                        if (!r.converged) ++not_converged;
                        extract(c, t, r, per_task[by_cost[n]]);
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> g(err_mu);
                        error = e.what();
                        next  = by_cost.size();
                    }
                }
            };
            std::vector<std::thread> pool;
            for (int w = 0; w < n_workers; ++w) pool.emplace_back(work, w);
            for (auto& th : pool) th.join();
            if (!error.empty()) throw std::runtime_error("cluster " + c.id + ": " + error);

            std::vector<Record> recs;
            for (auto& v : per_task) recs.insert(recs.end(), v.begin(), v.end());
            std::sort(recs.begin(), recs.end(), [](const Record& a, const Record& b) { return a.slot < b.slot; });
            const fs::path tmp = bin.string() + ".tmp";
            {
                std::ofstream f(tmp, std::ios::binary);
                const char    magic[8] = {'G', 'T', 'O', 'G', 'P', 'U', '1', '\0'};
                f.write(magic, 8);
                const std::uint64_t n = recs.size();
                f.write(reinterpret_cast<const char*>(&n), sizeof n);
                write_array(f, recs, &Record::slot);
                write_array(f, recs, &Record::value);
                write_array(f, recs, &Record::error);
                write_array(f, recs, &Record::level);
                write_array(f, recs, &Record::converged);
                if (!f) throw std::runtime_error("write failed: " + tmp.string());
            }
            fs::rename(tmp, bin);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            done << "{\"cluster_id\": \"" << c.id << "\", \"integrals\": " << recs.size() << ", \"shell_quartets\": " << tasks.size()
                 << ", \"not_converged_shell_quartets\": " << not_converged.load() << ", \"primitive_quartets\": " << quartets.load()
                 << ", \"seconds\": " << num(seconds) << "}\n";
            done.flush();
            std::fprintf(stderr, "gto-eri-gpu: %s  %zu integrals  %zu shell quartets  %.1f s  (%.0f/s)\n", c.id.c_str(), recs.size(),
                         tasks.size(), seconds, recs.size() / std::max(seconds, 1e-9));
        }
        return 0;
    }

    // ---- blocks ---------------------------------------------------------------------------------

    std::string read_text(const std::string& path) {
        std::stringstream buffer;
        if (path == "-") buffer << std::cin.rdbuf();
        else {
            std::ifstream f(path);
            if (!f) throw std::runtime_error("cannot read " + path);
            buffer << f.rdbuf();
        }
        return buffer.str();
    }

    int run_blocks(int argc, char** argv, const gto_eri_gpu::Options& opt, int i0) {
        std::string plan_path, quartets_path, output;
        int         streams = 4, device = 0;
        for (int i = i0; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
                return argv[++i];
            };
            if (arg == "-o") output = value();
            else if (arg == "--streams") streams = std::max(1, std::stoi(value()));
            else if (arg == "--device") device = std::stoi(value());
            else if (plan_path.empty()) plan_path = arg;
            else if (quartets_path.empty()) quartets_path = arg;
            else throw std::invalid_argument("unexpected argument " + arg);
        }
        if (plan_path.empty() || quartets_path.empty()) {
            usage();
            return 2;
        }
        const Cluster c = parse_cluster(read_text(plan_path));
        const int     ns = static_cast<int>(c.shells.size());
        std::vector<int> shell_of; // orbital index -> shell
        for (int s = 0; s < ns; ++s)
            for (int m = 0; m < 2 * c.shells[s].shell.l + 1; ++m) shell_of.push_back(s);

        const json::Value doc = json::parse(read_text(quartets_path));
        std::vector<std::array<int, 4>> quartets;
        std::set<std::array<int, 4>>    seen;
        auto add = [&](std::array<int, 4> q) {
            if (seen.insert(q).second) quartets.push_back(q);
        };
        auto four = [](const json::Value& v) {
            const auto& a = v.array();
            if (a.size() != 4) throw std::invalid_argument("a quartet has 4 indices");
            return std::array<int, 4>{as_int(a[0]), as_int(a[1]), as_int(a[2]), as_int(a[3])};
        };
        if (doc.contains("shell_quartets"))
            for (const auto& q : doc.at("shell_quartets").array()) {
                const auto s = four(q);
                for (int x : s)
                    if (x < 0 || x >= ns) throw std::invalid_argument("shell index out of range");
                add(s);
            }
        if (doc.contains("orbital_quartets"))
            for (const auto& q : doc.at("orbital_quartets").array()) {
                const auto o = four(q);
                std::array<int, 4> s{};
                for (size_t k = 0; k < 4; ++k) {
                    if (o[k] < 0 || o[k] >= static_cast<int>(shell_of.size())) throw std::invalid_argument("orbital index out of range");
                    s[k] = shell_of[static_cast<size_t>(o[k])];
                }
                add(s);
            }
        if (quartets.empty()) throw std::invalid_argument("no shell_quartets or orbital_quartets given");

        std::vector<std::unique_ptr<gto_eri_gpu::Engine>> engines;
        for (int w = 0; w < streams; ++w) engines.push_back(std::make_unique<gto_eri_gpu::Engine>(device));
        std::vector<gto_eri_gpu::ShellQuartetResult> results(quartets.size());
        std::vector<double>                          seconds(quartets.size());
        std::atomic<size_t>                          next{0}, done{0};
        std::mutex                                   err_mu;
        std::string                                  error;
        auto work = [&](int w) {
            for (;;) {
                const size_t n = next.fetch_add(1);
                if (n >= quartets.size()) return;
                const auto& q = quartets[n];
                try {
                    const auto t0 = std::chrono::steady_clock::now();
                    results[n] = engines[static_cast<size_t>(w)]->compute(
                        {c.shells[q[0]].shell, c.shells[q[1]].shell, c.shells[q[2]].shell, c.shells[q[3]].shell}, opt);
                    seconds[n] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    const size_t d = ++done;
                    std::fprintf(stderr, "progress: %zu/%zu blocks\n", d, quartets.size());
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> g(err_mu);
                    error = e.what();
                    next  = quartets.size();
                }
            }
        };
        std::vector<std::thread> pool;
        for (int w = 0; w < streams; ++w) pool.emplace_back(work, w);
        for (auto& th : pool) th.join();
        if (!error.empty()) throw std::runtime_error(error);

        std::ostringstream out;
        out << "{\n  \"method\": \"gto-eri-gpu\",\n  \"options\": {\"rel_tol\": " << num(opt.rel_tol) << ", \"abs_tol\": " << num(opt.abs_tol)
            << ", \"confirm\": " << opt.confirm << ", \"omega\": " << num(opt.omega)
            << ", \"screen_tol\": " << num(opt.screen_tol) << "},\n  \"blocks\": [";
        int not_converged = 0;
        for (size_t n = 0; n < quartets.size(); ++n) {
            const auto& q = quartets[n];
            const auto& r = results[n];
            if (!r.converged) ++not_converged;
            out << (n ? "," : "") << "\n    {\"shells\": [" << q[0] << ", " << q[1] << ", " << q[2] << ", " << q[3] << "], \"first_orbitals\": ["
                << c.shells[q[0]].first << ", " << c.shells[q[1]].first << ", " << c.shells[q[2]].first << ", " << c.shells[q[3]].first
                << "], \"l\": [" << c.shells[q[0]].shell.l << ", " << c.shells[q[1]].shell.l << ", " << c.shells[q[2]].shell.l << ", "
                << c.shells[q[3]].shell.l << "], \"level\": " << r.level << ", \"converged\": " << (r.converged ? "true" : "false")
                << ", \"seconds\": " << num(seconds[n]) << ",\n     \"values\": [";
            for (size_t k = 0; k < r.value.size(); ++k) out << (k ? ", " : "") << num(r.value[k]);
            out << "],\n     \"errors\": [";
            for (size_t k = 0; k < r.estimated_error.size(); ++k) out << (k ? ", " : "") << num(r.estimated_error[k]);
            out << "]}";
        }
        out << "\n  ],\n  \"not_converged\": " << not_converged << "\n}\n";
        if (output.empty()) std::cout << out.str();
        else {
            const fs::path tmp = output + ".tmp";
            {
                std::ofstream f(tmp);
                f << out.str();
                if (!f) throw std::runtime_error("write failed: " + tmp.string());
            }
            fs::rename(tmp, output);
        }
        return not_converged ? 3 : 0;
    }

    // ---- request ----------------------------------------------------------------

    int run_request(const std::string& input, const gto_eri_gpu::Options& opt) {
        std::stringstream buffer;
        if (input == "-") buffer << std::cin.rdbuf();
        else {
            std::ifstream f(input);
            if (!f) throw std::runtime_error("cannot read " + input);
            buffer << f.rdbuf();
        }
        const json::Value  doc       = json::parse(buffer.str());
        const json::Value* integrals = doc.is_object() ? &doc.at("integrals") : &doc;
        gto_eri_gpu::Engine engine(0);
        std::ostringstream out;
        out << "{\n  \"method\": \"gto-expansion-gpu\",\n  \"results\": [";
        int n_failed = 0;
        const auto& items = integrals->array();
        for (size_t index = 0; index < items.size(); ++index) {
            const auto& item  = items[index];
            const auto  start = std::chrono::steady_clock::now();
            out << (index ? "," : "") << "\n    {\"index\": " << index;
            try {
                std::array<Shell, 4> sh;
                std::array<int, 4>   m{};
                for (size_t f = 0; f < 4; ++f) {
                    const auto& fn = item.at("functions").array().at(f);
                    sh[f].n        = as_int(fn.at("n"));
                    sh[f].l        = as_int(fn.at("l"));
                    m[f]           = as_int(fn.at("m"));
                    sh[f].zeta     = as_double(fn.at("zeta"));
                    for (size_t d = 0; d < 3; ++d) sh[f].center[d] = as_double(fn.at("center").array().at(d));
                    if (std::abs(m[f]) > sh[f].l) throw std::invalid_argument("m must satisfy |m| <= l");
                }
                const auto r = engine.compute(sh, opt);
                const size_t idx = ((static_cast<size_t>(m[0] + sh[0].l) * (2 * sh[1].l + 1) + (m[1] + sh[1].l)) * (2 * sh[2].l + 1) +
                                    (m[2] + sh[2].l)) * (2 * sh[3].l + 1) + (m[3] + sh[3].l);
                if (!r.converged) ++n_failed;
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                out << ", \"status\": \"" << (r.converged ? "ok" : "not_converged") << "\", \"value\": " << num(r.value[idx])
                    << ", \"estimated_error\": " << num(r.estimated_error[idx]) << ", \"level\": " << r.level
                    << ", \"seconds\": " << num(seconds) << ", \"error\": null}";
            } catch (const std::exception& e) {
                ++n_failed;
                out << ", \"status\": \"failed\", \"value\": null, \"error\": \"" << e.what() << "\"}";
            }
        }
        out << "\n  ],\n  \"n_failed\": " << n_failed << "\n}\n";
        std::cout << out.str();
        return n_failed ? 3 : 0;
    }

    // ---- bench --------------------------------------------------------------------------------

    int run_bench(int argc, char** argv, gto_eri_gpu::Options opt, int i0) {
        std::vector<std::array<int, 4>> classes;
        double                          zeta = 1.5;
        int                             device = 0;
        for (int i = i0; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
                return argv[++i];
            };
            if (arg == "--l") {
                std::array<int, 4> ls{};
                std::stringstream  ss(value());
                std::string        tok;
                for (size_t k = 0; k < 4 && std::getline(ss, tok, ','); ++k) ls[k] = std::stoi(tok);
                classes.push_back(ls);
            } else if (arg == "--zeta") zeta = std::stod(value());
            else if (arg == "--device") device = std::stoi(value());
            else throw std::invalid_argument("unexpected argument " + arg);
        }
        if (classes.empty()) classes = {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {3, 2, 1, 0}, {3, 3, 0, 0}, {2, 2, 3, 3}};
        gto_eri_gpu::Engine engine(device);
        const std::array<std::array<double, 3>, 4> C{{{0, 0, 0}, {2.6, 0, 0}, {1.0, 2.2, 0.3}, {-0.8, 0.9, 2.1}}};
        std::printf("%-10s %8s %6s %10s %12s %10s %12s\n", "l", "ints", "level", "seconds", "prim quart", "ints/s", "quartets/s");
        for (const auto& ls : classes) {
            std::array<Shell, 4> sh;
            for (size_t k = 0; k < 4; ++k) sh[k] = Shell{ls[k] + 1, ls[k], zeta, C[k]};
            (void)engine.compute(sh, opt); // warm-up
            const auto t0 = std::chrono::steady_clock::now();
            const auto r  = engine.compute(sh, opt);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            long long    q = 0;
            for (const auto& lv : r.levels) q += lv.quartets;
            std::printf("%d,%d,%d,%d    %8zu %6d %10.4f %12lld %10.0f %12.3g\n", ls[0], ls[1], ls[2], ls[3], r.value.size(), r.level, s, q,
                        r.value.size() / s, q / s);
            for (const auto& lv : r.levels)
                std::printf("      h=%.2f g=%d q=%lld %.4fs\n", lv.h, lv.gaussians[0], static_cast<long long>(lv.quartets), lv.seconds);
        }
        return 0;
    }

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string mode = argv[1];
    gto_eri_gpu::Options opt;
    // Strip the shared options, leave the rest for the mode.
    std::vector<char*> rest{argv[0], argv[1]};
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--rel-tol") opt.rel_tol = std::atof(next());
        else if (arg == "--abs-tol") opt.abs_tol = std::atof(next());
        else if (arg == "--omega") {
            opt.omega = std::atof(next());
            if (!(opt.omega >= 0.0) || !std::isfinite(opt.omega)) throw std::invalid_argument("--omega must be >= 0");
        } else if (arg == "--screen-tol") opt.screen_tol = std::atof(next());
        else if (arg == "--start-level") opt.start_level = std::atoi(next());
        else if (arg == "--max-level") opt.max_level = std::atoi(next());
        else if (arg == "--confirm") opt.confirm = std::atoi(next());
        else if (arg == "--r-bytes") opt.r_bytes = std::atoi(next());
        else rest.push_back(argv[i]);
    }
    const int rc = static_cast<int>(rest.size());
    try {
        if (mode == "clusters") return run_clusters(rc, rest.data(), opt, 2);
        if (mode == "request") {
            if (rc < 3) {
                usage();
                return 2;
            }
            return run_request(rest[2], opt);
        }
        if (mode == "bench") return run_bench(rc, rest.data(), opt, 2);
        if (mode == "blocks") return run_blocks(rc, rest.data(), opt, 2);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gto-eri-gpu: %s\n", e.what());
        return 1;
    }
    usage();
    return 2;
}
