// In-process tail-only model tail: C++/CUDA port of certified_sto_tail's tail-only path.
// Python references: gpu/poly.py (run_gpu certify=False, _all_subjobs_batched, batched_rotations,
// rotate_bond_batched, Couplings, contract_values), gpu/spectra_host.py (scalar_table,
// build_spectra values_only, _host_setup_loop, parallel drop), planning.choose_fixed,
// selection_B, convention.bond_rotation / rotation_matrices, fast.py (packed output).
// Kernels: the same sources (spectra.cu, polyatomic.cu, harm.cu), round-to-nearest build.
#define FLOAT_ONLY 1
#include "interval.cuh"
#include "spectra.cu"
#include "polyatomic.cu"
#include "harm.cu"

#include "tail_model.hpp"

#include <cstdint>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <cstring>
#include <cublas_v2.h>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace ft_tail {
namespace {

#define TAIL_CUDA(x)                                                                                            \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("tail: CUDA ") + cudaGetErrorString(e_) + \
                                                        " at " + __FILE__ + ":" + std::to_string(__LINE__));    \
    } while (0)
#define TAIL_BLAS(x)                                                                                          \
    do {                                                                                                      \
        if ((x) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("tail: cuBLAS failure at line " +          \
                                                                   std::to_string(__LINE__));                 \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr double PI_D = 3.141592653589793;

// ---- device buffers (stream-ordered allocator: pooled, cheap to allocate per job) ------------
// The tail's own memory pool (never trimmed during a run): allocations neither synchronise the
// device nor return memory to the driver between batches, so they cannot stall a GPU program
// running beside the tail. Trimmed to zero at the end of each run.
inline cudaMemPool_t tail_pool() {
    static cudaMemPool_t pool = [] {
        int dev = 0;
        TAIL_CUDA(cudaGetDevice(&dev));
        cudaMemPoolProps props{};
        props.allocType     = cudaMemAllocationTypePinned;
        props.handleTypes   = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id   = dev;
        cudaMemPool_t p = nullptr;
        TAIL_CUDA(cudaMemPoolCreate(&p, &props));
        unsigned long long keep = ~0ULL;
        TAIL_CUDA(cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &keep));
        return p;
    }();
    return pool;
}
// Thrust temporary storage from the same pool (thrust's default allocator is cudaMalloc/cudaFree,
// and cudaFree waits for the whole device).
struct PoolAlloc {
    using value_type = char;
    cudaStream_t s;
    char* allocate(std::ptrdiff_t n) {
        void* p = nullptr;
        TAIL_CUDA(cudaMallocFromPoolAsync(&p, (size_t)n, tail_pool(), s));
        return static_cast<char*>(p);
    }
    void deallocate(char* p, size_t) { cudaFreeAsync(p, s); }
};
template <typename T>
struct DBuf {
    T*           p = nullptr;
    size_t       n = 0;
    cudaStream_t s = nullptr;
    DBuf() = default;
    DBuf(size_t n_, cudaStream_t s_, bool zero = false) : n(n_), s(s_) {
        if (n) {
            TAIL_CUDA(cudaMallocFromPoolAsync((void**)&p, n * sizeof(T), tail_pool(), s));
            if (zero) TAIL_CUDA(cudaMemsetAsync(p, 0, n * sizeof(T), s));
        }
    }
    DBuf(const std::vector<T>& h, cudaStream_t s_) : DBuf(h.size(), s_) {
        if (n) TAIL_CUDA(cudaMemcpyAsync(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice, s));
    }
    DBuf(DBuf&& o) noexcept : p(o.p), n(o.n), s(o.s) { o.p = nullptr; o.n = 0; }
    DBuf& operator=(DBuf&& o) noexcept {
        release();
        p = o.p; n = o.n; s = o.s; o.p = nullptr; o.n = 0;
        return *this;
    }
    DBuf(const DBuf&)            = delete;
    DBuf& operator=(const DBuf&) = delete;
    ~DBuf() { release(); }
    void release() {
        if (p) cudaFreeAsync(p, s);
        p = nullptr; n = 0;
    }
    std::vector<T> host() const {
        std::vector<T> h(n);
        if (n) {
            TAIL_CUDA(cudaMemcpyAsync(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s));
            TAIL_CUDA(cudaStreamSynchronize(s));
        }
        return h;
    }
    thrust::device_ptr<T> begin() const { return thrust::device_pointer_cast(p); }
    thrust::device_ptr<T> end() const { return thrust::device_pointer_cast(p + n); }
};

// FT_TAIL_KPROF=1: every kernel / GEMM timed with CUDA events (synchronising: profiling only),
// summed by name and printed at the end of a run.
struct KProfData { std::map<std::string, std::pair<double, long long>> t; bool on = false, init = false; std::mutex m; };
inline KProfData& kprof() { static KProfData d; if (!d.init) { d.init = true; d.on = std::getenv("FT_TAIL_KPROF") != nullptr; } return d; }
struct KProf {
    const char* name; cudaStream_t s; cudaEvent_t a = nullptr, b = nullptr;
    KProf(const char* n, cudaStream_t st) : name(n), s(st) {
        if (!kprof().on) return;
        cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a, s);
    }
    ~KProf() {
        if (!a) return;
        cudaEventRecord(b, s); cudaEventSynchronize(b);
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        auto& d = kprof(); std::lock_guard<std::mutex> g(d.m);
        auto& e = d.t[name]; e.first += ms; e.second += 1;
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
};
inline void kprof_report() {
    auto& d = kprof();
    if (!d.on) return;
    std::vector<std::pair<double, std::string>> v;
    for (auto& [k, x] : d.t) v.push_back({x.first, k});
    std::sort(v.rbegin(), v.rend());
    for (auto& [ms, k] : v) std::fprintf(stderr, "  kprof %-28s %9.2f ms  x%lld\n", k.c_str(), ms, d.t[k].second);
}

template <typename K, typename... A>
void launch_impl(const char* name, K kernel, long long n, cudaStream_t s, A... args) {
    if (n <= 0) return;
    long long blocks = std::min<long long>((n + 127) / 128, 1 << 20);
    KProf kp(name, s);
    kernel<<<(unsigned)blocks, 128, 0, s>>>(n, args...);
    TAIL_CUDA(cudaGetLastError());
}
#define launch(k, ...) launch_impl(#k, k, __VA_ARGS__)

// ---- tables (flat binary, export_tables.py to_bin) --------------------------------------------
struct TableFile {
    // The file is memory-mapped; each entry is a view into it, copied once into its final vector.
    struct Entry { int kind; const char* data; size_t bytes; size_t count; };
    std::map<std::string, Entry> e;
    void*  map_  = nullptr;
    size_t size_ = 0;
    explicit TableFile(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("tail: cannot open the tables file " + path);
        struct stat sb;
        if (::fstat(fd, &sb) != 0) { ::close(fd); throw std::runtime_error("tail: cannot stat the tables file " + path); }
        size_ = (size_t)sb.st_size;
        map_ = size_ ? ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
        ::close(fd);
        if (size_ && map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("tail: cannot map the tables file " + path); }
        const char* b = (const char*)map_;
        size_t pos = 0;
        auto need = [&](size_t n) { if (pos + n > size_) throw std::runtime_error("tail: truncated tables file"); };
        need(8);
        if (std::string(b, 8) != "QETAILT1") throw std::runtime_error("tail: not a tail tables file: " + path);
        pos = 8;
        while (pos < size_) {
            uint16_t nl; need(2); std::memcpy(&nl, b + pos, 2); pos += 2;
            need(nl); std::string name(b + pos, nl); pos += nl;
            uint8_t kind; need(1); std::memcpy(&kind, b + pos, 1); pos += 1;
            uint64_t count; need(8); std::memcpy(&count, b + pos, 8); pos += 8;
            size_t isz = (kind == 0) ? 4 : 8;
            need(count * isz);
            e[name] = Entry{kind, b + pos, count * isz, count};
            pos += count * isz;
        }
    }
    ~TableFile() { if (map_) ::munmap(map_, size_); }
    TableFile(const TableFile&)            = delete;
    TableFile& operator=(const TableFile&) = delete;
    const Entry& get(const std::string& n) const {
        auto it = e.find(n);
        if (it == e.end()) throw std::runtime_error("tail: tables file lacks " + n);
        return it->second;
    }
    template <typename T> std::vector<T> vec(const std::string& n, int kind) const {
        const Entry& en = get(n);
        if (en.kind != kind) throw std::runtime_error("tail: tables entry " + n + " has the wrong type");
        const T* p = reinterpret_cast<const T*>(en.data);  // (the file's offsets keep 4/8-byte entries unaligned
        std::vector<T> v;                                  //  in general: copy bytewise into the vector)
        v.resize(en.count);
        if (en.count) std::memcpy(v.data(), p, en.bytes);
        return v;
    }
    int ival(const std::string& n) const { return (int)vec<long long>(n, 3).at(0); }
    double dval(const std::string& n) const { return vec<double>(n, 4).at(0); }
};

// pure-host helpers ---------------------------------------------------------------------------
// Y^ref_lm at one direction for l <= LM (same recurrences as k_refharm / ref_harmonics_all).
void ref_harmonics(int LM, double x, double y, double z, std::vector<double>& out /* (LM+1)^2, row l*l+l+m */) {
    out.assign((size_t)(LM + 1) * (LM + 1), 0.0);
    double ct = std::clamp(z, -1.0, 1.0), st = std::sqrt(std::max(0.0, 1.0 - ct * ct)), phi = std::atan2(y, x);
    std::vector<double> P((size_t)(LM + 1) * (LM + 1));
    int S = LM + 1;
    P[0] = 1.0 / std::sqrt(4.0 * PI_D);
    for (int m = 1; m <= LM; ++m) P[m * S + m] = -std::sqrt((2.0 * m + 1.0) / (2.0 * m)) * st * P[(m - 1) * S + m - 1];
    for (int m = 0; m < LM; ++m) P[(m + 1) * S + m] = std::sqrt(2.0 * m + 3.0) * ct * P[m * S + m];
    for (int m = 0; m <= LM; ++m)
        for (int l = m + 2; l <= LM; ++l) {
            double a = std::sqrt((4.0 * l * l - 1.0) / ((double)l * l - (double)m * m));
            double b = std::sqrt((((double)l - 1) * (l - 1) - (double)m * m) / (4.0 * ((double)l - 1) * (l - 1) - 1.0));
            P[l * S + m] = a * (ct * P[(l - 1) * S + m] - b * P[(l - 2) * S + m]);
        }
    for (int l = 0; l <= LM; ++l) {
        size_t base = (size_t)l * l + l;
        out[base] = P[l * S];
        for (int m = 1; m <= l; ++m) {
            out[base + m] = std::sqrt(2.0) * P[l * S + m] * std::cos(m * phi);
            out[base - m] = std::sqrt(2.0) * P[l * S + m] * std::sin(m * phi);
        }
    }
}

// Gauss-Legendre nodes/weights on [-1, 1] (Newton on P_n, as numpy.leggauss to ~1 ulp).
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(n); w.resize(n);
    for (int i = 0; i < n; ++i) {
        double z = std::cos(PI_D * (i + 0.75) / (n + 0.5));
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = z;
            for (int k = 2; k <= n; ++k) { double p2 = ((2.0 * k - 1) * z * p1 - (k - 1.0) * p0) / k; p0 = p1; p1 = p2; }
            double pn = n == 1 ? z : p1, pm = n == 1 ? 1.0 : p0;
            double dp = n * (z * pn - pm) / (z * z - 1.0);
            double dz = pn / dp;
            z -= dz;
            if (std::fabs(dz) < 1e-16) break;
        }
        double p0 = 1.0, p1 = z;
        for (int k = 2; k <= n; ++k) { double p2 = ((2.0 * k - 1) * z * p1 - (k - 1.0) * p0) / k; p0 = p1; p1 = p2; }
        double pn = n == 1 ? z : p1, pm = n == 1 ? 1.0 : p0;
        double dp = n * (z * pn - pm) / (z * z - 1.0);
        x[n - 1 - i] = z;  // ascending, as numpy
        w[n - 1 - i] = 2.0 / ((1.0 - z * z) * dp * dp);
    }
}

// convention._sphere_rule(l): exact for polynomials of degree 2l on the sphere.
void sphere_rule(int l, std::vector<std::array<double, 3>>& dirs, std::vector<double>& wts) {
    int nt = l + 2, nphi = 2 * l + 2;
    std::vector<double> x, w;
    gauss_legendre(nt, x, w);
    dirs.clear(); wts.clear();
    for (int i = 0; i < nt; ++i) {
        double st = std::sqrt(1.0 - x[i] * x[i]);
        for (int j = 0; j < nphi; ++j) {
            double phi = 2.0 * PI_D * j / nphi;
            dirs.push_back({st * std::cos(phi), st * std::sin(phi), x[i]});
            wts.push_back(w[i] * (2.0 * PI_D / nphi));
        }
    }
}

using Mat3 = std::array<std::array<double, 3>, 3>;
bool is_identity(const Mat3& Q) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (Q[i][j] != (i == j ? 1.0 : 0.0)) return false;
    return true;
}
// convention.bond_rotation: proper Q with Q axis_hat = +z, exact identity when axis is +z.
Mat3 bond_rotation(double ax, double ay, double az) {
    double nrm = std::sqrt(ax * ax + ay * ay + az * az);
    double u[3] = {ax / nrm, ay / nrm, az / nrm};
    Mat3 Q{};
    if (u[0] == 0.0 && u[1] == 0.0) {
        Q = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
        if (u[2] < 0) Q = {{{1, 0, 0}, {0, -1, 0}, {0, 0, -1}}};
        return Q;
    }
    double v[3] = {u[1], -u[0], 0.0};  // u x z
    double s = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    double c = u[2];
    double vx[3][3] = {{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}};
    double f = (1 - c) / (s * s);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double vv = 0;
            for (int k = 0; k < 3; ++k) vv += vx[i][k] * vx[k][j];
            Q[i][j] = (i == j ? 1.0 : 0.0) + vx[i][j] + vv * f;
        }
    return Q;
}

// convention.rotation_matrices: D[l][m+l][mu+l] (pipeline row m, reference column mu), l <= lmax.
struct OrbRot {
    std::vector<std::vector<double>> D;  // per l, (2l+1)^2 row-major
    double                           radius = 0.0;
};
OrbRot rotation_matrices(const Mat3& Q, int lmax) {
    OrbRot r;
    bool ident = is_identity(Q);
    r.radius = ident ? 0.0 : 1e-13;  // ROTATION_RADIUS
    for (int l = 0; l <= lmax; ++l) {
        int W = 2 * l + 1;
        std::vector<double> D((size_t)W * W, 0.0);
        if (ident) {
            for (int m = -l; m <= l; ++m) D[(m + l) * W + m + l] = (std::abs(m) % 2) ? -1.0 : 1.0;
        } else {
            std::vector<std::array<double, 3>> dirs;
            std::vector<double>                w;
            sphere_rule(l, dirs, w);
            std::vector<double> yl, yr;
            for (size_t p = 0; p < dirs.size(); ++p) {
                const auto& d = dirs[p];
                double lab[3];  // rows of dirs @ Q  (= Q^T u)
                for (int j = 0; j < 3; ++j) lab[j] = d[0] * Q[0][j] + d[1] * Q[1][j] + d[2] * Q[2][j];
                ref_harmonics(l, lab[0], lab[1], lab[2], yl);
                ref_harmonics(l, d[0], d[1], d[2], yr);
                for (int m = -l; m <= l; ++m) {
                    double pm = ((std::abs(m) % 2) ? -1.0 : 1.0) * yl[(size_t)l * l + l + m];  // pipe = sign * ref
                    for (int mu = -l; mu <= l; ++mu) D[(m + l) * W + mu + l] += pm * w[p] * yr[(size_t)l * l + l + mu];
                }
            }
        }
        r.D.push_back(std::move(D));
    }
    return r;
}

// cheap analytic tail norm of an orbital pair (positive_derivative_certificate.cheap_true_tail_norm),
// round-to-nearest: only steers the zero-model choice.
double sup_upper(int n, int l, double zeta) {
    double b = zeta, v = 2 * b;
    for (int k = 1; k <= 2 * n; ++k) v = v * (2 * b) / k;
    double c = std::sqrt(v) * std::sqrt((2.0 * l + 1) / (4 * PI_D));
    int    d = n - 1;
    if (d == 0) return c;
    return c * std::pow(d / b, d) * std::exp(-(double)d);
}
double cheap_B(int na_, int la, double za, int nb_, int lb, double zb, double K) {
    return std::sqrt(4 * PI_D) * std::min(sup_upper(na_, la, za), sup_upper(nb_, lb, zb)) / K;
}
// The series' centre shift c for a job (0: the series about k = infinity, the unshifted code path):
// shift when 2 zeta_max / K > 0.8, to the SMALLEST c with sqrt(c^2 + alpha_max^2) / (K + c) <= r
// (FT_TAIL_SHIFT_RATIO, default 0.75), or c = alpha^2 / K when r cannot be reached. Smallest, not the
// tightest component's best centre: a light component's ratio is ~ c / (K + c), and most are light
// (c = alpha^2 / K gave 1.8x the keys on thiophene). Same rule as gpu/poly.py series_shift.
double series_shift(double K, double alpha_max) {
    if (const char* f = std::getenv("FT_TAIL_SHIFT")) return std::stod(f);
    if (alpha_max <= 0.8 * K) return 0.0;
    double r = 0.75;
    if (const char* f = std::getenv("FT_TAIL_SHIFT_RATIO")) r = std::stod(f);
    const double A = 1 - r * r, B = -2 * r * r * K, C = alpha_max * alpha_max - r * r * K * K;
    const double disc = B * B - 4 * A * C;
    if (disc < 0) return alpha_max * alpha_max / K;
    return std::max(0.0, (-B - std::sqrt(disc)) / (2 * A));
}

double core_tail_norm_upper(double zeta, double K) {
    double al = 2 * zeta, a = K, total = 0;
    for (int i = 0; i < 4; ++i) {
        double b = a * 1.5, c = (a + b) / 2;
        double A = al * al + 2 * c * a - c * c, B = al * al + 2 * c * b - c * c;
        total += (b - a) * (A * A + A * B + B * B) / (3 * A * A * A * B * B * B);
        a = b;
    }
    total += 1.0 / (6 * a * std::pow(al * al + a * a, 3));
    return std::sqrt((2 / PI_D) * std::pow(al, 8) * total);
}

// ---- small device kernels of the port ---------------------------------------------------------
// k_scalar (spectra.cu) for rows j <= jcap only, from a repacked coefficient table [h][j][L/2][k][2]
// with j, k <= jcap (J1c = jcap + 1, LHc = jcap / 2 + 1): the same arithmetic for those rows, zeros
// above (k_model reads only j <= D, the Taylor degree, so the tail needs jcap = D, not JMAX).
__global__ void kk_scalar_cap(long long n_items, int NE, const double* zeta, const int* hh, const double* Rv,
                              const int* ej, const int* eL, const double* ct, int J1c, int LHc, int jcap,
                              double* S_lo, double* S_hi, double* S_mid, int* flag) {
  ITEMS(g, n_items) {
    int b = (int)(g / NE), e = (int)(g % NE);
    int j = ej[e], L = eL[e], h = hh[b];
    if (j > jcap) { S_lo[g] = 0.0; S_hi[g] = 0.0; S_mid[g] = 0.0; flag[g] = 0; continue; }
    Iv beta = mul(inp(zeta[b]), inp(Rv[b]));
    Iv exb;
    if (exp_neg_tight(beta.lo, beta.hi, &exb)) { flag[g] = 1; continue; }
    const double* row = ct + ((((long long)h * J1c + j) * LHc + L / 2) * J1c) * 2;
    Iv p = ex(0.0);
    for (int k = j; k >= 0; --k) p = add(mul(p, beta), iv(row[2 * k], row[2 * k + 1]));
    Iv box = mul(p, exb);
    if (!isfinite(box.lo) || !isfinite(box.hi)) flag[g] = 2;
    S_lo[g] = box.lo; S_hi[g] = box.hi; S_mid[g] = midp(box);
  }
}

// Batched over distances: k_moment / k_kboxes / k_couple (spectra.cu) with an extra distance index
// (generated from their bodies: the same arithmetic per item, so bit-identical tables). The tail
// builds every distance's coupling tables in three launches, before it waits for the host program.
__global__ void kk_moment_b(long long n_items, int nm, int n_first, const double* xs, double tol, int max_order,
                            double* m_all, int* flag_all) {
  ITEMS(g, n_items) {
    long long di = g / nm, i = g % nm;
    double x = xs[di];
    double* m_out = m_all + di * 4 * nm;
    int* flag = flag_all + di * nm;
    int n = n_first + (int)i;
    flag[i] = 0;
    Cv z = cv(ex(0.0), ex(x));
    Cv r = cv(ex((double)-n), ex(x));
    Iv prod = ex(1.0);
    double err = INF_D; int order = 0;
    for (int j = 1; j <= max_order; ++j) {
      if (j > 1) {
        Cv rinv; if (crecip(r, &rinv)) { flag[i] = 2; break; }
        Cv t = cv(ex((double)-(n + 2 * (j - 1))), ex(x));  // z - (n + 2(j-1))
        Cv u = cv(muls(rinv.re, (double)((j - 1) * (n + j - 2))), muls(rinv.im, (double)((j - 1) * (n + j - 2))));
        r = cadd(t, cneg(u));
      }
      Iv den = add(sqr(r.re), sqr(r.im));
#if !defined(FLOAT_ONLY)
      if (den.lo <= 0) { flag[i] = 3; break; }
#endif
      Iv pr; divv(muls(prod, (double)(j * (n + j - 1))), den, &pr); prod = pr;
      err = divs(prod, x).hi;
      if (err <= tol) { order = j; break; }
    }
    if (flag[i]) continue;
    if (!order) { flag[i] = 4; continue; }
    Cv gq = cv(ex(0.0), ex(0.0));
    for (int j = order - 1; j >= 0; --j) {
      Cv a = cv(sub(ex((double)-(n + 2 * j)), mul(gq.re, ex((double)((j + 1) * (n + j))))),
                sub(ex(x), mul(gq.im, ex((double)((j + 1) * (n + j))))));
      if (crecip(a, &gq)) { flag[i] = 5; break; }
    }
    if (flag[i]) continue;
    Cv ph; if (phase_box(x, &ph)) { flag[i] = 6; continue; }
    Cv ans = cwiden(cneg(cmul(ph, gq)), err);
    m_out[4 * i] = ans.re.lo; m_out[4 * i + 1] = ans.re.hi;
    m_out[4 * i + 2] = ans.im.lo; m_out[4 * i + 3] = ans.im.hi;
  }
}

__global__ void kk_kboxes_b(long long n_items, long long per, int nm, int nmax, const int* Ls, const long long* bp_ptr,
                            const int* bp_s, const double* bp_ab, const double* mom_all, int n_first,
                            double K, const double* ds, double* kb_lo_all, double* kb_hi_all) {
  ITEMS(gg, n_items) {
    long long di = gg / per, g = gg % per;
    double d = ds[di];
    const double* mom = mom_all + di * 4 * nm;
    double* kb_lo = kb_lo_all + di * per; double* kb_hi = kb_hi_all + di * per;
    int li = (int)(g / (nmax + 1)), n = (int)(g % (nmax + 1));
    int L = Ls[li];
    Iv kk = inp(K), X = mul(kk, inp(d));
    double x = midp(X);
    double dx = nxt_up(dmax(x - X.lo, X.hi - x));
#if defined(FLOAT_ONLY)
    dx = 0;
#endif
    Iv val = ex(0.0);
    if (n >= 2) {
      for (long long t = bp_ptr[L]; t < bp_ptr[L + 1]; ++t) {
        int j = bp_s[t], nn = n + j;
        const double* m = mom + 4 * (nn - n_first);
        double extra = div_up(dx, (double)(nn - 2));
        Iv re = iv(sub_dn(m[0], extra), add_up(m[1], extra));
        Iv im = iv(sub_dn(m[2], extra), add_up(m[3], extra));
        Iv inv; divv(ex(1.0), ivpow(X, j), &inv);
        Iv a = iv(bp_ab[4 * t], bp_ab[4 * t + 1]), b = iv(bp_ab[4 * t + 2], bp_ab[4 * t + 3]);
        if (!(a.lo == 0 && a.hi == 0)) val = add(val, mul(mul(a, inv), im));
        if (!(b.lo == 0 && b.hi == 0)) val = add(val, mul(mul(b, inv), re));
      }
      val = mul(kk, val);
    }
    kb_lo[g] = val.lo; kb_hi[g] = val.hi;
  }
}

__global__ void kk_couple_b(long long n_items, long long per, long long per_kb, int smax, const long long* cptr, const int* cL,
                            const double* cw, const int* csign, const int* kb_row, const double* kb_lo_all,
                            const double* kb_hi_all, int nmax, double* o_mid_all, double* o_rad_all) {
  ITEMS(gg, n_items) {
    long long di = gg / per, g = gg % per;
    const double* kb_lo = kb_lo_all + di * per_kb; const double* kb_hi = kb_hi_all + di * per_kb;
    double* o_mid = o_mid_all + di * per; double* o_rad = o_rad_all + di * per;
    long long c = g / (smax + 1); int s = (int)(g % (smax + 1));
    double mid = 0, rad = 0;
    if (s >= 2) {
      for (long long t = cptr[c]; t < cptr[c + 1]; ++t) {
        Iv w = iv(cw[2 * t], cw[2 * t + 1]);
        if (csign[c] < 0 && (cL[t] & 1)) w = neg(w);
        long long kr = (long long)kb_row[t] * (nmax + 1) + s;
        Iv kb = iv(kb_lo[kr], kb_hi[kr]);
        double wm = midp(w), wr = nxt_up(dmax(w.hi - wm, wm - w.lo));
        double km = midp(kb), krr = nxt_up(dmax(kb.hi - km, km - kb.lo));
        if (kb.lo == 0 && kb.hi == 0) { km = 0; krr = 0; }
        double prod = wm * km;
        double nmid = mid + prod;
        double r = add_up(rad, mul_up(fabs(wm), krr));
        r = add_up(r, mul_up(wr, add_up(fabs(km), krr)));
        r = add_up(r, mul_up(2.220446049250313e-16, add_up(fabs(mid), fabs(prod))));
        r = add_up(r, 4.9406564584124654e-324 * 4);
        mid = nmid; rad = r;
      }
    }
#if defined(FLOAT_ONLY)
    rad = 0;
#endif
    o_mid[g] = mid; o_rad[g] = rad;
  }
}

// all channels of each component: (component, layout channel)
__global__ void kk_ch_expand(long long n_pc, const long long* choff, const long long* lcst, int* ch_pc, int* ch_lc) {
    ITEMS(k, n_pc) {
        for (long long c = choff[k]; c < choff[k + 1]; ++c) { ch_pc[c] = (int)k; ch_lc[c] = (int)(lcst[k] + (c - choff[k])); }
    }
}
// per channel: does any of its model coefficients differ from zero? (+ kept channels per component)
__global__ void kk_ch_any(long long n, const int* ch_pc, const int* ch_lc, const long long* lc_kptr, const long long* lc_key,
                          const long long* pc_off, const double* p_lo, const double* p_hi, int keep_all, unsigned char* flag,
                          int* kept) {
    ITEMS(ch, n) {
        int pc = ch_pc[ch], lc = ch_lc[ch];
        unsigned char f = (unsigned char)keep_all;
        for (long long kk = lc_kptr[lc]; kk < lc_kptr[lc + 1] && !f; ++kk) {
            long long src = pc_off[pc] + lc_key[kk];
            if (p_lo[src] != 0.0 || p_hi[src] != 0.0) f = 1;
        }
        flag[ch] = f;
        if (f) atomicAdd(&kept[pc], 1);
    }
}

__global__ void kk_nonzero_flag(long long n, const double* mid, const double* rad, int* flag) {
    ITEMS(i, n) flag[i] = (mid[i] != 0.0 || rad[i] != 0.0) ? 1 : 0;
}
// per nonzero spectrum term: pair, weight, sort key (pair, weight bits)
__global__ void kk_terms(long long n, const long long* nz, int P1, const int* ch_pc, const long long* pc_pair,
                         const double* o_w, long long* e_pair, double* w) {
    ITEMS(i, n) {
        long long g = nz[i];
        long long pc = ch_pc[g / P1];
        e_pair[i] = pc_pair[pc];
        w[i] = o_w[g];
    }
}
__global__ void kk_drop_keys(long long n, const long long* cand, const long long* e_pair, const double* w,
                             unsigned long long* key) {
    ITEMS(i, n) {
        long long c = cand[i];
        unsigned long long wb = __double_as_longlong(w[c]);
        key[i] = ((unsigned long long)e_pair[c] << 40) | (wb >> 24);
    }
}
__global__ void kk_gather_d(long long n, const long long* idx, const double* src, double* dst) { ITEMS(i, n) dst[i] = src[idx[i]]; }
__global__ void kk_gather_ll(long long n, const long long* idx, const long long* src, long long* dst) { ITEMS(i, n) dst[i] = src[idx[i]]; }
__global__ void kk_mark_drop(long long n, const long long* cand_sorted, const double* segsum, double budget,
                             unsigned char* dropped) {
    ITEMS(i, n) if (segsum[i] <= budget) dropped[cand_sorted[i]] = 1;
}
// kept bond-frame entries: pair, side (z != 0), l, m, n, value
__global__ void kk_emit(long long n, const long long* keep_nz /* positions into nz */, const long long* nz, int P1,
                        const int* ch_pc, const int* ch_lc, const long long* pc_pair, const double* pc_z,
                        const int* lc_l, const int* lc_m, const double* o_mid, const int* pc_basis, long long* e_pair,
                        int* e_side, int* e_l, int* e_m, int* e_n, double* e_mid) {
    ITEMS(i, n) {
        long long k = keep_nz[i], g = nz[k];
        long long ch = g / P1;
        int       pc = ch_pc[ch], lc = ch_lc[ch];
        e_pair[i] = pc_pair[pc];
        e_side[i] = pc_z[pc] != 0.0 ? 1 : 0;
        // mixed series: the power label carries the basis (n + P1 for the shifted basis)
        e_l[i] = lc_l[lc]; e_m[i] = lc_m[lc]; e_n[i] = (int)(g % P1) + (pc_basis ? P1 * pc_basis[pc] : 0);
        e_mid[i] = o_mid[g];
    }
}
// E[j, l, m+LM, mu+LM] = sum_p YA_l[m, p] w_p YB_l[mu, j, p]   (batched_rotations), identity -> exact
__global__ void kk_rotations(long long n_items, int LM, int np_, int nrot, const double* YA, const double* w,
                             const double* YB, const int* ident, double* E) {
    // item = ((j * (LM + 1) + l) * W + m + LM) * W + mu + LM over the full W x W block; entries with
    // |m| > l or |mu| > l are written as zero
    int W = 2 * LM + 1;
    ITEMS(g, n_items) {
        long long t = g;
        int mu = (int)(t % W) - LM; t /= W;
        int m = (int)(t % W) - LM; t /= W;
        int l = (int)(t % (LM + 1)); t /= (LM + 1);
        int j = (int)t;
        double v = 0.0;
        if (abs(m) <= l && abs(mu) <= l) {
            if (ident[j]) {
                v = (m == mu) ? 1.0 : 0.0;
            } else {
                long long ra = ((long long)l * l + l + m) * np_, rb = ((long long)l * l + l + mu) * ((long long)nrot * np_) + (long long)j * np_;
                for (int p = 0; p < np_; ++p) v += YA[ra + p] * w[p] * YB[rb + p];
            }
        }
        E[g] = v;
    }
}
// rotate bond-frame groups: Y[g, m] = sum_{e in g} E[ri_g, l_g, m, mu_e] x_e (deterministic order)
__global__ void kk_rotate_groups(long long n_items, int LMR, const long long* seg, const int* g_l, const int* g_rot,
                                 const int* e_mu, const double* e_x, const double* E, double* Y) {
    int W = 2 * LMR + 1;
    ITEMS(t, n_items) {
        long long g = t / W;
        int       m = (int)(t % W) - LMR;
        int       l = g_l[g];
        double    v = 0.0;
        if (abs(m) <= l) {
            const double* Eg = E + (((long long)g_rot[g] * (LMR + 1) + l) * W + m + LMR) * W + LMR;
            for (long long e = seg[g]; e < seg[g + 1]; ++e) v += Eg[e_mu[e]] * e_x[e];
        }
        Y[t] = v;
    }
}
__global__ void kk_repack_E(long long n_items, int LMR, int LM, const double* Ein, double* Eout) {
    int Wi = 2 * LMR + 1, Wo = 2 * LM + 1;
    ITEMS(g, n_items) {
        long long t = g;
        int mu = (int)(t % Wo) - LM; t /= Wo;
        int m = (int)(t % Wo) - LM; t /= Wo;
        int l = (int)(t % (LM + 1)); t /= (LM + 1);
        long long j = t;
        Eout[g] = Ein[((j * (LMR + 1) + l) * Wi + m + LMR) * Wi + mu + LMR];
    }
}
__global__ void kk_scatter_dense(long long n, const long long* row, const long long* col, const double* v, int ld,
                                 double* M) {
    ITEMS(i, n) M[row[i] * ld + col[i]] = v[i];
}
__global__ void kk_scatter_add_cols(long long n_items, int ncols_t, const double* T, const long long* idx, int ld,
                                    double* V) {
    ITEMS(g, n_items) {
        long long i = g / ncols_t;
        int       j = (int)(g % ncols_t);
        V[i * ld + idx[j]] += T[g];
    }
}
// V[i, rows[j] - p0] += T[i, j]: kk_scatter_add_cols with the column indices read from the atom's pair
// list on the device (no per-call index upload)
__global__ void kk_scatter_add_rows(long long n_items, int ncols_t, const double* T, const long long* rows, long long p0,
                                    int ld, double* V) {
    ITEMS(g, n_items) {
        long long i = g / ncols_t;
        int       j = (int)(g % ncols_t);
        V[i * ld + (rows[j] - p0)] += T[g];
    }
}
// packed upper rows: local row i keeps columns i .. W-1 of V (row-major n x W)
__global__ void kk_pack(long long n_items, int W, const long long* row_off, int n, const double* V, double* out) {
    ITEMS(g, n_items) {
        // binary search the row of output position g
        int lo = 0, hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (row_off[mid] <= g) lo = mid; else hi = mid - 1;
        }
        long long c = g - row_off[lo] + lo;
        out[g] = V[(long long)lo * W + c];
    }
}

// ---- device grouping / keys (rotation and key stages) ------------------------------------
__global__ void kk_bond_code(long long n, const long long* pair, const int* side, const int* nn, const int* l, int P1,
                             long long* code) {
    ITEMS(e, n) code[e] = (((pair[e] * 2 + side[e]) * (long long)P1 + nn[e]) * 32) + l[e];
}
__global__ void kk_change_flags(long long n, const long long* code, int* flag) {
    ITEMS(i, n) flag[i] = (i == 0 || code[i] != code[i - 1]) ? 1 : 0;
}
__global__ void kk_group_attrs(long long ng, const long long* seg, const long long* order, const long long* b_pair,
                               const int* b_side, const int* b_l, const int* b_n, const int* pair_job, const int* job_rot,
                               const int* job_A, const int* job_B, int* g_l, int* g_rot, long long* g_pair, int* g_atom,
                               int* g_n) {
    ITEMS(g, ng) {
        long long e = order[seg[g]];
        int js = pair_job[b_pair[e]];
        g_l[g] = b_l[e]; g_rot[g] = job_rot[js]; g_pair[g] = b_pair[e]; g_n[g] = b_n[e];
        g_atom[g] = b_side[e] == 0 ? job_A[js] : job_B[js];
    }
}
__global__ void kk_gather_i(long long n, const long long* idx, const int* src, int* dst) { ITEMS(i, n) dst[i] = src[idx[i]]; }
__global__ void kk_rotate_compact(long long ng, int LMR, const long long* seg, const int* g_l, const int* g_rot,
                                  const long long* off, const int* e_mu, const double* e_x, const double* E, double* Y) {
    int W = 2 * LMR + 1;
    ITEMS(g, ng) {
        int l = g_l[g];
        for (int m = -l; m <= l; ++m) {
            const double* Eg = E + (((long long)g_rot[g] * (LMR + 1) + l) * W + m + LMR) * W + LMR;
            double v = 0.0;
            for (long long e = seg[g]; e < seg[g + 1]; ++e) v += Eg[e_mu[e]] * e_x[e];
            Y[off[g] + m + l] = v;
        }
    }
}
__global__ void kk_nonzero_d(long long n, const double* v, int* flag) { ITEMS(i, n) flag[i] = v[i] != 0.0 ? 1 : 0; }
__global__ void kk_lab_emit(long long n, const long long* idx, const long long* off, long long ng, const int* g_l,
                            const long long* g_pair, const int* g_atom, const int* g_n, const double* Y, const long long* inv,
                            long long* o_pair, int* o_atom, int* o_l, int* o_m, int* o_n, double* o_v) {
    ITEMS(i, n) {
        long long k = idx[i];
        long long lo = 0, hi = ng - 1;  // last group with off <= k
        while (lo < hi) { long long mid = (lo + hi + 1) / 2; if (off[mid] <= k) lo = mid; else hi = mid - 1; }
        int l = g_l[lo];
        o_pair[i] = inv[g_pair[lo]]; o_atom[i] = g_atom[lo]; o_l[i] = l; o_m[i] = (int)(k - off[lo]) - l;
        o_n[i] = g_n[lo]; o_v[i] = Y[k];
    }
}
__global__ void kk_full_code(long long n, const int* atom, const int* l, const int* m, const int* nn, long long P1,
                             long long* full) {
    ITEMS(e, n) full[e] = ((long long)atom[e] << 40) + ((long long)l[e] * 129 + (m[e] + 64)) * P1 + nn[e];
}
__global__ void kk_decode_keys(long long n, const long long* uk, long long P1, int* ua, int* ul, int* um, int* un) {
    ITEMS(k, n) {
        long long code = uk[k] % (1LL << 40);
        ua[k] = (int)(uk[k] >> 40);
        un[k] = (int)(code % P1);
        long long lm = code / P1;
        ul[k] = (int)(lm / 129); um[k] = (int)(lm % 129) - 64;
    }
}
// Bm[X][row(pair in X's rows), key - a_start[X]] = value, all atoms in one concatenated buffer
__global__ void kk_scatter_bm(long long n, const long long* pair, const long long* key, const int* atom, const double* v,
                              const int* spa0, const long long* posA, const long long* posB, const long long* a_start,
                              const long long* k_atom, const long long* bm_off, double* Bm) {
    ITEMS(e, n) {
        int X = atom[e];
        long long p = pair[e];
        long long row = spa0[p] == X ? posA[p] : posB[p];
        Bm[bm_off[X] + row * k_atom[X] + (key[e] - a_start[X])] = v[e];
    }
}
__global__ void kk_am_scatter(long long n, const long long* pair, long long g0, const long long* colk, const double* v,
                              int ld, double* Am) {
    ITEMS(i, n) Am[(pair[i] - g0) * ld + colk[i]] = v[i];
}
// k_hgen2 for the MIXED series (shifted jobs): each key's power label is n + b P1, b = 0 for the plain
// basis (K / k)^n and b = 1 for the shifted basis (U / (k + c))^n (only components with alpha > 0.9 K).
// (0,0) / (1,1): k_hgen2's element with that basis' coupling tables (Cm0 / Cm1) and same-centre scale (8K / 8U),
// value accumulated in k_hgen2's order. (0,1): the plain function re-expanded in the shifted basis,
// (K/k)^n = (K/U)^n sum_i C(n+i-1, i) q^i (U/(k+c))^(n+i), q = c / U (positive terms, q < 1), so
// H = sum_i w_i H1(n + i + m); the same centre gives 8 U sum_i w_i / (n + i + m - 1). Values only (radii 0).
__device__ __forceinline__ double mix_w0(int np, double KU) { return np ? pow(KU, (double)np) : 1.0; }
__global__ void kk_hgen_mixed(long long n_items, int ncols, const int* rl, const int* rm, const int* rn, const int* rside,
                              const int* cl, const int* cm, const int* cn, const int* catom, int row_atom0, int row_atom1,
                              int na, const long long* Eptr, const long long* erptr, const long long* Cm0ptr,
                              const long long* Cm1ptr, const int* cid, int LM, int smax0, int smax1, int P1, double K,
                              double U, double q, double* o_mid, double* o_rad) {
  ITEMS(g, n_items) {
    long long i = g / ncols; int j = (int)(g % ncols);
    int li = rl[i], mi = rm[i], lj = cl[j], mj = cm[j];
    int bi = rn[i] / P1, bj = cn[j] / P1, ni = rn[i] % P1, nj = cn[j] % P1;
    const bool mixed = bi != bj;
    const int np = bi ? nj : ni, ms = bi ? ni : nj;  // mixed: the plain and the shifted power
    const double w0 = mixed ? mix_w0(np, K / U) : 0.0;
    int side = rside[i];
    int ra = side ? row_atom1 : row_atom0;
    int X = catom[j];
    double mid = 0.0;
    if (ra == X) {
      if (li == lj && mi == mj) {
        if (!mixed) {
          double qq = (double)(ni + nj - 1);
          mid = (bi ? 8.0 * U : 8.0 * K) / qq;
        } else {
          double acc = 0, w = w0, wmax = 0;
          for (int k = 0; np + k + ms <= smax1; ++k) {
            acc += w / (double)(np + k + ms - 1);
            if (w > wmax) wmax = w; else if (w < 1e-18 * wmax) break;
            if (np == 0) break;
            w = w * q * (double)(np + k) / (double)(k + 1);
          }
          mid = 8.0 * U * acc;
        }
      }
    } else {
      long long idx = (long long)side * na + X;
      const double* E = (const double*)Eptr[idx];
      const double* Cm0 = (const double*)Cm0ptr[idx];
      const double* Cm1 = (const double*)Cm1ptr[idx];
      int W = 2 * LM + 1;
      int mu_max = li < lj ? li : lj;
      const double* Ea = E + ((long long)li * W + mi + LM) * W + LM;
      const double* Eb = E + ((long long)lj * W + mj + LM) * W + LM;
      for (int mu = -mu_max; mu <= mu_max; ++mu) {
        double a = Ea[mu], b = Eb[mu];
        if (a == 0.0 && b == 0.0) continue;
        int amu = mu < 0 ? -mu : mu;
        long long c = (long long)cid[(li * (LM + 1) + lj) * (LM + 1) + amu];
        if (c < 0) continue;
        double hm;
        if (!mixed) {
          hm = bi ? Cm1[c * (smax1 + 1) + ni + nj] : Cm0[c * (smax0 + 1) + ni + nj];
        } else {
          const double* row = Cm1 + c * (smax1 + 1) + np + ms;
          double acc = 0, w = w0, wmax = 0;
          for (int k = 0; np + k + ms <= smax1; ++k) {
            acc += w * row[k];
            if (w > wmax) wmax = w; else if (w < 1e-18 * wmax) break;
            if (np == 0) break;
            w = w * q * (double)(np + k) / (double)(k + 1);
          }
          hm = acc;
        }
        if (hm == 0.0) continue;
        double ab = a * b;
        double t = ab * hm;
        mid = mid + t;
      }
    }
    o_mid[g] = mid; o_rad[g] = 0.0;
  }
}
__global__ void kk_row_keys(long long n, const long long* rk, const int* uk_l, const int* uk_m, const int* uk_n,
                            const int* uk_atom, int a0, int* rl, int* rm, int* rn, int* rside) {
    ITEMS(k, n) { long long u = rk[k]; rl[k] = uk_l[u]; rm[k] = uk_m[u]; rn[k] = uk_n[u]; rside[k] = uk_atom[u] != a0 ? 1 : 0; }
}

}  // namespace

// ============================================================================================
struct TailModel::Impl {
    // tables (host + device copies)
    int P = 160, QM1 = 49, ROFF = 48, LMAX = 3, JMAX = 80, NE = 0, GL = 24;
    double DROP = 1e-16;
    std::vector<int>       type_layout, e_j, e_L, e_s, e_par, lc_l, lc_m, lc_t, row_start, ej, eL, tc_type, ex_type, layout_id,
        key_t, key_l, rt_e, rt_s, bp_e, gaunt_ilm;
    std::vector<long long> type_rowoff, rowptr, layout_nkeys, layout_lc_start, layout_lc_count, lc_kptr, lc_key, key_ptr,
        rt_ptr, bp_ptr;
    std::vector<double>    e_w, hf, coef, rt_c, bp_ab, gaunt_w;
    cudaStream_t           stream = nullptr;
    cublasHandle_t         blas   = nullptr;
    // device tables
    DBuf<int>       d_type_layout, d_e_j, d_e_L, d_e_s, d_e_par, d_lc_l, d_lc_m, d_lc_t, d_row_start, d_ej, d_eL, d_rt_e,
        d_rt_s, d_bp_e;
    DBuf<long long> d_type_rowoff, d_rowptr, d_lc_kptr, d_lc_key, d_rt_ptr, d_bp_ptr;
    DBuf<double>    d_e_w, d_rt_c, d_bp_ab;
    std::unique_ptr<TableFile> tf_;                 // kept mapped: the coefficient slice is cut at run time
    std::map<int, DBuf<double>> d_coef_cap;          // repacked j <= jcap coefficient tables, per jcap
    long long coef_H = 0;
    // rotation sphere rule at LMR and Y^ref at its nodes (geometry independent)
    int                 LMR = 24, np_sphere = 0;
    struct SphereRule { int np = 0; std::vector<double> dirs, w; DBuf<double> w_d, YA; };
    std::map<int, SphereRule> sphere_cache;
    const SphereRule& sphere_for(int L, cudaStream_t st) {
        auto it = sphere_cache.find(L);
        if (it != sphere_cache.end()) return it->second;
        SphereRule r;
        std::vector<std::array<double, 3>> dirs;
        sphere_rule(L, dirs, r.w);
        r.np = (int)dirs.size();
        for (auto& d : dirs) r.dirs.insert(r.dirs.end(), d.begin(), d.end());
        DBuf<double> dd(r.dirs, st);
        r.w_d = DBuf<double>(r.w, st);
        r.YA = DBuf<double>((size_t)(L + 1) * (L + 1) * r.np, st);
        launch(k_refharm, r.np, st, L, (const double*)dd.p, r.YA.p);
        TAIL_CUDA(cudaStreamSynchronize(st));
        return sphere_cache.emplace(L, std::move(r)).first->second;
    }
    DBuf<double>        d_sph_dirs, d_sph_w, d_YA;

    explicit Impl(const std::string& path) {
        const bool prof = std::getenv("FT_TAIL_PROFILE") != nullptr;
        auto t0 = Clock::now();
        auto mark = [&](const char* w) { if (prof) { cudaStreamSynchronize(stream); std::fprintf(stderr, "  init %-14s %8.2f ms\n", w, ms_since(t0)); t0 = Clock::now(); } };
        int lo_prio = 0, hi_prio = 0;  // the tail's stream gets the highest priority on the device
        TAIL_CUDA(cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio));
        // FT_TAIL_PRIORITY=low: the lowest priority instead (the tail only fills the gaps in the host
        // program's own GPU work)
        const char* pr = std::getenv("FT_TAIL_PRIORITY");
        TAIL_CUDA(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking,
                                               (pr && std::string(pr) == "low") ? lo_prio : hi_prio));
        mark("stream");
        // cuBLAS's handle creation (tens of ms: library load) overlaps the tables read
        std::thread blas_init([this] {
            if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) blas = nullptr;
        });
        struct Joiner { std::thread& t; ~Joiner() { if (t.joinable()) t.join(); } } joiner{blas_init};
        tf_ = std::make_unique<TableFile>(path);
        TableFile& f = *tf_;
        P = f.ival("P"); QM1 = f.ival("QM1"); ROFF = f.ival("ROFF"); LMAX = f.ival("LMAX"); JMAX = f.ival("JMAX");
        NE = f.ival("NE"); GL = f.ival("GL"); DROP = f.dval("DROP_BUDGET");
        const int I32 = 0, I64 = 1, F64 = 2;
        type_layout = f.vec<int>("layouts/type_layout", I32);
        type_rowoff = f.vec<long long>("layouts/type_rowoff", I64);
        rowptr = f.vec<long long>("layouts/rowptr", I64);
        e_j = f.vec<int>("layouts/e_j", I32); e_L = f.vec<int>("layouts/e_L", I32);
        e_s = f.vec<int>("layouts/e_s", I32); e_par = f.vec<int>("layouts/e_par", I32);
        e_w = f.vec<double>("layouts/e_w", F64);
        layout_nkeys = f.vec<long long>("layouts/layout_nkeys", I64);
        layout_lc_start = f.vec<long long>("layouts/layout_lc_start", I64);
        layout_lc_count = f.vec<long long>("layouts/layout_lc_count", I64);
        lc_l = f.vec<int>("layouts/lc_l", I32); lc_m = f.vec<int>("layouts/lc_m", I32);
        lc_kptr = f.vec<long long>("layouts/lc_kptr", I64); lc_key = f.vec<long long>("layouts/lc_key", I64);
        lc_t = f.vec<int>("layouts/lc_t", I32); row_start = f.vec<int>("layouts/row_start", I32);
        ej = f.vec<int>("layouts/ej", I32); eL = f.vec<int>("layouts/eL", I32);
        tc_type = f.vec<int>("layouts/tc_type", I32); ex_type = f.vec<int>("layouts/ex_type", I32);
        layout_id = f.vec<int>("layouts/layout_id", I32);
        key_ptr = f.vec<long long>("layouts/key_ptr", I64);
        key_t = f.vec<int>("layouts/key_t", I32); key_l = f.vec<int>("layouts/key_l", I32);
        hf = f.vec<double>("tables/hf", F64);
        {
            const auto& ce = f.get("tables/coef");
            if (ce.kind != F64) throw std::runtime_error("tail: tables entry tables/coef has the wrong type");
            const long long per_h = (long long)(JMAX + 1) * (JMAX / 2 + 1) * (JMAX + 1) * 2;
            if ((long long)ce.count % per_h) throw std::runtime_error("tail: tables/coef has an unexpected size");
            coef_H = (long long)ce.count / per_h;
        }
        rt_ptr = f.vec<long long>("tables/rt_ptr", I64); rt_e = f.vec<int>("tables/rt_e", I32);
        rt_s = f.vec<int>("tables/rt_s", I32); rt_c = f.vec<double>("tables/rt_c", F64);
        bp_ptr = f.vec<long long>("tables/bp_ptr", I64); bp_e = f.vec<int>("tables/bp_e", I32);
        bp_ab = f.vec<double>("tables/bp_ab", F64);
        gaunt_ilm = f.vec<int>("tables/gaunt_ilm", I32); gaunt_w = f.vec<double>("tables/gaunt_w", F64);
        mark("tables read");
        blas_init.join();
        if (!blas) throw std::runtime_error("tail: cuBLAS failure at handle creation");
        TAIL_BLAS(cublasSetStream(blas, stream));
        mark("cublas join");
        auto up = [&](auto& d, const auto& h) { d = std::remove_reference_t<decltype(d)>(h, stream); };
        up(d_type_layout, type_layout); up(d_e_j, e_j); up(d_e_L, e_L); up(d_e_s, e_s); up(d_e_par, e_par);
        up(d_lc_l, lc_l); up(d_lc_m, lc_m); up(d_lc_t, lc_t); up(d_row_start, row_start); up(d_ej, ej); up(d_eL, eL);
        up(d_rt_e, rt_e); up(d_rt_s, rt_s); up(d_bp_e, bp_e); up(d_type_rowoff, type_rowoff); up(d_rowptr, rowptr);
        up(d_lc_kptr, lc_kptr); up(d_lc_key, lc_key); up(d_rt_ptr, rt_ptr); up(d_bp_ptr, bp_ptr); up(d_e_w, e_w);
        up(d_rt_c, rt_c); up(d_bp_ab, bp_ab);
        mark("upload");
        LMR = 2 * LMAX + 18;  // the largest rotation degree any model needs; each run uses its own (sphere_for)
        mark("sphere+YA");
    }
    ~Impl() {
        cudaStreamSynchronize(stream);
        if (blas) cublasDestroy(blas);
        // buffers free asynchronously on the stream before it is destroyed
        d_type_layout.release(); d_e_j.release(); d_e_L.release(); d_e_s.release(); d_e_par.release(); d_lc_l.release();
        d_lc_m.release(); d_lc_t.release(); d_row_start.release(); d_ej.release(); d_eL.release(); d_rt_e.release();
        d_rt_s.release(); d_bp_e.release(); d_type_rowoff.release(); d_rowptr.release(); d_lc_kptr.release();
        d_lc_key.release(); d_rt_ptr.release(); d_bp_ptr.release(); d_e_w.release(); d_coef_cap.clear(); d_rt_c.release();
        d_bp_ab.release(); d_sph_dirs.release(); d_sph_w.release(); d_YA.release();
        sphere_cache.clear();  // (their buffers free on `stream`: before it is destroyed)
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }

    int tc(int la, int ma, int lb, int mb) const {
        int W = 2 * LMAX + 1;
        return tc_type[((la * W + ma + LMAX) * (LMAX + 1) + lb) * W + mb + LMAX];
    }
    int ex(int la, int ma, int lb, int mb) const {
        int W = 2 * LMAX + 1;
        return ex_type[((la * W + ma + LMAX) * (LMAX + 1) + lb) * W + mb + LMAX];
    }
    int lid(int kind_ex, int la, int lb) const { return layout_id[(kind_ex * (LMAX + 1) + la) * (LMAX + 1) + lb]; }

    Timings run(const std::vector<Center>& centers, const std::vector<OrbitalIn>& orbs, const Options& opt,
                const RangeSink& sink);
};

// ============================================================================================
Timings TailModel::Impl::run(const std::vector<Center>& C, const std::vector<OrbitalIn>& O, const Options& opt,
                             const RangeSink& sink) {
    Timings tm;
    const auto t_all = Clock::now();
    auto       t     = Clock::now();
    const double K = opt.k_max;
    const int    na = (int)C.size();
    if (na < 2) throw std::runtime_error("tail: needs at least two atoms");
    cudaStream_t s = stream;
    PoolAlloc palloc{s};
    auto pol = thrust::cuda::par(palloc).on(s);

    // ---- molecule: shells (centre, n, l, zeta) in first-seen orbital order -----------------
    struct Sh { int atom, n, l; double zeta; };
    std::vector<Sh>                    shells;
    std::map<std::tuple<int, int, int, double>, int> shell_id;
    std::vector<std::pair<int, int>>   orbital;  // (shell, m)
    for (const auto& o : O) {
        auto key = std::make_tuple(o.center, o.n, o.l, o.zeta);
        auto it  = shell_id.find(key);
        int  sid;
        if (it == shell_id.end()) { sid = (int)shells.size(); shell_id[key] = sid; shells.push_back({o.center, o.n, o.l, o.zeta}); }
        else sid = it->second;
        orbital.emplace_back(sid, o.m);
    }
    const int N = (int)orbital.size();
    double zmax = 0, dmin = 1e300;
    for (auto& sh : shells) zmax = std::max(zmax, sh.zeta);
    auto dist = [&](int a, int b) {
        double dx = C[b].x - C[a].x, dy = C[b].y - C[a].y, dz = C[b].z - C[a].z;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    for (int a = 0; a < na; ++a) for (int b = a + 1; b < na; ++b) dmin = std::min(dmin, dist(a, b));
    // The inverse-momentum series of a component with exponent alpha <= 2 zeta_max converges for alpha < K,
    // but its 160 powers are only fully converged up to alpha = 0.8 K (2e-11 errors near 0.9, measured with
    // validation/vsc/tail_zeta_limit.py). Beyond 0.8 the series is centred at k = -c instead (powers of U / (k + c),
    // U = K + c; k_grows_shift / k_kboxes_bs), with the smallest c giving ratio sqrt(c^2 + alpha^2) / U <= 0.75
    // (series_shift): it converges for any alpha. FT_TAIL_SHIFT=c forces a shift (testing).
    const double shift = opt.shift_on ? series_shift(K, 2.0 * zmax) : 0.0;
    if (!opt.shift_on && K < std::max(2.0 * zmax / 0.8, 8.0 / dmin))  // shift off: the earlier limit, as before
        throw std::runtime_error("tail: k_max below the series minimum (2 zeta_max / 0.8, 8 / min distance)");
    const double U = K + shift;
    if (U * dmin < 8) throw std::runtime_error("tail: (k_max + shift) * min distance < 8");
    // mixed series (default when shifted): only components with alpha > 0.8 K use the shifted basis, the
    // rest keep the plain (even-power) series, which is converged there (0.8^160 ~ 3e-16 with its 160
    // powers; at 0.9 it is not: 5e-8 relative). FT_TAIL_MIXED=0: every component shifted
    const char* mixed_env = std::getenv("FT_TAIL_MIXED");
    const bool   mixed = shift > 0 && !(mixed_env && std::string_view(mixed_env) == "0");
    const double alpha_thr = 0.8 * K;
    // the shifted series' ratio must stay <= 0.78 (160 powers): 2 zeta_max / K <= 1.24, i.e. zeta <= 24.8 at K = 40
    if (shift > 0 && std::sqrt(shift * shift + 4.0 * zmax * zmax) / U > 0.78)
        throw std::runtime_error("tail: zeta_max too large for the series (2 zeta_max / k_max > 1.24)");
    for (auto& sh : shells) if (sh.l > LMAX) throw std::runtime_error("tail: l > 3 not supported");

    // ---- selection target (planning.selection_B), round-to-nearest --------------------------
    double best = 0, cheap_max = 0;
    for (size_t i = 0; i < shells.size(); ++i)
        for (size_t j = i; j < shells.size(); ++j) {
            const auto& a = shells[i]; const auto& b = shells[j];
            double cb = cheap_B(a.n, a.l, a.zeta, b.n, b.l, b.zeta, K);
            cheap_max = std::max(cheap_max, cb);
            if (a.atom == b.atom) best = std::max(best, std::min(cb, core_tail_norm_upper(0.5 * (a.zeta + b.zeta), K)));
        }
    if (best == 0) best = cheap_max;
    const double target = best > 0 ? 0.9 * opt.tolerance / (2.05 * best) : 1e300;

    // ---- union of the atom-pair sub-jobs (A < B) --------------------------------------------
    struct USh { int sub, atom /*local 0/1*/, n, l; double zeta; int gshell; };
    struct Plan { int a, b; int kind; /*0 zero 1 exact 2 sym*/ };
    std::vector<USh>                 ush;
    std::vector<std::pair<int, int>> uorb;  // (union shell, m)
    std::vector<int>                 uorb_g;  // global orbital
    std::vector<double>              sub_R;
    std::vector<Mat3>                sub_Q;
    std::vector<OrbRot>              sub_rot;
    std::vector<std::pair<int, int>> sub_atoms;
    std::vector<Plan>                plans;
    std::vector<long long>           want_i, want_j;  // union orbital indices of the wanted lab pairs
    for (int A = 0; A < na; ++A)
        for (int B = A + 1; B < na; ++B) {
            int js = (int)sub_R.size();
            int s0 = (int)ush.size(), o0 = (int)uorb.size();
            std::vector<int> loc(shells.size(), -1);
            for (size_t si = 0; si < shells.size(); ++si)
                if (shells[si].atom == A || shells[si].atom == B) {
                    loc[si] = (int)ush.size() - s0;
                    ush.push_back({js, shells[si].atom == A ? 0 : 1, shells[si].n, shells[si].l, shells[si].zeta, (int)si});
                }
            for (int oi = 0; oi < N; ++oi)
                if (loc[orbital[oi].first] >= 0) { uorb.emplace_back(s0 + loc[orbital[oi].first], orbital[oi].second); uorb_g.push_back(oi); }
            double R = dist(A, B);
            Mat3   Q = bond_rotation(C[B].x - C[A].x, C[B].y - C[A].y, C[B].z - C[A].z);
            int    lmax_sub = 0;
            for (int u = s0; u < (int)ush.size(); ++u) lmax_sub = std::max(lmax_sub, ush[u].l);
            sub_R.push_back(R); sub_Q.push_back(Q); sub_rot.push_back(rotation_matrices(Q, lmax_sub));
            sub_atoms.emplace_back(A, B);
            // shell pairs of the sub-job (planning.shell_pairs): ordered by (atom, index)
            int ns_sub = (int)ush.size() - s0;
            for (int i = 0; i < ns_sub; ++i)
                for (int j = i; j < ns_sub; ++j) {
                    int x = s0 + i, y = s0 + j;
                    if (std::make_pair(ush[y].atom, j) < std::make_pair(ush[x].atom, i)) std::swap(x, y);
                    const auto& a = ush[x]; const auto& b = ush[y];
                    int kind;
                    if (a.atom == b.atom) kind = 1;
                    else if (cheap_B(a.n, a.l, a.zeta, b.n, b.l, b.zeta, K) <= target) kind = 0;
                    else kind = 2;
                    plans.push_back({x, y, kind});
                }
            // wanted lab pairs: cross pairs, plus same-atom pairs of atom A when (A, B) = (0, 1)
            // and of atom B when A = 0 (each same-atom pair exactly once)
            bool incl_A = (A == 0 && B == 1), incl_B = (A == 0);
            int  n_o = (int)uorb.size() - o0;
            for (int i = 0; i < n_o; ++i)
                for (int j = i; j < n_o; ++j) {
                    int ai = ush[uorb[o0 + i].first].atom, aj = ush[uorb[o0 + j].first].atom;
                    if (ai != aj || (ai == 0 && incl_A) || (ai == 1 && incl_B)) { want_i.push_back(o0 + i); want_j.push_back(o0 + j); }
                }
        }
    const int nsub = (int)sub_R.size();
    const long long Pn = (long long)want_i.size();
    if (Pn != (long long)N * (N + 1) / 2) throw std::runtime_error("tail: wanted pairs do not cover every orbital pair");
    // plan lookup by union shell pair
    std::unordered_map<long long, int> plan_of_shells;
    const long long NSU = (long long)ush.size();
    for (int k = 0; k < (int)plans.size(); ++k) plan_of_shells[(long long)plans[k].a * NSU + plans[k].b] = k;

    // ---- scalar table (k_scalar) ------------------------------------------------------------
    std::vector<double> zeta_h(NSU), Rv_h(NSU);
    std::vector<int>    hh_h(NSU);
    for (long long u = 0; u < NSU; ++u) { zeta_h[u] = ush[u].zeta; hh_h[u] = ush[u].n - ush[u].l - 1; Rv_h[u] = sub_R[ush[u].sub]; }
    DBuf<double> S_lo(NSU * NE, s), S_hi(NSU * NE, s), S_mid(NSU * NE, s);
    DBuf<int>    sflag(NSU * NE, s, true);
    {
        DBuf<double> dz(zeta_h, s), dR(Rv_h, s);
        DBuf<int>    dh(hh_h, s);
        const int jcap = std::min(std::max(opt.degree, 0), JMAX);
        const int J1c = jcap + 1, LHc = jcap / 2 + 1;
        auto it_c = d_coef_cap.find(jcap);
        if (it_c == d_coef_cap.end()) {  // cut [h][j <= jcap][L/2][k <= jcap][2] out of the mapped table
            const auto& ce = tf_->get("tables/coef");
            const double* src = reinterpret_cast<const double*>(ce.data);
            const int J1 = JMAX + 1, LH = JMAX / 2 + 1;
            std::vector<double> cut((size_t)coef_H * J1c * LHc * J1c * 2, 0.0);
            for (long long h = 0; h < coef_H; ++h)
                for (int j = 0; j <= jcap; ++j)
                    for (int L2 = 0; L2 < LHc; ++L2)
                        std::memcpy(&cut[((((size_t)h * J1c + j) * LHc + L2) * J1c) * 2],
                                    src + ((((size_t)h * J1 + j) * LH + L2) * J1) * 2, sizeof(double) * 2 * J1c);
            it_c = d_coef_cap.emplace(jcap, DBuf<double>(cut, s)).first;
        }
        launch(kk_scalar_cap, NSU * NE, s, NE, (const double*)dz.p, (const int*)dh.p, (const double*)dR.p, (const int*)d_ej.p,
               (const int*)d_eL.p, (const double*)it_c->second.p, J1c, LHc, jcap, S_lo.p, S_hi.p, S_mid.p, sflag.p);
    }
    tm.setup_ms = ms_since(t);
    t = Clock::now();
    const bool prof = std::getenv("FT_TAIL_PROFILE") != nullptr;
    auto tp = Clock::now();
    auto mark = [&](const char* what) {
        if (!prof) return;
        TAIL_CUDA(cudaStreamSynchronize(s));
        std::fprintf(stderr, "  tail %-18s %8.2f ms\n", what, ms_since(tp));
        tp = Clock::now();
    };

    // ---- host setup (spectra_host._host_setup_loop, same instance / component order) ----------
    std::vector<int> inst_kind, inst_typ, inst_D, inst_dir, inst_sbeta, inst_hb, inst_sub;
    std::vector<double> inst_na, inst_nb, inst_ha, inst_hbf;
    std::vector<long long> inst_nkeys;
    std::vector<long long> pc_pair, pc_wptr{0};
    std::vector<int>       pc_layout, pc_qbase, pc_w_inst;
    std::vector<double>    pc_alpha, pc_z, pc_wiv;
    std::unordered_map<long long, int> inst_id;
    auto norm_of = [&](int n, double zeta) {
        double b = zeta, v = 2 * b;
        for (int k = 1; k <= 2 * n; ++k) v = v * (2 * b) / k;
        return std::sqrt(v);
    };
    auto hfv = [&](int l, int m) { int W = 2 * LMAX + 1; return std::make_pair(hf[((size_t)l * W + m + LMAX) * 2], hf[((size_t)l * W + m + LMAX) * 2 + 1]); };
    struct Comp { int kind, loc, par; bool swap; int layout; double alpha, z; int qbase, D, dir; };
    std::vector<std::vector<Comp>> comps_of(plans.size());
    std::vector<char>              comps_done(plans.size(), 0);
    for (long long p = 0; p < Pn; ++p) {
        int  si = uorb[want_i[p]].first, mi = uorb[want_i[p]].second;
        int  sj = uorb[want_j[p]].first, mj = uorb[want_j[p]].second;
        auto it = plan_of_shells.find((long long)si * NSU + sj);
        if (it == plan_of_shells.end()) it = plan_of_shells.find((long long)sj * NSU + si);
        if (it == plan_of_shells.end()) throw std::runtime_error("tail: lab pair without a plan");
        int pi = it->second;
        const Plan& pl = plans[pi];
        bool a_is_i = pl.a == si;  // as spectra_host: by_shells[key].a.index == si
        int  ma = a_is_i ? mi : mj, mb = a_is_i ? mj : mi;
        if (!comps_done[pi]) {
            comps_done[pi] = 1;
            const USh& a = ush[pl.a]; const USh& b = ush[pl.b];
            double R = sub_R[a.sub];
            double za = a.atom == 0 ? 0.0 : R, zb = b.atom == 0 ? 0.0 : R;
            auto& cs = comps_of[pi];
            if (pl.kind == 1) cs.push_back({1, pl.a, pl.b, false, lid(1, a.l, b.l), a.zeta + b.zeta, za, a.n + b.n - 2, 0, 1});
            else if (pl.kind == 2) {
                cs.push_back({0, pl.a, pl.b, false, lid(0, a.l, b.l), a.zeta, 0.0, a.n - a.l - 1, opt.degree, 1});
                cs.push_back({0, pl.b, pl.a, true, lid(0, b.l, a.l), b.zeta, R, b.n - b.l - 1, opt.degree, -1});
            }
        }
        const auto& cs = comps_of[pi];
        if (cs.empty()) continue;
        const USh& a = ush[pl.a]; const USh& b = ush[pl.b];
        int la = a.l, lb = b.l;
        const OrbRot& rot = sub_rot[a.sub];
        const auto& Da = rot.D[la]; const auto& Db = rot.D[lb];
        int Wa = 2 * la + 1, Wb = 2 * lb + 1;
        double rad = rot.radius;
        // nonzero pattern: (D != 0) | rad > 0; weights D^a_{ma mu} D^b_{mb nu} as boxes
        std::vector<int> mus, nus;
        for (int mu = -la; mu <= la; ++mu) if (Da[(ma + la) * Wa + mu + la] != 0.0 || rad > 0) mus.push_back(mu);
        for (int nu = -lb; nu <= lb; ++nu) if (Db[(mb + lb) * Wb + nu + lb] != 0.0 || rad > 0) nus.push_back(nu);
        for (int slot = 0; slot < (int)cs.size(); ++slot) {
            const Comp& c = cs[slot];
            pc_pair.push_back(p); pc_layout.push_back(c.layout); pc_alpha.push_back(c.alpha); pc_z.push_back(c.z);
            pc_qbase.push_back(c.qbase);
            for (int mu : mus)
                for (int nu : nus) {
                    long long key = (((long long)pi * 2 + slot) * 7 + mu + 3) * 7 + nu + 3;
                    auto      f   = inst_id.find(key);
                    int       id;
                    if (f == inst_id.end()) {
                        id = (int)inst_kind.size();
                        inst_id[key] = id;
                        const USh& loc = ush[c.loc]; const USh& par = ush[c.par];
                        int ml = c.swap ? nu : mu, mp = c.swap ? mu : nu;
                        int typ = c.kind == 1 ? ex(loc.l, ml, par.l, mp) : tc(loc.l, ml, par.l, mp);
                        inst_kind.push_back(c.kind); inst_typ.push_back(typ); inst_D.push_back(c.D); inst_dir.push_back(c.dir);
                        inst_sbeta.push_back(c.par); inst_hb.push_back(par.n - par.l - 1);
                        double nl = norm_of(loc.n, loc.zeta), nr = norm_of(par.n, par.zeta);
                        inst_na.push_back(nl); inst_na.push_back(nl); inst_nb.push_back(nr); inst_nb.push_back(nr);
                        auto h1 = hfv(loc.l, ml), h2 = hfv(par.l, mp);
                        inst_ha.push_back(h1.first); inst_ha.push_back(h1.second);
                        inst_hbf.push_back(h2.first); inst_hbf.push_back(h2.second);
                        inst_nkeys.push_back(layout_nkeys[type_layout[typ]]);
                        inst_sub.push_back(loc.sub);
                    } else id = f->second;
                    pc_w_inst.push_back(id);
                    double wa = Da[(ma + la) * Wa + mu + la], wb = Db[(mb + lb) * Wb + nu + lb];
                    double lo, hi;
                    if (rad == 0) { lo = hi = wa * wb; }
                    else {
                        double alo = std::nextafter(wa - rad, -INFINITY), ahi = std::nextafter(wa + rad, INFINITY);
                        double blo = std::nextafter(wb - rad, -INFINITY), bhi = std::nextafter(wb + rad, INFINITY);
                        double q[4] = {alo * blo, alo * bhi, ahi * blo, ahi * bhi};
                        lo = std::nextafter(*std::min_element(q, q + 4), -INFINITY);
                        hi = std::nextafter(*std::max_element(q, q + 4), INFINITY);
                    }
                    pc_wiv.push_back(lo); pc_wiv.push_back(hi);
                }
            pc_wptr.push_back((long long)pc_w_inst.size());
        }
    }
    const long long n_inst = (long long)inst_kind.size(), n_pc = (long long)pc_pair.size();
    mark("host setup");
    // per-sub-job powers R^k, k in [-ROFF, ROFF] (round-to-nearest: lo = hi)
    std::vector<double> Rpow((size_t)nsub * (2 * ROFF + 1) * 2);
    for (int js = 0; js < nsub; ++js)
        for (int k = -ROFF; k <= ROFF; ++k) {
            double v = k >= 0 ? std::pow(sub_R[js], k) : 1.0 / std::pow(sub_R[js], -k);
            Rpow[((size_t)js * (2 * ROFF + 1) + k + ROFF) * 2] = v;
            Rpow[((size_t)js * (2 * ROFF + 1) + k + ROFF) * 2 + 1] = v;
        }

    // ---- models, combination, series rows, spectra, drop ---------------------------------------
    std::vector<long long> inst_off(n_inst + 1, 0);
    for (long long i = 0; i < n_inst; ++i) inst_off[i + 1] = inst_off[i] + inst_nkeys[i];
    const long long n_coef = inst_off[n_inst];
    DBuf<double> base(2 * n_inst, s), c_lo(n_coef, s), c_hi(n_coef, s);
    {
        DBuf<double> dna(inst_na, s), dnb(inst_nb, s), dha(inst_ha, s), dhb(inst_hbf, s);
        launch(k_base, n_inst, s, (const double*)dna.p, (const double*)dnb.p, (const double*)dha.p, (const double*)dhb.p, base.p);
        DBuf<long long> doff(inst_off, s);
        DBuf<int> dk(inst_kind, s), dt(inst_typ, s), dD(inst_D, s), ddir(inst_dir, s), dsb(inst_sbeta, s), dhb2(inst_hb, s), dsub(inst_sub, s);
        DBuf<double> dR(Rpow, s);
        launch(k_model, n_coef, s, (int)n_inst, (const long long*)doff.p, (const int*)dk.p, (const int*)dt.p, (const int*)dD.p,
               (const int*)ddir.p, (const int*)dsb.p, (const int*)dhb2.p, (const double*)base.p, (const long long*)d_type_rowoff.p,
               (const long long*)d_rowptr.p, (const int*)d_e_j.p, (const int*)d_e_L.p, (const int*)d_e_s.p, (const int*)d_e_par.p,
               (const double*)d_e_w.p, (const double*)S_mid.p, NE, (const int*)d_row_start.p, (const double*)dR.p, ROFF,
               (const int*)dsub.p, (const double*)S_lo.p, (const double*)S_hi.p, 1, c_lo.p, c_hi.p);
        TAIL_CUDA(cudaStreamSynchronize(s));
    }
    std::vector<long long> pc_off(n_pc + 1, 0);
    for (long long k = 0; k < n_pc; ++k) pc_off[k + 1] = pc_off[k] + layout_nkeys[pc_layout[k]];
    const long long n_pcoef = pc_off[n_pc];
    DBuf<double>    p_lo(n_pcoef, s), p_hi(n_pcoef, s);
    DBuf<long long> d_pc_off(pc_off, s);
    {
        DBuf<long long> dwp(pc_wptr, s), dio(inst_off, s);
        DBuf<int>       dwi(pc_w_inst, s);
        DBuf<double>    dwv(pc_wiv, s);
        launch(k_combine, n_pcoef, s, (int)n_pc, (const long long*)d_pc_off.p, (const long long*)dwp.p, (const int*)dwi.p,
               (const double*)dwv.p, (const long long*)dio.p, (const double*)c_lo.p, (const double*)c_hi.p, p_lo.p, p_hi.p);
    }
    c_lo.release(); c_hi.release(); base.release();
    mark("models+combine");
    // series rows per distinct (alpha, q, l)
    std::vector<double> alphas(pc_alpha);
    std::sort(alphas.begin(), alphas.end());
    alphas.erase(std::unique(alphas.begin(), alphas.end()), alphas.end());
    std::vector<int> a_idx(n_pc);
    for (long long k = 0; k < n_pc; ++k) a_idx[k] = (int)(std::lower_bound(alphas.begin(), alphas.end(), pc_alpha[k]) - alphas.begin());
    std::vector<int> rowidx(alphas.size() * QM1 * QM1, -1);
    std::vector<double> rows_a;
    std::vector<int>    rows_q, rows_l;
    {
        std::vector<std::tuple<int, int, int>> combos;
        for (long long k = 0; k < n_pc; ++k) combos.emplace_back(a_idx[k], pc_qbase[k], pc_layout[k]);
        std::sort(combos.begin(), combos.end());
        combos.erase(std::unique(combos.begin(), combos.end()), combos.end());
        // mixed series: rows of the plain basis first, then those of the shifted one (alpha > 0.9 K)
        for (int pass = 0; pass < (mixed ? 2 : 1); ++pass)
            for (auto& [ai, qb, lyt] : combos) {
                if (mixed && ((alphas[ai] > alpha_thr) != (pass == 1))) continue;
                for (long long kk = key_ptr[lyt]; kk < key_ptr[lyt + 1]; ++kk) {
                    int tq = qb + key_t[kk], ll = key_l[kk];
                    if (tq < 0 || tq >= QM1) throw std::runtime_error("tail: series row power out of range");
                    int& r = rowidx[((size_t)ai * QM1 + tq) * QM1 + ll];
                    if (r < 0) { r = (int)rows_a.size(); rows_a.push_back(alphas[ai]); rows_q.push_back(tq); rows_l.push_back(ll); }
                }
            }
    }
    long long n_plain_rows = (long long)rows_a.size();
    if (mixed) n_plain_rows = std::count_if(rows_a.begin(), rows_a.end(), [&](double a) { return a <= alpha_thr; });
    const long long n_rows = (long long)rows_a.size();
    DBuf<double> G_lo(n_rows * (P + 1), s), G_hi(n_rows * (P + 1), s), Erow(n_rows, s);
    {
        DBuf<double> dra(rows_a, s);
        DBuf<int>    drq(rows_q, s), drl(rows_l, s), gflag(n_rows, s, true);
        if (mixed) {
            const long long ns = n_rows - n_plain_rows, o = n_plain_rows * (P + 1);
            launch(k_grows, n_plain_rows, s, (const double*)dra.p, (const int*)drq.p, (const int*)drl.p, K, P, (const long long*)d_rt_ptr.p,
                   QM1, (const int*)d_rt_e.p, (const int*)d_rt_s.p, (const double*)d_rt_c.p, G_lo.p, G_hi.p, Erow.p, gflag.p);
            launch(k_grows_shift, ns, s, (const double*)dra.p + n_plain_rows, (const int*)drq.p + n_plain_rows,
                   (const int*)drl.p + n_plain_rows, U, shift, P, (const long long*)d_rt_ptr.p, QM1, (const int*)d_rt_e.p,
                   (const int*)d_rt_s.p, (const double*)d_rt_c.p, G_lo.p + o, G_hi.p + o, Erow.p + n_plain_rows,
                   gflag.p + n_plain_rows);
        } else if (shift > 0)
            launch(k_grows_shift, n_rows, s, (const double*)dra.p, (const int*)drq.p, (const int*)drl.p, U, shift, P,
                   (const long long*)d_rt_ptr.p, QM1, (const int*)d_rt_e.p, (const int*)d_rt_s.p, (const double*)d_rt_c.p,
                   G_lo.p, G_hi.p, Erow.p, gflag.p);
        else
            launch(k_grows, n_rows, s, (const double*)dra.p, (const int*)drq.p, (const int*)drl.p, K, P, (const long long*)d_rt_ptr.p,
                   QM1, (const int*)d_rt_e.p, (const int*)d_rt_s.p, (const double*)d_rt_c.p, G_lo.p, G_hi.p, Erow.p, gflag.p);
        auto fl = gflag.host();
        if (std::any_of(fl.begin(), fl.end(), [](int x) { return x != 0; })) throw std::runtime_error("tail: series requires alpha/K < .95");
    }
    mark("series rows");
    // channels per component, built on the device; channels whose coefficients are all zero are
    // dropped (bit-identical: they give no spectrum terms; FT_TAIL_NO_PRUNE=1 keeps them)
    std::vector<long long> pc_choff(n_pc + 1, 0), pc_lcst(n_pc);
    for (long long k = 0; k < n_pc; ++k) {
        pc_choff[k + 1] = pc_choff[k] + layout_lc_count[pc_layout[k]];
        pc_lcst[k]      = layout_lc_start[pc_layout[k]];
    }
    const long long n_all = pc_choff[n_pc];
    DBuf<int> d_ch_pc, d_ch_lc;
    std::vector<long long> kept_off(n_pc + 1, 0);
    {
        DBuf<long long> d_choff(pc_choff, s), d_lcst(pc_lcst, s);
        DBuf<int> a_pc(n_all, s), a_lc(n_all, s), d_kept(n_pc, s, true);
        DBuf<unsigned char> fl(n_all, s);
        launch(kk_ch_expand, n_pc, s, (const long long*)d_choff.p, (const long long*)d_lcst.p, a_pc.p, a_lc.p);
        const int keep_all = std::getenv("FT_TAIL_NO_PRUNE") ? 1 : 0;
        launch(kk_ch_any, n_all, s, (const int*)a_pc.p, (const int*)a_lc.p, (const long long*)d_lc_kptr.p, (const long long*)d_lc_key.p,
               (const long long*)d_pc_off.p, (const double*)p_lo.p, (const double*)p_hi.p, keep_all, fl.p, d_kept.p);
        auto kept = d_kept.host();
        for (long long k = 0; k < n_pc; ++k) kept_off[k + 1] = kept_off[k] + kept[k];
        d_ch_pc = DBuf<int>(kept_off[n_pc], s); d_ch_lc = DBuf<int>(kept_off[n_pc], s);
        auto f = [] __device__(unsigned char x) { return x != 0; };
        thrust::copy_if(pol, a_pc.begin(), a_pc.end(), fl.begin(), d_ch_pc.begin(), f);
        thrust::copy_if(pol, a_lc.begin(), a_lc.end(), fl.begin(), d_ch_lc.begin(), f);
    }
    const long long n_ch = kept_off[n_pc];
    if (prof) std::fprintf(stderr, "  tail channels kept %lld of %lld\n", n_ch, n_all);
    std::vector<int> pc_row_base(n_pc);
    for (long long k = 0; k < n_pc; ++k) pc_row_base[k] = a_idx[k] * QM1 * QM1;
    DBuf<int>       d_prb(pc_row_base, s), d_pqb(pc_qbase, s), d_rowidx(rowidx, s);
    DBuf<long long> d_pc_pair(pc_pair, s);
    DBuf<double>    d_pc_z(pc_z, s);
    const long long max_items = 1LL << 25;
    std::vector<std::pair<long long, long long>> bounds;
    {
        // channel positions c where the pair changes (pair of channel c != pair of channel c - 1)
        std::vector<long long> pb;
        long long prev = -1;
        for (long long k = 0; k < n_pc; ++k) {
            if (kept_off[k + 1] == kept_off[k]) continue;
            if (prev >= 0 && pc_pair[k] != pc_pair[prev]) pb.push_back(kept_off[k]);
            prev = k;
        }
        long long start = 0;
        while (start < n_ch) {
            long long limit = start + std::max<long long>(1, max_items / (P + 1));
            long long end;
            if (limit >= n_ch) end = n_ch;
            else {
                // last pair boundary in (start, limit], else the first after start
                auto it = std::upper_bound(pb.begin(), pb.end(), limit);
                if (it != pb.begin() && *(it - 1) > start) end = *(it - 1);
                else end = it == pb.end() ? n_ch : *it;
            }
            bounds.emplace_back(start, end);
            start = end;
        }
    }
    mark("channels+bounds");
    std::vector<DBuf<long long>> k_pair;
    std::vector<DBuf<int>>       k_side, k_l, k_m, k_n;
    std::vector<DBuf<double>>    k_mid;
    const int P1 = P + 1;
    // mixed series: the basis of every pair component (alpha > 0.9 K: shifted), carried in the power labels
    std::vector<int> pc_basis_h(mixed ? n_pc : 0);
    for (long long k = 0; k < (long long)pc_basis_h.size(); ++k) pc_basis_h[k] = pc_alpha[k] > alpha_thr ? 1 : 0;
    DBuf<int> d_pc_basis(std::max<size_t>(pc_basis_h.size(), 1), s, true);
    if (mixed) TAIL_CUDA(cudaMemcpyAsync(d_pc_basis.p, pc_basis_h.data(), pc_basis_h.size() * 4, cudaMemcpyHostToDevice, s));
    const double spec_scale = mixed ? K : U;  // the compression weights' scale (plain basis when mixed)
    for (auto [c0, c1] : bounds) {
        long long nb = c1 - c0, ni = nb * P1;
        DBuf<double> o_mid(ni, s), o_rad(ni, s), o_w(ni, s);
        launch(k_spec, ni, s, P, (const int*)d_ch_pc.p + c0, (const int*)d_ch_lc.p + c0, (const int*)d_lc_l.p, (const long long*)d_lc_kptr.p,
               (const long long*)d_lc_key.p, (const int*)d_lc_t.p, (const long long*)d_pc_off.p, (const int*)d_prb.p, (const int*)d_pqb.p,
               (const int*)d_rowidx.p, QM1, (const double*)p_lo.p, (const double*)p_hi.p, (const double*)G_lo.p, (const double*)G_hi.p,
               spec_scale, o_mid.p, o_rad.p, o_w.p);
        DBuf<int> flag(ni, s);
        launch(kk_nonzero_flag, ni, s, (const double*)o_mid.p, (const double*)o_rad.p, flag.p);
        DBuf<long long> nz(ni, s);
        auto            nz_end = thrust::copy_if(pol, thrust::counting_iterator<long long>(0), thrust::counting_iterator<long long>(ni),
                                                 flag.begin(), nz.begin(), [] __device__(int f) { return f != 0; });
        long long nnz = nz_end - nz.begin();
        if (nnz == 0) continue;
        DBuf<long long> e_pair(nnz, s);
        DBuf<double>    w(nnz, s);
        launch(kk_terms, nnz, s, (const long long*)nz.p, P1, (const int*)d_ch_pc.p + c0, (const long long*)d_pc_pair.p,
               (const double*)o_w.p, e_pair.p, w.p);
        // parallel drop: candidates w <= budget, sorted by (pair, weight), segmented prefix sums
        DBuf<long long> cand(nnz, s);
        double budget = DROP;
        auto ce = thrust::copy_if(pol, thrust::counting_iterator<long long>(0), thrust::counting_iterator<long long>(nnz),
                                  w.begin(), cand.begin(), [budget] __device__(double x) { return x <= budget; });
        long long ncand = ce - cand.begin();
        DBuf<unsigned char> dropped(nnz, s, true);
        if (ncand) {
            DBuf<unsigned long long> key(ncand, s);
            launch(kk_drop_keys, ncand, s, (const long long*)cand.p, (const long long*)e_pair.p, (const double*)w.p, key.p);
            thrust::sort_by_key(pol, key.begin(), key.begin() + ncand, cand.begin());
            DBuf<double>    ws(ncand, s), seg(ncand, s);
            DBuf<long long> ps(ncand, s);
            launch(kk_gather_d, ncand, s, (const long long*)cand.p, (const double*)w.p, ws.p);
            launch(kk_gather_ll, ncand, s, (const long long*)cand.p, (const long long*)e_pair.p, ps.p);
            thrust::inclusive_scan_by_key(pol, ps.begin(), ps.begin() + ncand, ws.begin(), seg.begin());
            launch(kk_mark_drop, ncand, s, (const long long*)cand.p, (const double*)seg.p, budget, dropped.p);
        }
        DBuf<long long> keep(nnz, s);
        auto ke = thrust::copy_if(pol, thrust::counting_iterator<long long>(0), thrust::counting_iterator<long long>(nnz),
                                  dropped.begin(), keep.begin(), [] __device__(unsigned char d) { return d == 0; });
        long long nk = ke - keep.begin();
        DBuf<long long> ep(nk, s);
        DBuf<int>       es(nk, s), el(nk, s), em(nk, s), en(nk, s);
        DBuf<double>    ev(nk, s);
        launch(kk_emit, nk, s, (const long long*)keep.p, (const long long*)nz.p, P1, (const int*)d_ch_pc.p + c0, (const int*)d_ch_lc.p + c0,
               (const long long*)d_pc_pair.p, (const double*)d_pc_z.p, (const int*)d_lc_l.p, (const int*)d_lc_m.p, (const double*)o_mid.p,
               mixed ? (const int*)d_pc_basis.p : (const int*)nullptr, ep.p, es.p, el.p, em.p, en.p, ev.p);
        k_pair.push_back(std::move(ep)); k_side.push_back(std::move(es)); k_l.push_back(std::move(el));
        k_m.push_back(std::move(em)); k_n.push_back(std::move(en)); k_mid.push_back(std::move(ev));
    }
    mark("spectra batches");
    p_lo.release(); p_hi.release(); G_lo.release(); G_hi.release();
    // concatenate kept bond-frame entries
    long long nbond = 0;
    for (auto& b : k_pair) nbond += (long long)b.n;
    DBuf<long long> b_pair(nbond, s);
    DBuf<int>       b_side(nbond, s), b_l(nbond, s), b_m(nbond, s), b_n(nbond, s);
    DBuf<double>    b_mid(nbond, s);
    {
        long long off = 0;
        for (size_t k = 0; k < k_pair.size(); ++k) {
            size_t n = k_pair[k].n;
            TAIL_CUDA(cudaMemcpyAsync(b_pair.p + off, k_pair[k].p, n * 8, cudaMemcpyDeviceToDevice, s));
            TAIL_CUDA(cudaMemcpyAsync(b_side.p + off, k_side[k].p, n * 4, cudaMemcpyDeviceToDevice, s));
            TAIL_CUDA(cudaMemcpyAsync(b_l.p + off, k_l[k].p, n * 4, cudaMemcpyDeviceToDevice, s));
            TAIL_CUDA(cudaMemcpyAsync(b_m.p + off, k_m[k].p, n * 4, cudaMemcpyDeviceToDevice, s));
            TAIL_CUDA(cudaMemcpyAsync(b_n.p + off, k_n[k].p, n * 4, cudaMemcpyDeviceToDevice, s));
            TAIL_CUDA(cudaMemcpyAsync(b_mid.p + off, k_mid[k].p, n * 8, cudaMemcpyDeviceToDevice, s));
            off += (long long)n;
        }
        k_pair.clear(); k_side.clear(); k_l.clear(); k_m.clear(); k_n.clear(); k_mid.clear();
    }
    mark("concat");
    TAIL_CUDA(cudaStreamSynchronize(s));
    tm.spectra_ms = ms_since(t);
    t = Clock::now();

    // rotation degree: the largest bond-frame channel degree present (2 l_max + D for the tail's models),
    // not the table maximum 2 LMAX + 18 the certified path needs; sphere rule exact for it, cached
    // (the layouts list rows up to the table maximum, so the bound is taken over the bond-frame entries
    // the spectra stage kept, b_l, not over every listed channel)
    int LR = nbond ? thrust::reduce(pol, b_l.begin(), b_l.end(), 0, thrust::maximum<int>()) : 0;
    LR = std::min(LR, LMR);
    const SphereRule& SR = sphere_for(LR, s);
    if (std::getenv("FT_TAIL_PROFILE")) std::fprintf(stderr, "  tail rotation degree %d (sphere nodes %d, rotations %zu)\n", LR, SR.np, (size_t)na * (na - 1));
    // ---- lab rotations: E for every ordered atom pair (X, X'), Q d^ = +z with d = pos[X] - pos[X'] -----
    std::vector<std::pair<int, int>> opairs;
    std::vector<int>                 ident;
    std::vector<double>              Qflat;
    std::map<std::pair<int, int>, int> oidx;
    for (int X = 0; X < na; ++X)
        for (int Xp = 0; Xp < na; ++Xp)
            if (X != Xp) {
                oidx[{X, Xp}] = (int)opairs.size();
                opairs.emplace_back(X, Xp);
                Mat3 Q = bond_rotation(C[X].x - C[Xp].x, C[X].y - C[Xp].y, C[X].z - C[Xp].z);
                ident.push_back(is_identity(Q) ? 1 : 0);
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) Qflat.push_back(Q[i][j]);
            }
    const int nrot = (int)opairs.size(), WR = 2 * LR + 1;
    DBuf<double> Erot((size_t)nrot * (LR + 1) * WR * WR, s);
    {
        // rotated nodes Q_j u for every rotation, then Y^ref there in one launch
        const std::vector<double>& sph = SR.dirs;
        std::vector<double> rotpts((size_t)nrot * SR.np * 3);
        for (int j = 0; j < nrot; ++j)
            for (int p = 0; p < SR.np; ++p)
                for (int i = 0; i < 3; ++i) {
                    double v = 0;
                    for (int k = 0; k < 3; ++k) v += sph[p * 3 + k] * Qflat[j * 9 + i * 3 + k];
                    rotpts[((size_t)j * SR.np + p) * 3 + i] = v;
                }
        DBuf<double> dpts(rotpts, s);
        DBuf<double> YB((size_t)(LR + 1) * (LR + 1) * nrot * SR.np, s);
        launch(k_refharm, (long long)nrot * SR.np, s, LR, (const double*)dpts.p, YB.p);
        DBuf<int> did(ident, s);
        launch(kk_rotations, (long long)Erot.n, s, LR, SR.np, nrot, (const double*)SR.YA.p, (const double*)SR.w_d.p,
               (const double*)YB.p, (const int*)did.p, Erot.p);
    }
    // pairs in packed order: (atom a <= b of the pair), then orbital indices (host, O(P log P))
    std::vector<long long> gi(Pn), gj(Pn);
    for (long long p = 0; p < Pn; ++p) {
        long long a = uorb_g[want_i[p]], b = uorb_g[want_j[p]];
        gi[p] = std::min(a, b); gj[p] = std::max(a, b);
    }
    std::vector<int> pa0(Pn), pa1(Pn);
    for (long long p = 0; p < Pn; ++p) {
        int a = shells[orbital[gi[p]].first].atom, b = shells[orbital[gj[p]].first].atom;
        pa0[p] = std::min(a, b); pa1[p] = std::max(a, b);
    }
    std::vector<long long> ord(Pn);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](long long x, long long y) {
        return std::make_tuple(pa0[x], pa1[x], gi[x], gj[x]) < std::make_tuple(pa0[y], pa1[y], gi[y], gj[y]);
    });
    std::vector<long long> inv(Pn);
    for (long long k = 0; k < Pn; ++k) inv[ord[k]] = k;
    std::vector<int> spa0(Pn), spa1(Pn);
    for (long long k = 0; k < Pn; ++k) { spa0[k] = pa0[ord[k]]; spa1[k] = pa1[ord[k]]; }
    // bond-frame entries -> lab, on the device: groups (pair, side, n, l) by one sort; each sub-job
    // (A, B) uses the rotation of (B, A)
    std::vector<int> pair_job(Pn);
    for (long long q = 0; q < Pn; ++q) pair_job[q] = ush[uorb[want_i[q]].first].sub;
    std::vector<int> job_rot(nsub), job_A(nsub), job_B(nsub);
    for (int js = 0; js < nsub; ++js) {
        job_rot[js] = oidx[{sub_atoms[js].second, sub_atoms[js].first}];
        job_A[js] = sub_atoms[js].first; job_B[js] = sub_atoms[js].second;
    }
    DBuf<long long> d_inv(inv, s);
    DBuf<long long> lab_pair;
    DBuf<int>       lab_atom, lab_l, lab_m, lab_n;
    DBuf<double>    lab_v;
    long long       nlab = 0;
    if (nbond) {
        DBuf<long long> code(nbond, s), order(nbond, s);
        launch(kk_bond_code, nbond, s, (const long long*)b_pair.p, (const int*)b_side.p, (const int*)b_n.p, (const int*)b_l.p,
               mixed ? 2 * P1 : P1, code.p);
        thrust::sequence(pol, order.begin(), order.end());
        thrust::sort_by_key(pol, code.begin(), code.end(), order.begin());
        DBuf<int> flag(nbond, s);
        launch(kk_change_flags, nbond, s, (const long long*)code.p, flag.p);
        DBuf<long long> seg(nbond + 1, s);
        auto se = thrust::copy_if(pol, thrust::counting_iterator<long long>(0), thrust::counting_iterator<long long>(nbond),
                                  flag.begin(), seg.begin(), [] __device__(int f) { return f != 0; });
        long long ng = se - seg.begin();
        TAIL_CUDA(cudaMemcpyAsync(seg.p + ng, &nbond, sizeof(long long), cudaMemcpyHostToDevice, s));
        DBuf<int> dpj(pair_job, s), djr(job_rot, s), dja(job_A, s), djb(job_B, s);
        DBuf<int> g_l(ng, s), g_rot(ng, s), g_atom(ng, s), g_n(ng, s);
        DBuf<long long> g_pair(ng, s);
        launch(kk_group_attrs, ng, s, (const long long*)seg.p, (const long long*)order.p, (const long long*)b_pair.p, (const int*)b_side.p,
               (const int*)b_l.p, (const int*)b_n.p, (const int*)dpj.p, (const int*)djr.p, (const int*)dja.p, (const int*)djb.p,
               g_l.p, g_rot.p, g_pair.p, g_atom.p, g_n.p);
        DBuf<int>    e_mu(nbond, s);
        DBuf<double> e_x(nbond, s);
        launch(kk_gather_i, nbond, s, (const long long*)order.p, (const int*)b_m.p, e_mu.p);
        launch(kk_gather_d, nbond, s, (const long long*)order.p, (const double*)b_mid.p, e_x.p);
        // compact output offsets: sum of (2 l + 1)
        DBuf<long long> off(ng + 1, s);
        thrust::transform(pol, g_l.begin(), g_l.end(), off.begin(), [] __device__(int l) { return (long long)(2 * l + 1); });
        thrust::exclusive_scan(pol, off.begin(), off.begin() + ng + 1, off.begin());
        long long ny = 0;
        TAIL_CUDA(cudaMemcpyAsync(&ny, off.p + ng, sizeof(long long), cudaMemcpyDeviceToHost, s));
        TAIL_CUDA(cudaStreamSynchronize(s));
        DBuf<double> Y(ny, s);
        launch(kk_rotate_compact, ng, s, LR, (const long long*)seg.p, (const int*)g_l.p, (const int*)g_rot.p, (const long long*)off.p,
               (const int*)e_mu.p, (const double*)e_x.p, (const double*)Erot.p, Y.p);
        DBuf<int> yf(ny, s);
        launch(kk_nonzero_d, ny, s, (const double*)Y.p, yf.p);
        DBuf<long long> yi(ny, s);
        auto ye = thrust::copy_if(pol, thrust::counting_iterator<long long>(0), thrust::counting_iterator<long long>(ny),
                                  yf.begin(), yi.begin(), [] __device__(int f) { return f != 0; });
        nlab = ye - yi.begin();
        lab_pair = DBuf<long long>(nlab, s); lab_atom = DBuf<int>(nlab, s); lab_l = DBuf<int>(nlab, s);
        lab_m = DBuf<int>(nlab, s); lab_n = DBuf<int>(nlab, s); lab_v = DBuf<double>(nlab, s);
        launch(kk_lab_emit, nlab, s, (const long long*)yi.p, (const long long*)off.p, ng, (const int*)g_l.p, (const long long*)g_pair.p,
               (const int*)g_atom.p, (const int*)g_n.p, (const double*)Y.p, (const long long*)d_inv.p, lab_pair.p, lab_atom.p,
               lab_l.p, lab_m.p, lab_n.p, lab_v.p);
    }
    b_pair.release(); b_side.release(); b_l.release(); b_m.release(); b_n.release(); b_mid.release();
    TAIL_CUDA(cudaStreamSynchronize(s));
    tm.rotate_ms = ms_since(t);
    tm.n_lab_entries = (size_t)nlab;
    t = Clock::now();
    tm.n_pairs = (size_t)Pn;

    // ---- keys per atom (device) ------------------------------------------------------------
    int lmax_ch = 0, nmax = 0;
    if (nlab) {
        lmax_ch = thrust::reduce(pol, lab_l.begin(), lab_l.end(), 0, thrust::maximum<int>());
        const int P1n = P + 1;  // labels n + b P1 (mixed series): the power is the label mod P1
        nmax = thrust::transform_reduce(pol, lab_n.begin(), lab_n.end(), [P1n] __device__(int v) -> int { return v % P1n; }, 0,
                                        thrust::maximum<int>());
    }
    const int smax = 2 * nmax, LM = lmax_ch;
    const long long NP1 = mixed ? 2 * (P + 1) : P + 1;  // key code: room for the basis label (mixed series)
    DBuf<long long> full(nlab, s);
    launch(kk_full_code, nlab, s, (const int*)lab_atom.p, (const int*)lab_l.p, (const int*)lab_m.p, (const int*)lab_n.p, NP1, full.p);
    DBuf<long long> ukd(nlab, s);
    TAIL_CUDA(cudaMemcpyAsync(ukd.p, full.p, nlab * 8, cudaMemcpyDeviceToDevice, s));
    thrust::sort(pol, ukd.begin(), ukd.end());
    const long long KT = thrust::unique(pol, ukd.begin(), ukd.end()) - ukd.begin();
    tm.n_keys = (size_t)KT;
    DBuf<long long> e_key(nlab, s);
    thrust::lower_bound(pol, ukd.begin(), ukd.begin() + KT, full.begin(), full.end(), e_key.begin());
    full.release();
    DBuf<int> d_uk_l(KT, s), d_uk_m(KT, s), d_uk_n(KT, s), d_uk_atom(KT, s);
    launch(kk_decode_keys, KT, s, (const long long*)ukd.p, NP1, d_uk_atom.p, d_uk_l.p, d_uk_m.p, d_uk_n.p);
    ukd.release();
    std::vector<int> uk_atom(KT);
    if (KT) {
        TAIL_CUDA(cudaMemcpyAsync(uk_atom.data(), d_uk_atom.p, KT * 4, cudaMemcpyDeviceToHost, s));
        TAIL_CUDA(cudaStreamSynchronize(s));
    }
    std::vector<long long> a_start(na), a_end(na), k_atom(na);
    for (int X = 0; X < na; ++X) {
        a_start[X] = std::lower_bound(uk_atom.begin(), uk_atom.end(), X) - uk_atom.begin();
        a_end[X] = std::upper_bound(uk_atom.begin(), uk_atom.end(), X) - uk_atom.begin();
        k_atom[X] = a_end[X] - a_start[X];
    }
    // entries sorted by pair (stable): es_* on the device
    DBuf<long long> eo(nlab, s), es_pair(nlab, s), es_key(nlab, s);
    thrust::sequence(pol, eo.begin(), eo.end());
    {
        DBuf<long long> kp(nlab, s);
        TAIL_CUDA(cudaMemcpyAsync(kp.p, lab_pair.p, nlab * 8, cudaMemcpyDeviceToDevice, s));
        thrust::stable_sort_by_key(pol, kp.begin(), kp.end(), eo.begin());
        TAIL_CUDA(cudaMemcpyAsync(es_pair.p, kp.p, nlab * 8, cudaMemcpyDeviceToDevice, s));
    }
    DBuf<double> es_v(nlab, s);
    DBuf<int>    es_atom(nlab, s);
    launch(kk_gather_ll, nlab, s, (const long long*)eo.p, (const long long*)e_key.p, es_key.p);
    launch(kk_gather_d, nlab, s, (const long long*)eo.p, (const double*)lab_v.p, es_v.p);
    launch(kk_gather_i, nlab, s, (const long long*)eo.p, (const int*)lab_atom.p, es_atom.p);
    eo.release(); e_key.release();
    lab_pair.release(); lab_atom.release(); lab_l.release(); lab_m.release(); lab_n.release(); lab_v.release();
    // dense per-atom coefficient blocks Bm[X] (rows: pairs touching X, ascending; columns: keys of X), one buffer
    std::vector<std::vector<long long>> rows_of(na);
    std::vector<long long> posA(Pn), posB(Pn, -1);
    for (long long p = 0; p < Pn; ++p) {
        posA[p] = (long long)rows_of[spa0[p]].size(); rows_of[spa0[p]].push_back(p);
        if (spa1[p] != spa0[p]) { posB[p] = (long long)rows_of[spa1[p]].size(); rows_of[spa1[p]].push_back(p); }
    }
    std::vector<long long> bm_off(na + 1, 0);
    for (int X = 0; X < na; ++X) bm_off[X + 1] = bm_off[X] + (long long)rows_of[X].size() * k_atom[X];
    std::vector<DBuf<long long>> rows_dev;  // every atom's pair list on the device, uploaded once
    for (int X = 0; X < na; ++X) rows_dev.emplace_back(rows_of[X], s);
    DBuf<double> Bm_all(bm_off[na], s, true);
    {
        DBuf<int>       d_spa0(spa0, s);
        DBuf<long long> d_posA(posA, s), d_posB(posB, s), d_ast(a_start, s), d_kat(k_atom, s), d_bmo(bm_off, s);
        launch(kk_scatter_bm, nlab, s, (const long long*)es_pair.p, (const long long*)es_key.p, (const int*)es_atom.p,
               (const double*)es_v.p, (const int*)d_spa0.p, (const long long*)d_posA.p, (const long long*)d_posB.p,
               (const long long*)d_ast.p, (const long long*)d_kat.p, (const long long*)d_bmo.p, Bm_all.p);
    }
    es_atom.release();
    // column batches of consecutive atoms
    long long rk_max = 1;
    for (int a = 0; a < na; ++a) for (int b = a; b < na; ++b) rk_max = std::max(rk_max, k_atom[a] + k_atom[b]);
    long long cols_per_batch = std::max(*std::max_element(k_atom.begin(), k_atom.end()), (long long)(opt.hgen_budget / rk_max));
    std::vector<std::vector<int>> batches;
    {
        std::vector<int> cur; long long cur_n = 0;
        for (int X = 0; X < na; ++X) {
            if (!cur.empty() && cur_n + k_atom[X] > cols_per_batch) { batches.push_back(cur); cur.clear(); cur_n = 0; }
            cur.push_back(X); cur_n += k_atom[X];
        }
        if (!cur.empty()) batches.push_back(cur);
    }
    // rotations repacked at the channel degree LM (k_hgen2 layout), zero radii
    const int WL = 2 * LM + 1;
    DBuf<double> Ek((size_t)nrot * (LM + 1) * WL * WL, s), Ekr((size_t)nrot * (LM + 1), s, true);
    launch(kk_repack_E, (long long)Ek.n, s, LR, LM, (const double*)Erot.p, Ek.p);
    Erot.release();
    // coupling combos for LM (pipeline.Couplings): cid[l][l'][|mu|], ptr, L, weights, csign, row
    std::vector<int>       cid((size_t)(LM + 1) * (LM + 1) * (LM + 1), -1), cL, crow, csign;
    std::vector<long long> cptr{0};
    std::vector<double>    cw;
    {
        size_t gk = 0, ng = gaunt_ilm.size() / 4;
        int    combos = 0;
        for (int l = 0; l <= LM; ++l)
            for (int lp = 0; lp <= LM; ++lp)
                for (int mu = 0; mu <= std::min(l, lp); ++mu) {
                    // the exported list is in (l, l', mu, L) loop order over l, l' <= GL
                    while (gk < ng && std::make_tuple(gaunt_ilm[gk * 4], gaunt_ilm[gk * 4 + 1], gaunt_ilm[gk * 4 + 2]) < std::make_tuple(l, lp, mu)) ++gk;
                    size_t g0 = gk;
                    while (gk < ng && gaunt_ilm[gk * 4] == l && gaunt_ilm[gk * 4 + 1] == lp && gaunt_ilm[gk * 4 + 2] == mu) {
                        cL.push_back(gaunt_ilm[gk * 4 + 3]); crow.push_back(gaunt_ilm[gk * 4 + 3]);
                        cw.push_back(gaunt_w[gk * 2]); cw.push_back(gaunt_w[gk * 2 + 1]);
                        ++gk;
                    }
                    if (gk == g0) continue;
                    cid[((size_t)l * (LM + 1) + lp) * (LM + 1) + mu] = combos++;
                    cptr.push_back((long long)cL.size());
                    csign.push_back(1);
                }
        // reset scan for the next l when l' wraps (list is sorted, scanning resumes correctly)
        (void)gk;
    }
    const int ncombo = (int)csign.size();
    DBuf<int>       d_cid(cid, s), d_cL(cL, s), d_crow(crow, s), d_csign(csign, s);
    DBuf<long long> d_cptr(cptr, s);
    DBuf<double>    d_cw(cw, s);
    std::vector<int> Ls(2 * LM + 1);
    std::iota(Ls.begin(), Ls.end(), 0);
    DBuf<int> d_Ls(Ls, s);
    // every distance's coupling tables at once (batched launches, before the wait): distance -> slot
    std::map<double, long long> coup_slot;
    for (int a = 0; a < na; ++a)
        for (int b = 0; b < na; ++b)
            if (a != b) coup_slot.emplace(dist(a, b), 0);
    const long long nd = (long long)coup_slot.size();
    std::vector<double> ds_h;
    for (auto& [d, slot] : coup_slot) {
        slot = (long long)ds_h.size();
        ds_h.push_back(d);
        if (K * d < 8) throw std::runtime_error("tail: K * distance < 8");
    }
    // one table set: plain (cs = 0: kk_kboxes_b at scale K) or shifted (k_kboxes_bs at U, which also needs
    // the moments of its c / u re-expansion), total powers 0..sm
    const int Lmx_c = 2 * LM, n_first_c = 2;
    auto build_tables = [&](double scale, double cs, int sm, DBuf<double>& Cm_out, DBuf<double>& Cr_out) {
        const int       nm_c = sm + Lmx_c + 2 + (cs > 0 ? 400 : 0) - n_first_c + 1;
        const long long per_kb = (long long)Ls.size() * (sm + 1), per_cp = (long long)ncombo * (sm + 1);
        Cm_out = DBuf<double>(nd * per_cp, s); Cr_out = DBuf<double>(nd * per_cp, s);
        if (!nd) return per_cp;
        std::vector<double> xs_h(ds_h.size());
        for (size_t k = 0; k < ds_h.size(); ++k) xs_h[k] = scale * ds_h[k];
        DBuf<double> d_xs(xs_h, s), d_ds(ds_h, s);
        DBuf<double> mom(nd * 4 * nm_c, s);
        DBuf<int>    mflag(nd * nm_c, s, true);
        launch(kk_moment_b, nd * nm_c, s, nm_c, n_first_c, (const double*)d_xs.p, 2e-17, 256, mom.p, mflag.p);
        DBuf<double> kb_lo(nd * per_kb, s), kb_hi(nd * per_kb, s);
        if (cs > 0) {
            DBuf<double> d_us(std::vector<double>(nd, scale), s);
            DBuf<int>    kflag(nd * per_kb, s, true);
            launch(k_kboxes_bs, nd * per_kb, s, per_kb, nm_c, sm, (const int*)d_Ls.p, (const long long*)d_bp_ptr.p,
                   (const int*)d_bp_e.p, (const double*)d_bp_ab.p, (const double*)mom.p, n_first_c, (const double*)d_us.p, cs,
                   (const double*)d_ds.p, kb_lo.p, kb_hi.p, kflag.p);
            auto kf = kflag.host();
            if (std::any_of(kf.begin(), kf.end(), [](int v) { return v != 0; }))
                throw std::runtime_error("tail: shifted kernel boxes failed (moments too short)");
        } else
            launch(kk_kboxes_b, nd * per_kb, s, per_kb, nm_c, sm, (const int*)d_Ls.p, (const long long*)d_bp_ptr.p, (const int*)d_bp_e.p,
                   (const double*)d_bp_ab.p, (const double*)mom.p, n_first_c, scale, (const double*)d_ds.p, kb_lo.p, kb_hi.p);
        launch(kk_couple_b, nd * per_cp, s, per_cp, per_kb, sm, (const long long*)d_cptr.p, (const int*)d_cL.p, (const double*)d_cw.p,
               (const int*)d_csign.p, (const int*)d_crow.p, (const double*)kb_lo.p, (const double*)kb_hi.p, sm, Cm_out.p, Cr_out.p);
        auto mf = mflag.host();
        if (std::any_of(mf.begin(), mf.end(), [](int v) { return v != 0; })) throw std::runtime_error("tail: oscillatory moment failed");
        return per_cp;
    };
    // plain jobs: one plain set (K); all-shifted (FT_TAIL_MIXED=0): one shifted set (U); mixed: the plain set
    // plus a shifted one extended by SHIFT_EXT powers for the plain-to-shifted re-expansion sums
    const int SHIFT_EXT = 256, smax1 = mixed ? smax + SHIFT_EXT : smax;
    DBuf<double> Cm_all, Cr_all, Cm1_all, Cr1_all;
    const long long per_cp = build_tables(mixed || shift == 0 ? K : U, mixed ? 0.0 : shift, smax, Cm_all, Cr_all);
    const long long per_cp1 = mixed ? build_tables(U, shift, smax1, Cm1_all, Cr1_all) : 0;
    auto table = [&](double d) -> std::pair<double*, double*> {
        auto it = coup_slot.find(d);
        if (it == coup_slot.end()) throw std::runtime_error("tail: coupling table for an unknown distance");
        return {Cm_all.p + it->second * per_cp, Cr_all.p + it->second * per_cp};
    };
    auto table1 = [&](double d) -> double* { return Cm1_all.p + coup_slot.at(d) * per_cp1; };
    const double t8m = 8.0 * U, t8r = 0.0;  // same centre: 8 int_K^inf x^s dk = 8 U / (s - 1)
    // groups of pairs sharing (atom a, atom b)
    std::vector<long long> g_start, g_end;
    for (long long p = 0; p < Pn; ++p)
        if (p == 0 || spa0[p] != spa0[p - 1] || spa1[p] != spa1[p - 1]) { if (p) g_end.push_back(p); g_start.push_back(p); }
    g_end.push_back(Pn);
    // entry range of every group (device lower_bound over the pair-sorted entries)
    std::vector<long long> ge_lo(g_start.size()), ge_hi(g_start.size());
    if (!g_start.empty()) {
        DBuf<long long> q0(g_start, s), q1(g_end, s), r0(g_start.size(), s), r1(g_start.size(), s);
        thrust::lower_bound(pol, es_pair.begin(), es_pair.end(), q0.begin(), q0.end(), r0.begin());
        thrust::lower_bound(pol, es_pair.begin(), es_pair.end(), q1.begin(), q1.end(), r1.begin());
        ge_lo = r0.host(); ge_hi = r1.host();
    }
    // per-batch column key arrays
    struct Bat { std::vector<int> atoms; long long c0, c1; };
    std::vector<Bat> BAT;
    for (auto& b : batches) BAT.push_back({b, a_start[b.front()], a_end[b.back()]});

    // ---- contraction by row group and row chunk; packed output ---------------------------------
    TAIL_CUDA(cudaStreamSynchronize(s));
    tm.keys_ms = ms_since(t);
    if (opt.wait_before_contraction) {
        auto tw = Clock::now();
        opt.wait_before_contraction();
        tm.wait_ms = ms_since(tw);
    }
    t = Clock::now();
    const long long Mtot = Pn;
    double out_ms = 0;
    double* pinned = nullptr;
    size_t  pinned_n = 0;
    for (size_t gi_ = 0; gi_ < g_start.size(); ++gi_) {
        long long g0 = g_start[gi_], g1 = g_end[gi_];
        int a0 = spa0[g0], a1 = spa1[g0];
        // entries of the group's rows (device): their keys rk (sorted unique) and dense Am
        long long e0 = ge_lo[gi_], e1 = ge_hi[gi_], ne = e1 - e0;
        DBuf<long long> rk(std::max<long long>(ne, 1), s);
        if (ne) TAIL_CUDA(cudaMemcpyAsync(rk.p, es_key.p + e0, ne * 8, cudaMemcpyDeviceToDevice, s));
        thrust::sort(pol, rk.begin(), rk.begin() + ne);
        const long long nrk = ne ? thrust::unique(pol, rk.begin(), rk.begin() + ne) - rk.begin() : 0;
        DBuf<int> d_rl(std::max<long long>(nrk, 1), s), d_rm(std::max<long long>(nrk, 1), s), d_rn(std::max<long long>(nrk, 1), s),
            d_rside(std::max<long long>(nrk, 1), s);
        launch(kk_row_keys, nrk, s, (const long long*)rk.p, (const int*)d_uk_l.p, (const int*)d_uk_m.p, (const int*)d_uk_n.p,
               (const int*)d_uk_atom.p, a0, d_rl.p, d_rm.p, d_rn.p, d_rside.p);
        DBuf<double> Am_g((size_t)(g1 - g0) * std::max<long long>(nrk, 1), s, true);
        if (ne) {
            DBuf<long long> colk(ne, s);
            thrust::lower_bound(pol, rk.begin(), rk.begin() + nrk, thrust::device_pointer_cast(es_key.p + e0),
                                thrust::device_pointer_cast(es_key.p + e1), colk.begin());
            launch(kk_am_scatter, ne, s, (const long long*)es_pair.p + e0, g0, (const long long*)colk.p, (const double*)es_v.p + e0,
                   (int)nrk, Am_g.p);
        }
        // pointer tables (group_pointers): E / erad / Cm / Cr per (row side, column atom)
        int atoms_[2] = {a0, a1 != a0 ? a1 : -1};
        std::vector<long long> tE(2 * na, 0), tR(2 * na, 0), tM(2 * na, 0), tC(2 * na, 0), tM1(2 * na, 0);
        size_t e_stride = (size_t)(LM + 1) * WL * WL, r_stride = (size_t)(LM + 1);
        for (int sd = 0; sd < 2; ++sd) {
            int ra = atoms_[sd];
            if (ra < 0) continue;
            for (int X = 0; X < na; ++X) {
                if (X == ra) continue;
                auto [cm, cr] = table(dist(ra, X));
                int j = oidx[{ra, X}];
                tE[sd * na + X] = (long long)(Ek.p + j * e_stride);
                tR[sd * na + X] = (long long)(Ekr.p + j * r_stride);
                tM[sd * na + X] = (long long)cm;
                tC[sd * na + X] = (long long)cr;
                if (mixed) tM1[sd * na + X] = (long long)table1(dist(ra, X));
            }
        }
        DBuf<long long> d_tE(tE, s), d_tR(tR, s), d_tM(tM, s), d_tC(tC, s), d_tM1(tM1, s);
        int a1k = atoms_[1] >= 0 ? atoms_[1] : atoms_[0];
        double rb = opt.row_budget;
        if (const char* e = std::getenv("FT_TAIL_ROW_BUDGET")) rb = std::atof(e);  // experiments
        long long step = std::max<long long>(1, (long long)(rb / std::max<long long>(Mtot - g0, 1)));
        for (long long r0 = 0; r0 < g1 - g0; r0 += step) {
            long long p0 = g0 + r0, p1 = std::min(g1, p0 + step), n = p1 - p0, W = Mtot - p0;
            DBuf<double> V((size_t)n * W, s, true);
            DBuf<double> T_buf;
            const double* Am = Am_g.p + (size_t)r0 * nrk;
            const double one = 1.0, zero = 0.0;
            for (auto& bt : BAT) {
                long long ncol = bt.c1 - bt.c0;
                if (ncol == 0 || nrk == 0) continue;
                DBuf<double> Hm((size_t)nrk * ncol, s), Hr((size_t)nrk * ncol, s);
                if (mixed)
                    launch(kk_hgen_mixed, nrk * ncol, s, (int)ncol, (const int*)d_rl.p, (const int*)d_rm.p, (const int*)d_rn.p,
                           (const int*)d_rside.p, (const int*)d_uk_l.p + bt.c0, (const int*)d_uk_m.p + bt.c0,
                           (const int*)d_uk_n.p + bt.c0, (const int*)d_uk_atom.p + bt.c0, atoms_[0], a1k, na,
                           (const long long*)d_tE.p, (const long long*)d_tR.p, (const long long*)d_tM.p, (const long long*)d_tM1.p,
                           (const int*)d_cid.p, LM, smax, smax1, P + 1, K, U, shift / U, Hm.p, Hr.p);
                else
                    launch(k_hgen2, nrk * ncol, s, (int)ncol, (const int*)d_rl.p, (const int*)d_rm.p, (const int*)d_rn.p, (const int*)d_rside.p,
                           (const int*)d_uk_l.p + bt.c0, (const int*)d_uk_m.p + bt.c0, (const int*)d_uk_n.p + bt.c0,
                           (const int*)d_uk_atom.p + bt.c0, atoms_[0], a1k, na, (const long long*)d_tE.p, (const long long*)d_tR.p,
                           (const long long*)d_tM.p, (const long long*)d_tC.p, (const int*)d_cid.p, LM, smax, t8m, t8r, Hm.p, Hr.p);
                Hr.release();
                DBuf<double> G1((size_t)n * ncol, s);
                // G1 (n x ncol) = Am (n x nrk) Hm (nrk x ncol), row-major
                {
                    KProf kp_g1("dgemm_AH", s);
                    TAIL_BLAS(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, (int)ncol, (int)n, (int)nrk, &one, Hm.p, (int)ncol, Am, (int)nrk,
                                          &zero, G1.p, (int)ncol));
                }
                for (int X : bt.atoms) {
                    const auto& rows = rows_of[X];
                    long long c = std::lower_bound(rows.begin(), rows.end(), p0) - rows.begin();
                    long long nX = (long long)rows.size() - c, kX = k_atom[X];
                    if (nX <= 0 || kX == 0) continue;
                    if (T_buf.n < (size_t)n * nX) T_buf = DBuf<double>((size_t)n * nX, s);
                    double* Tp = T_buf.p;
                    // T (n x nX) = G1[:, a_start[X]-c0 : +kX] (row stride ncol) . Bm[X][c:]^T
                    {
                        KProf kp_g2("dgemm_GB", s);
                        TAIL_BLAS(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)nX, (int)n, (int)kX, &one, Bm_all.p + bm_off[X] + (size_t)c * kX,
                                              (int)kX, G1.p + (a_start[X] - bt.c0), (int)ncol, &zero, Tp, (int)nX));
                    }
                    // V[:, rows[c:] - p0] += T
                    launch(kk_scatter_add_rows, n * nX, s, (int)nX, (const double*)Tp, (const long long*)rows_dev[X].p + c, p0,
                           (int)W, V.p);
                }
            }
            // packed rows p0..p1-1: local row i keeps columns i..W-1
            auto to = Clock::now();
            std::vector<long long> row_off(n + 1, 0);
            for (long long i = 0; i < n; ++i) row_off[i + 1] = row_off[i] + (W - i);
            long long cnt = row_off[n];
            DBuf<long long> d_ro(row_off, s);
            DBuf<double>    packed(cnt, s);
            launch(kk_pack, cnt, s, (int)W, (const long long*)d_ro.p, (int)n, (const double*)V.p, packed.p);
            size_t offset = (size_t)p0 * (2 * Mtot - p0 + 1) / 2;
            if (opt.device_sink) {
                opt.device_sink(offset, packed.p, (size_t)cnt, s);
            } else {
                if ((size_t)cnt > pinned_n) {
                    if (pinned) cudaFreeHost(pinned);
                    pinned_n = (size_t)cnt;
                    TAIL_CUDA(cudaMallocHost((void**)&pinned, pinned_n * sizeof(double)));
                }
                TAIL_CUDA(cudaMemcpyAsync(pinned, packed.p, cnt * sizeof(double), cudaMemcpyDeviceToHost, s));
                TAIL_CUDA(cudaStreamSynchronize(s));
                sink(offset, pinned, (size_t)cnt);
            }
            out_ms += ms_since(to);
        }
    }
    if (pinned) cudaFreeHost(pinned);
    TAIL_CUDA(cudaStreamSynchronize(s));
    tm.contract_ms = ms_since(t) - out_ms;
    tm.output_ms = out_ms;
    tm.total_ms = ms_since(t_all);
    kprof_report();
    return tm;
}

namespace {
__global__ void kk_add(long long n, double* dst, const double* src) { ITEMS(i, n) dst[i] += src[i]; }
}  // namespace

void device_add(double* dst, const double* src, size_t n, cudaStream_t stream) {
    launch(kk_add, (long long)n, stream, dst, src);
}

TailModel::TailModel(const std::string& tables_path) : impl_(std::make_unique<Impl>(tables_path)) {}
TailModel::~TailModel() = default;
Timings TailModel::run(const std::vector<Center>& c, const std::vector<OrbitalIn>& o, const Options& opt, const RangeSink& sink) {
    struct Trim {  // give the run's pooled memory back once its frees have completed
        cudaStream_t s;
        ~Trim() { cudaStreamSynchronize(s); cudaMemPoolTrimTo(tail_pool(), 0); }
    } trim{impl_->stream};
    return impl_->run(c, o, opt, sink);
}

}  // namespace ft_tail
