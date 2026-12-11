// Interval arithmetic for the certified tail kernels (CUDA via NVRTC, or plain C++).
//
// CUDA: directed-rounding intrinsics (__dadd_rd, __dmul_ru, ...), so every bound is the
// correctly rounded endpoint (handoff section 16). Host C++ build (used only to check the
// kernels against the Python reference on a machine without a GPU): nearest-rounded op
// followed by nextafter outward, exactly what the Python reference does; never tighter.
// FLOAT_ONLY: the same code with plain round-to-nearest scalars (hi = lo, no outward
// rounding): used ONLY to time "building the tail" without the certificate.
#pragma once

#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define DEV __device__ __forceinline__
#define KERNEL extern "C" __global__
#define ITEMS(i, n) for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < (n); \
                         i += (long long)blockDim.x * gridDim.x)
#define INF_D __longlong_as_double(0x7ff0000000000000LL)
#if !defined(FLOAT_ONLY)
DEV double add_dn(double a, double b) { return __dadd_rd(a, b); }
DEV double add_up(double a, double b) { return __dadd_ru(a, b); }
DEV double mul_dn(double a, double b) { return __dmul_rd(a, b); }
DEV double mul_up(double a, double b) { return __dmul_ru(a, b); }
DEV double div_dn(double a, double b) { return __ddiv_rd(a, b); }
DEV double div_up(double a, double b) { return __ddiv_ru(a, b); }
DEV double sqrt_dn(double a) { return __dsqrt_rd(a); }
DEV double sqrt_up(double a) { return __dsqrt_ru(a); }
#endif
DEV double nxt_dn(double x) { return nextafter(x, -INF_D); }
DEV double nxt_up(double x) { return nextafter(x, INF_D); }
DEV double dmin(double a, double b) { return fmin(a, b); }
DEV double dmax(double a, double b) { return fmax(a, b); }
#else
#include <cmath>
#include <cstdint>
#define DEV static inline
#define KERNEL extern "C"
#define ITEMS(i, n) for (long long i = 0; i < (n); ++i)
#define INF_D (__builtin_inf())
DEV double nxt_dn(double x) { return std::nextafter(x, -INF_D); }
DEV double nxt_up(double x) { return std::nextafter(x, INF_D); }
#if !defined(FLOAT_ONLY)
DEV double add_dn(double a, double b) { return nxt_dn(a + b); }
DEV double add_up(double a, double b) { return nxt_up(a + b); }
DEV double mul_dn(double a, double b) { return nxt_dn(a * b); }
DEV double mul_up(double a, double b) { return nxt_up(a * b); }
DEV double div_dn(double a, double b) { return nxt_dn(a / b); }
DEV double div_up(double a, double b) { return nxt_up(a / b); }
DEV double sqrt_dn(double a) { return nxt_dn(std::sqrt(a)); }
DEV double sqrt_up(double a) { return nxt_up(std::sqrt(a)); }
#endif
DEV double dmin(double a, double b) { return std::fmin(a, b); }
DEV double dmax(double a, double b) { return std::fmax(a, b); }
using std::fabs; using std::sqrt; using std::isfinite; using std::frexp; using std::ldexp; using std::rint;
#endif

#if defined(FLOAT_ONLY)
DEV double add_dn(double a, double b) { return a + b; }
DEV double add_up(double a, double b) { return a + b; }
DEV double mul_dn(double a, double b) { return a * b; }
DEV double mul_up(double a, double b) { return a * b; }
DEV double div_dn(double a, double b) { return a / b; }
DEV double div_up(double a, double b) { return a / b; }
DEV double sqrt_dn(double a) { return sqrt(a); }
DEV double sqrt_up(double a) { return sqrt(a); }
#endif
DEV double sub_dn(double a, double b) { return add_dn(a, -b); }
DEV double sub_up(double a, double b) { return add_up(a, -b); }

struct Iv { double lo, hi; };

DEV Iv iv(double lo, double hi) { Iv r; r.lo = lo; r.hi = hi; return r; }
DEV Iv ex(double x) { return iv(x, x); }
// I.input: a positive binary64 input widened by its neighbours (reference semantics).
DEV Iv inp(double x) {
#if defined(FLOAT_ONLY)
  return ex(x);
#else
  return iv(nxt_dn(x), nxt_up(x));
#endif
}
DEV Iv add(Iv a, Iv b) {
#if defined(FLOAT_ONLY)
  return ex(a.lo + b.lo);
#else
  return iv(add_dn(a.lo, b.lo), add_up(a.hi, b.hi));
#endif
}
DEV Iv neg(Iv a) { return iv(-a.hi, -a.lo); }
DEV Iv sub(Iv a, Iv b) { return add(a, neg(b)); }
DEV Iv mul(Iv a, Iv b) {
#if defined(FLOAT_ONLY)
  return ex(a.lo * b.lo);
#else
  double l = dmin(dmin(mul_dn(a.lo, b.lo), mul_dn(a.lo, b.hi)), dmin(mul_dn(a.hi, b.lo), mul_dn(a.hi, b.hi)));
  double h = dmax(dmax(mul_up(a.lo, b.lo), mul_up(a.lo, b.hi)), dmax(mul_up(a.hi, b.lo), mul_up(a.hi, b.hi)));
  return iv(l, h);
#endif
}
// mul(c, p) when p.lo >= 0 (and everything finite): directed rounding is monotone, so the
// rounded-down minimum of the four corner products is the rounded-down product at the corner of
// the true minimum, which the signs determine; likewise the maximum. Equal to mul(c, p).
DEV Iv mul_p(Iv c, Iv p) {
#if defined(FLOAT_ONLY)
  return ex(c.lo * p.lo);
#else
  return iv(c.lo >= 0 ? mul_dn(c.lo, p.lo) : mul_dn(c.lo, p.hi), c.hi >= 0 ? mul_up(c.hi, p.hi) : mul_up(c.hi, p.lo));
#endif
}
// mul(p, q) when p.lo >= 0 and q.lo >= 0
DEV Iv mul_pp(Iv p, Iv q) {
#if defined(FLOAT_ONLY)
  return ex(p.lo * q.lo);
#else
  return iv(mul_dn(p.lo, q.lo), mul_up(p.hi, q.hi));
#endif
}
DEV Iv muls(Iv a, double c) {  // c exact
#if defined(FLOAT_ONLY)
  return ex(a.lo * c);
#else
  if (c >= 0) return iv(mul_dn(a.lo, c), mul_up(a.hi, c));
  return iv(mul_dn(a.hi, c), mul_up(a.lo, c));
#endif
}
// returns 0 on success, nonzero if the divisor straddles zero
DEV int divv(Iv a, Iv b, Iv* out) {
#if defined(FLOAT_ONLY)
  *out = ex(a.lo / b.lo); return 0;
#else
  if (b.lo <= 0 && 0 <= b.hi) return 1;
  double l = dmin(dmin(div_dn(a.lo, b.lo), div_dn(a.lo, b.hi)), dmin(div_dn(a.hi, b.lo), div_dn(a.hi, b.hi)));
  double h = dmax(dmax(div_up(a.lo, b.lo), div_up(a.lo, b.hi)), dmax(div_up(a.hi, b.lo), div_up(a.hi, b.hi)));
  *out = iv(l, h); return 0;
#endif
}
DEV Iv divs(Iv a, double c) {  // c exact, nonzero
#if defined(FLOAT_ONLY)
  return ex(a.lo / c);
#else
  if (c > 0) return iv(div_dn(a.lo, c), div_up(a.hi, c));
  return iv(div_dn(a.hi, c), div_up(a.lo, c));
#endif
}
DEV Iv ivsqrt(Iv a) {
#if defined(FLOAT_ONLY)
  return ex(sqrt(a.lo > 0 ? a.lo : 0.0));
#else
  return iv(dmax(0.0, sqrt_dn(dmax(0.0, a.lo))), sqrt_up(dmax(0.0, a.hi)));
#endif
}
DEV Iv ivpow(Iv a, int n) {  // n >= 0, repeated squaring as the reference
  Iv v = ex(1.0);
  while (n) {
    if (n & 1) v = mul(v, a);
    n >>= 1;
    if (n) a = mul(a, a);
  }
  return v;
}
DEV Iv sqr(Iv x) {  // reference square(): tight enclosure of x^2
#if defined(FLOAT_ONLY)
  return ex(x.lo * x.lo);
#else
  double h = dmax(mul_up(x.lo, x.lo), mul_up(x.hi, x.hi));
  double l = (x.lo <= 0 && 0 <= x.hi) ? 0.0 : dmax(0.0, dmin(mul_dn(x.lo, x.lo), mul_dn(x.hi, x.hi)));
  return iv(l, h);
#endif
}
DEV double abs_hi(Iv a) { return dmax(fabs(a.lo), fabs(a.hi)); }
DEV double midp(Iv a) { return a.lo + (a.hi - a.lo) * 0.5; }

// ---- upward arithmetic on nonnegative numbers, preserving exact zero (certificates) ----
DEV double uadd(double a, double b) { if (a == 0) return b; if (b == 0) return a; return add_up(a, b); }
DEV double umul(double a, double b) { if (a == 0 || b == 0) return 0.0; return mul_up(a, b); }
DEV double udiv(double a, double b) { if (a == 0) return 0.0; return div_up(a, b); }
DEV double uroot(double a) { return a == 0 ? 0.0 : sqrt_up(a); }

// exp(-x) for 0 <= xlo <= xhi: reference exp_neg_box (positive Taylor series + squaring).
DEV int exp_neg_box(double xlo, double xhi, Iv* out) {
  if (!(0 <= xlo && xlo <= xhi) || !isfinite(xhi)) return 2;
  if (xhi == 0) { *out = ex(1.0); return 0; }
  int e; frexp(xhi * 4, &e);
  int s = e > 0 ? e : 0;
  if (s > 100) return 3;
  double p2 = ldexp(1.0, s);
  Iv y = divs(iv(xlo, xhi), p2);
  Iv term = ex(1.0), total = ex(1.0);
  for (int j = 1; j <= 16; ++j) { term = divs(mul(term, y), (double)j); total = add(total, term); }
  Iv nxt = divs(mul(term, y), 17.0);
  double tail = div_up(nxt.hi, sub_dn(1.0, div_up(y.hi, 18.0)));
  Iv eb = iv(dmax(1.0, total.lo), add_up(total.hi, tail));
  Iv v; divv(ex(1.0), eb, &v);
  for (int k = 0; k < s; ++k) v = mul(v, v);
  *out = iv(dmax(0.0, v.lo), dmin(1.0, v.hi));
  return 0;
}

#define PI_LO_D 3.141592653589793116
DEV Iv PI_IV() { return iv(PI_LO_D, nxt_up(PI_LO_D)); }

// ---- complex intervals (oscillatory moments) ----
struct Cv { Iv re, im; };
DEV Cv cv(Iv re, Iv im) { Cv c; c.re = re; c.im = im; return c; }
DEV Cv cadd(Cv a, Cv b) { return cv(add(a.re, b.re), add(a.im, b.im)); }
DEV Cv cneg(Cv a) { return cv(neg(a.re), neg(a.im)); }
DEV Cv cmul(Cv a, Cv b) { return cv(sub(mul(a.re, b.re), mul(a.im, b.im)), add(mul(a.re, b.im), mul(a.im, b.re))); }
DEV Cv cmulr(Cv a, Iv b) { return cv(mul(a.re, b), mul(a.im, b)); }
DEV int crecip(Cv a, Cv* out) {
  Iv d = add(sqr(a.re), sqr(a.im));
#if !defined(FLOAT_ONLY)
  if (d.lo <= 0) return 1;
#endif
  Iv r, i; divv(a.re, d, &r); divv(neg(a.im), d, &i);
  *out = cv(r, i); return 0;
}
DEV Cv cwiden(Cv a, double e) {
#if defined(FLOAT_ONLY)
  return a;
#else
  return cv(iv(sub_dn(a.re.lo, e), add_up(a.re.hi, e)), iv(sub_dn(a.im.lo, e), add_up(a.im.hi, e)));
#endif
}

// exp(-x) for scalar Taylor coefficients: exp(-1)^n exp(-f), f = x - floor(x) (exact), the
// alternating series for exp(-f) with an explicit remainder; matches general_taylor.exp_neg_tight.
DEV int exp_neg_tight(double xlo, double xhi, Iv* out) {
  if (!(0 <= xlo && xlo <= xhi) || !isfinite(xhi)) return 2;
  double nf = floor(xlo); int n = (int)nf;
  double flo = xlo - nf, fhi = xhi - nf;
  if (fhi >= 2) return exp_neg_box(xlo, xhi, out);
  Iv f = iv(flo, fhi), s = ex(1.0), t = ex(1.0);
  for (int k = 1; k <= 26; ++k) { t = divs(mul(t, f), (double)k); s = (k & 1) ? sub(s, t) : add(s, t); }
  double r = 1.0; for (int k = 0; k < 27; ++k) r = mul_up(r, fhi);
  r = div_up(r, 1.0888869450418352e28);  // 27! rounded down (exact: 10888869450418352160768000000)
  s = iv(dmax(0.0, sub_dn(s.lo, r)), add_up(s.hi, r));
  Iv e1 = iv(0x1.78b56362cef37p-2, 0x1.78b56362cef39p-2);
  Iv v = mul(ivpow(e1, n), s);
  *out = iv(dmax(0.0, v.lo), dmin(1.0, v.hi));
  return 0;
}
