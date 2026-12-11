// Certified pair spectra and geometry kernels: device port of the reference
// model_assembly.model_component / one_centre_pair, tail_contraction.spectrum,
// cached_contraction.pair_data (series + norms + compression bookkeeping) and
// tail_contraction.kernel_boxes (oscillatory moments). One thread per output item;
// geometry-independent tables come from tables.py.
#include "interval.cuh"


DEV long long upper_bound_ll(const long long* a, long long n, long long x) {
  long long lo = 0, hi = n;  // first index with a[idx] > x
  while (lo < hi) { long long mid = (lo + hi) >> 1; if (a[mid] <= x) lo = mid + 1; else hi = mid; }
  return lo;
}

// ---------------------------------------------------------------------------------------
// Scalar Taylor coefficients c_jL(beta) = exp(-beta) p_jL(beta)  (scalar_coefficients)
// item = (beta b, entry e); entry e -> (j, L) via ej/eL; table ct[h][j][L/2][k][2].
KERNEL void k_scalar(long long n_items, int NE, const double* zeta, const int* hh, const double* Rv,
                     const int* ej, const int* eL, const double* ct, int J1, int LH,
                     double* S_lo, double* S_hi, double* S_mid, int* flag) {
  ITEMS(g, n_items) {
    int b = (int)(g / NE), e = (int)(g % NE);
    int j = ej[e], L = eL[e], h = hh[b];
    Iv beta = mul(inp(zeta[b]), inp(Rv[b]));  // per-shell bond length (batched sub-jobs)
    Iv exb;
    if (exp_neg_tight(beta.lo, beta.hi, &exb)) { flag[g] = 1; continue; }
    const double* row = ct + ((((long long)h * J1 + j) * LH + L / 2) * J1) * 2;
    Iv p = ex(0.0);
    for (int k = j; k >= 0; --k) p = add(mul(p, beta), iv(row[2 * k], row[2 * k + 1]));
    Iv box = mul(p, exb);
    if (!isfinite(box.lo) || !isfinite(box.hi)) flag[g] = 2;
    S_lo[g] = box.lo; S_hi[g] = box.hi; S_mid[g] = midp(box);
  }
}

// base = N_a N_b sqrt(c_a/pi) sqrt(c_b/pi) 4 pi  (both model_component and one_centre_pair)
KERNEL void k_base(long long n, const double* na, const double* nb, const double* ha,
                   const double* hb, double* base) {
  ITEMS(i, n) {
    Iv v = mul(mul(mul(iv(na[2 * i], na[2 * i + 1]), iv(nb[2 * i], nb[2 * i + 1])),
                   mul(iv(ha[2 * i], ha[2 * i + 1]), iv(hb[2 * i], hb[2 * i + 1]))), muls(PI_IV(), 4.0));
    base[2 * i] = v.lo; base[2 * i + 1] = v.hi;
  }
}

// Bond-frame model coefficients, one item per (instance, layout key).
// kind 0 (two-centre Taylor component): sum_{entries, j<=D} base * mid(S_jL) * R^(hb-j+s) * w
// kind 1 (exact one-centre product):    sum_entries base * w
KERNEL void k_model(long long n_items, int n_inst, const long long* inst_off, const int* kind,
                    const int* typ, const int* Dm, const int* dir, const int* sbeta,
                    const int* hbv, const double* base, const long long* type_rowoff,
                    const long long* rowptr, const int* e_j, const int* e_L, const int* e_s,
                    const int* e_par, const double* e_w, const double* S_mid, int NE,
                    const int* row_start, const double* Rpow, int ROFF, const int* isub,
                    const double* S_lo, const double* S_hi, int ideal,
                    double* c_lo, double* c_hi) {
  ITEMS(g, n_items) {
    int ci = (int)upper_bound_ll(inst_off, n_inst + 1, g) - 1;
    long long k = g - inst_off[ci];
    long long r0 = rowptr[type_rowoff[typ[ci]] + k], r1 = rowptr[type_rowoff[typ[ci]] + k + 1];
    Iv bs = iv(base[2 * ci], base[2 * ci + 1]);
    Iv acc = ex(0.0);
    for (long long e = r0; e < r1; ++e) {
      Iv w = iv(e_w[2 * e], e_w[2 * e + 1]);
      if (kind[ci] == 1) { acc = add(acc, mul(bs, w)); continue; }
      int j = e_j[e];
      if (j > Dm[ci]) continue;
      long long si = (long long)sbeta[ci] * NE + row_start[j] + e_L[e] / 2;
      double s = S_mid[si];
      if (s == 0 && !(ideal && (S_lo[si] != 0 || S_hi[si] != 0))) continue;
      int pw = hbv[ci] - j + e_s[e];
      long long ro = 2 * ((long long)isub[ci] * (2 * ROFF + 1) + pw + ROFF);  // the instance's own R^pw
      Iv rp = iv(Rpow[ro], Rpow[ro + 1]);
      // ideal-model contract: the enclosure of the exact scalar coefficient (no separate mismatch W);
      // otherwise the stored midpoint as an exact number (mismatch certified by W)
      Iv sv = ideal ? iv(S_lo[si], S_hi[si]) : ex(s);
      Iv v = mul(mul(mul(bs, sv), rp), w);
      if (e_par[e] && dir[ci] < 0) v = neg(v);
      acc = add(acc, v);
    }
    c_lo[g] = acc.lo; c_hi[g] = acc.hi;
  }
}

// Lab-pair component = sum over bond-frame (mu, nu) instances of D^a D^b * coefficients.
KERNEL void k_combine(long long n_items, int n_pc, const long long* pc_off, const long long* wptr,
                      const int* w_inst, const double* w_iv, const long long* inst_off,
                      const double* c_lo, const double* c_hi, double* p_lo, double* p_hi) {
  ITEMS(g, n_items) {
    int pc = (int)upper_bound_ll(pc_off, n_pc + 1, g) - 1;
    long long k = g - pc_off[pc];
    Iv acc = ex(0.0);
    for (long long w = wptr[pc]; w < wptr[pc + 1]; ++w) {
      long long src = inst_off[w_inst[w]] + k;
      Iv c = iv(c_lo[src], c_hi[src]);
      if (c.lo == 0 && c.hi == 0) continue;
      acc = add(acc, mul(iv(w_iv[2 * w], w_iv[2 * w + 1]), c));
    }
    p_lo[g] = acc.lo; p_hi[g] = acc.hi;
  }
}

// Inverse-momentum series rows G_{alpha,q,l}[n], n <= P, and remainder weights E (spectrum).
KERNEL void k_grows(long long n_rows, const double* alpha, const int* qv, const int* lv, double K,
                    int P, const long long* rt_ptr, int QM1, const int* rt_e, const int* rt_s,
                    const double* rt_c, double* G_lo, double* G_hi, double* E, int* flag) {
  ITEMS(r, n_rows) {
    Iv kk = inp(K), aa = inp(alpha[r]);
    Iv ratio; divv(aa, kk, &ratio);
    double* glo = G_lo + r * (P + 1); double* ghi = G_hi + r * (P + 1);
    for (int n = 0; n <= P; ++n) { glo[n] = 0; ghi[n] = 0; }
    E[r] = 0; flag[r] = 0;
#if !defined(FLOAT_ONLY)
    if (ratio.hi >= 0.95) { flag[r] = 1; continue; }
#endif
    Iv r2 = mul(ratio, ratio);
    int q = qv[r], l = lv[r];
    double er_sum = 0;
    for (long long t = rt_ptr[q * QM1 + l]; t < rt_ptr[q * QM1 + l + 1]; ++t) {
      int e = rt_e[t], s = rt_s[t];
      int n0 = 2 * s - l;
      int J = (P - n0) >= 0 ? (P - n0) / 2 : -1;
      Iv b; divv(mul(iv(rt_c[2 * t], rt_c[2 * t + 1]), ivpow(aa, e)), ivpow(kk, n0), &b);
      double rem; int p;
      if (J >= 0) {
        Iv term = b;
        for (int j = 0; j <= J; ++j) {
          int pw = n0 + 2 * j;
          Iv gnew = add(iv(glo[pw], ghi[pw]), term); glo[pw] = gnew.lo; ghi[pw] = gnew.hi;
          term = divs(muls(neg(mul(term, r2)), (double)(s + j)), (double)(j + 1));
        }
        rem = abs_hi(term); p = n0 + 2 * (J + 1);
      } else { rem = abs_hi(b); p = n0; }
      Iv t1 = mul(ivsqrt(muls(kk, 8.0)), ex(rem)), er;
      divv(t1, ivsqrt(ex((double)(2 * p - 1))), &er);
      er_sum = add_up(er_sum, er.hi);
    }
    E[r] = er_sum;
  }
}

// k_grows with the series centre shifted (tail only, a large exponent alpha): rows in powers of
// x = U / (k + c), U = K + c. A term b k^l / (k^2 + alpha^2)^s is b U^(l-2s) x^(2s-l) F(x) with
// F = (1 - a1 x)^l (1 - 2 a1 x + a2 x^2)^(-s), a1 = c / U, a2 = (c^2 + alpha^2) / U^2, whose Taylor
// coefficients follow from (1 - a1 x) D F' = [-l a1 D - s (1 - a1 x) D'] F (D the quadratic):
// (m+1) f_(m+1) = sum_(k<=2) B_k f_(m-k) - sum_(1<=k<=3) A_k (m-k+1) f_(m-k+1), f_0 = 1. It
// converges for sqrt(c^2 + alpha^2) < U whatever alpha; c = 0 gives k_grows' series.
KERNEL void k_grows_shift(long long n_rows, const double* alpha, const int* qv, const int* lv, double U,
                          double cshift, int P, const long long* rt_ptr, int QM1, const int* rt_e,
                          const int* rt_s, const double* rt_c, double* G_lo, double* G_hi, double* E,
                          int* flag) {
  ITEMS(r, n_rows) {
    Iv uu = inp(U), cc = inp(cshift), aa = inp(alpha[r]);
    Iv a1, a2;
    divv(cc, uu, &a1);
    divv(add(mul(cc, cc), mul(aa, aa)), mul(uu, uu), &a2);
    double* glo = G_lo + r * (P + 1); double* ghi = G_hi + r * (P + 1);
    for (int n = 0; n <= P; ++n) { glo[n] = 0; ghi[n] = 0; }
    E[r] = 0; flag[r] = 0;
#if !defined(FLOAT_ONLY)
    if (a2.hi >= 1.0) { flag[r] = 1; continue; }
#endif
    int q = qv[r], l = lv[r];
    double er_sum = 0;
    for (long long t = rt_ptr[q * QM1 + l]; t < rt_ptr[q * QM1 + l + 1]; ++t) {
      int e = rt_e[t], s = rt_s[t];
      int n0 = 2 * s - l;
      Iv b; divv(mul(iv(rt_c[2 * t], rt_c[2 * t + 1]), ivpow(aa, e)), ivpow(uu, n0), &b);
      if (n0 > P) { er_sum = add_up(er_sum, abs_hi(b)); continue; }
      // A = (1 - a1 x) D, B = -l a1 D - s (1 - a1 x) D'
      Iv A1 = muls(a1, -3.0), A2 = add(muls(mul(a1, a1), 2.0), a2), A3 = neg(mul(a1, a2));
      Iv B0 = muls(a1, (double)(2 * s - l));
      Iv B1 = sub(muls(mul(a1, a1), (double)(2 * l - 2 * s)), muls(a2, (double)(2 * s)));
      Iv B2 = muls(mul(a1, a2), (double)(2 * s - l));
      Iv f0 = ex(1.0), f1 = ex(0.0), f2 = ex(0.0);  // f_m, f_(m-1), f_(m-2)
      Iv last = ex(0.0);
      for (int m = 0; n0 + m <= P; ++m) {
        int pw = n0 + m;
        Iv gnew = add(iv(glo[pw], ghi[pw]), mul(b, f0)); glo[pw] = gnew.lo; ghi[pw] = gnew.hi;
        last = mul(b, f0);
        // f_(m+1)
        Iv rhs = add(add(mul(B0, f0), mul(B1, f1)), mul(B2, f2));
        rhs = sub(rhs, add(add(muls(mul(A1, f0), (double)m), muls(mul(A2, f1), (double)(m - 1))),
                           muls(mul(A3, f2), (double)(m - 2))));
        Iv fn = divs(rhs, (double)(m + 1));
        f2 = f1; f1 = f0; f0 = fn;
      }
      // truncation: the next coefficient and the last kept one (the series decays geometrically)
      double rem = add_up(abs_hi(mul(b, f0)), abs_hi(last));
      int p = P + 1;
      Iv t1 = mul(ivsqrt(muls(uu, 8.0)), ex(rem)), er;
      divv(t1, ivsqrt(ex((double)(2 * p - 1))), &er);
      er_sum = add_up(er_sum, er.hi);
    }
    E[r] = er_sum;
  }
}

// Spectrum value per (lab-pair component channel, power n): sum_q c_{q,l,m} G_{alpha,q,l}[n],
// written as a ball (mid, rad) like BallArray.from_boxes, plus the compression weight.
KERNEL void k_spec(long long n_items, int P, const int* ch_pc, const int* ch_lc,
                   const int* lc_l, const long long* lc_kptr, const long long* lc_key, const int* lc_t,
                   const long long* pc_off, const int* pc_row_base, const int* pc_qbase,
                   const int* rowidx, int QM1, const double* p_lo, const double* p_hi,
                   const double* G_lo, const double* G_hi, double K,
                   double* o_mid, double* o_rad, double* o_w) {
  ITEMS(g, n_items) {
    long long ch = g / (P + 1); int n = (int)(g % (P + 1));
    int pc = ch_pc[ch], lc = ch_lc[ch], l = lc_l[lc];
    Iv acc = ex(0.0);
    bool any = false;
    for (long long kk = lc_kptr[lc]; kk < lc_kptr[lc + 1]; ++kk) {
      long long src = pc_off[pc] + lc_key[kk];
      Iv c = iv(p_lo[src], p_hi[src]);
      if (c.lo == 0 && c.hi == 0) continue;
      int q = pc_qbase[pc] + lc_t[kk];
      int row = rowidx[(long long)pc_row_base[pc] + (long long)q * QM1 + l];
      Iv gv = iv(G_lo[(long long)row * (P + 1) + n], G_hi[(long long)row * (P + 1) + n]);
      if (gv.lo == 0 && gv.hi == 0) continue;
      acc = add(acc, mul(c, gv)); any = true;
    }
    double mid = 0, rad = 0, w = 0;
    if (any) {
      mid = midp(acc);
      rad = nxt_up(dmax(acc.hi - mid, mid - acc.lo));
#if defined(FLOAT_ONLY)
      rad = 0;
#endif
      if (mid == 0 && rad <= 4.9406564584124654e-324) rad = 0;
      if ((mid != 0 || rad != 0) && n >= 1) {
        Iv f; divv(muls(inp(K), 8.0), ex((double)(2 * n - 1)), &f);
        w = mul(ivsqrt(f), ex(nxt_up(fabs(mid) + rad))).hi;
      }
    }
    o_mid[g] = mid; o_rad[g] = rad; o_w[g] = w;
  }
}

// Per channel: norm sum_n (|v|+r)/sqrt(2n-1) and remainder sum_q |c| E_row.
KERNEL void k_chred(long long n_ch, int P, const int* ch_pc, const int* ch_lc,
                    const int* lc_l, const long long* lc_kptr, const long long* lc_key, const int* lc_t,
                    const long long* pc_off, const int* pc_row_base, const int* pc_qbase,
                    const int* rowidx, int QM1, const double* p_lo, const double* p_hi,
                    const double* E, const double* o_mid, const double* o_rad,
                    double* ch_nrm, double* ch_err, int* flag) {
  ITEMS(ch, n_ch) {
    double nrm = 0;
    for (int n = 0; n <= P; ++n) {
      double v = o_mid[ch * (P + 1) + n], r = o_rad[ch * (P + 1) + n];
      if (v == 0 && r == 0) continue;
      if (n < 1) { flag[ch] = 1; continue; }
      nrm = add_up(nrm, div_up(add_up(fabs(v), r), sqrt_dn((double)(2 * n - 1))));
    }
    double err = 0;
    int pc = ch_pc[ch], lc = ch_lc[ch], l = lc_l[lc];
    for (long long kk = lc_kptr[lc]; kk < lc_kptr[lc + 1]; ++kk) {
      long long src = pc_off[pc] + lc_key[kk];
      Iv c = iv(p_lo[src], p_hi[src]);
      if (c.lo == 0 && c.hi == 0) continue;
      int q = pc_qbase[pc] + lc_t[kk];
      int row = rowidx[(long long)pc_row_base[pc] + (long long)q * QM1 + l];
      err = uadd(err, umul(abs_hi(c), E[row]));
    }
    ch_nrm[ch] = nrm; ch_err[ch] = err;
  }
}

// Per lab-pair component: spectrum.remainder and spectrum.norm_bound.
KERNEL void k_pcred(long long n_pc, const long long* pc_chptr, const double* ch_nrm,
                    const double* ch_err, double K, double* pc_rem, double* pc_norm) {
  ITEMS(pc, n_pc) {
    double errsq = 0, normsq = 0;
    for (long long ch = pc_chptr[pc]; ch < pc_chptr[pc + 1]; ++ch) {
      errsq = add_up(errsq, mul_up(ch_err[ch], ch_err[ch]));
      normsq = add_up(normsq, mul_up(ch_nrm[ch], ch_nrm[ch]));
    }
    double error = sqrt_up(errsq);
    double nrm = sqrt_up(mul_up(muls(inp(K), 8.0).hi, normsq));
    pc_rem[pc] = error; pc_norm[pc] = add_up(nrm, error);
  }
}

// Certified compression (pair_data): drop smallest-weight entries while the cumulative
// tail-norm loss stays <= budget. Entries of pair p are idx[seg[p]..seg[p+1]), ascending w.
KERNEL void k_drop(long long n_pairs, const long long* seg, const long long* idx,
                   const double* w, double budget, unsigned char* dropped, double* loss) {
  ITEMS(p, n_pairs) {
    double l = 0;
    for (long long i = seg[p]; i < seg[p + 1]; ++i) {
      double nl = add_up(l, w[idx[i]]);
      if (nl > budget) break;
      l = nl; dropped[idx[i]] = 1;
    }
    loss[p] = l;
  }
}

// k_drop on weights already gathered into sorted order (ws[i] = w[idx[i]]): the same chain of
// upward-rounded sums per pair, reading contiguously; flags in sorted order (scattered back
// by the caller), so the result is identical.
KERNEL void k_drop_sorted(long long n_pairs, const long long* seg, const double* ws, double budget,
                          unsigned char* drop_sorted, double* loss) {
  ITEMS(p, n_pairs) {
    double l = 0;
    for (long long i = seg[p]; i < seg[p + 1]; ++i) {
      double nl = add_up(l, ws[i]);
      if (nl > budget) break;
      l = nl; drop_sorted[i] = 1;
    }
    loss[p] = l;
  }
}

// ---------------------------------------------------------------------------------------
// Oscillatory moments J_n(x) = int_1^inf t^-n e^{ixt} dt (oscillatory_moments.moment).
DEV int phase_box(double x, Cv* out) {
  if (!isfinite(x) || fabs(x) > 1e6) return 1;
  double q = rint(x / (3.141592653589793 / 2));
  Iv y = sub(ex(x), muls(divs(PI_IV(), 2.0), q));
  if (dmax(fabs(y.lo), fabs(y.hi)) > 1) return 2;
  Iv y2 = mul(y, y), st = y, ss = y, ct = ex(1.0), cs = ex(1.0);
  for (int j = 1; j < 10; ++j) {
    st = divs(neg(mul(st, y2)), (double)((2 * j) * (2 * j + 1))); ss = add(ss, st);
    ct = divs(neg(mul(ct, y2)), (double)((2 * j - 1) * (2 * j))); cs = add(cs, ct);
  }
  double ay = abs_hi(y);
  const double f21 = 51090942171709440000.0, f20 = 2432902008176640000.0;
  Iv t;
  divv(ivpow(ex(ay), 21), iv(nxt_dn(f21), nxt_up(f21)), &t); double es = t.hi;
  divv(ivpow(ex(ay), 20), iv(nxt_dn(f20), nxt_up(f20)), &t); double ec = t.hi;
#if !defined(FLOAT_ONLY)
  ss = iv(sub_dn(ss.lo, es), add_up(ss.hi, es)); cs = iv(sub_dn(cs.lo, ec), add_up(cs.hi, ec));
#endif
  long long qq = ((long long)q % 4 + 4) % 4;
  if (qq == 0) *out = cv(cs, ss);
  else if (qq == 1) *out = cv(neg(ss), cs);
  else if (qq == 2) *out = cv(neg(cs), neg(ss));
  else *out = cv(ss, neg(cs));
  return 0;
}

// One oscillatory moment n at x (k_moment's item): returns the failure code (0 = success).
DEV int moment_one(int n, double x, double tol, int max_order, double* m4) {
  Cv z = cv(ex(0.0), ex(x));
  Cv r = cv(ex((double)-n), ex(x));
  Iv prod = ex(1.0);
  double err = INF_D; int order = 0;
  for (int j = 1; j <= max_order; ++j) {
    if (j > 1) {
      Cv rinv; if (crecip(r, &rinv)) return 2;
      Cv t = cv(ex((double)-(n + 2 * (j - 1))), ex(x));  // z - (n + 2(j-1))
      Cv u = cv(muls(rinv.re, (double)((j - 1) * (n + j - 2))), muls(rinv.im, (double)((j - 1) * (n + j - 2))));
      r = cadd(t, cneg(u));
    }
    Iv den = add(sqr(r.re), sqr(r.im));
#if !defined(FLOAT_ONLY)
    if (den.lo <= 0) return 3;
#endif
    Iv pr; divv(muls(prod, (double)(j * (n + j - 1))), den, &pr); prod = pr;
    err = divs(prod, x).hi;
    if (err <= tol) { order = j; break; }
  }
  if (!order) return 4;
  Cv gq = cv(ex(0.0), ex(0.0));
  for (int j = order - 1; j >= 0; --j) {
    Cv a = cv(sub(ex((double)-(n + 2 * j)), mul(gq.re, ex((double)((j + 1) * (n + j))))),
              sub(ex(x), mul(gq.im, ex((double)((j + 1) * (n + j))))));
    if (crecip(a, &gq)) return 5;
  }
  Cv ph; if (phase_box(x, &ph)) return 6;
  Cv ans = cwiden(cneg(cmul(ph, gq)), err);
  m4[0] = ans.re.lo; m4[1] = ans.re.hi; m4[2] = ans.im.lo; m4[3] = ans.im.hi;
  return 0;
}

KERNEL void k_moment(long long n_items, int n_first, double x, double tol, int max_order,
                     double* m_out, int* flag) {
  ITEMS(i, n_items) {
    flag[i] = moment_one(n_first + (int)i, x, tol, max_order, m_out + 4 * i);
  }
}

// k_moment for nx arguments at once: item = (argument di, moment i); m_out / flag per argument
// at di * 4 * nm / di * nm.
KERNEL void k_moment_b(long long n_items, int nm, int n_first, const double* xs, double tol, int max_order,
                       double* m_out, int* flag) {
  ITEMS(g, n_items) {
    long long di = g / nm, i = g % nm;
    flag[di * nm + i] = moment_one(n_first + (int)i, xs[di], tol, max_order, m_out + di * 4 * nm + 4 * i);
  }
}

// kernel_boxes(K, d, L, nmax)[n] for one distance d > 0, item g = (L index, n).
DEV void kbox_one(long long g, int nmax, const int* Ls, const long long* bp_ptr, const int* bp_s,
                  const double* bp_ab, const double* mom, int n_first, double K, double d, double* lo, double* hi) {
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
  *lo = val.lo; *hi = val.hi;
}

KERNEL void k_kboxes(long long n_items, int nmax, const int* Ls, const long long* bp_ptr,
                     const int* bp_s, const double* bp_ab, const double* mom, int n_first,
                     double K, double d, double* kb_lo, double* kb_hi) {
  ITEMS(g, n_items) {
    kbox_one(g, nmax, Ls, bp_ptr, bp_s, bp_ab, mom, n_first, K, d, kb_lo + g, kb_hi + g);
  }
}

// k_kboxes for nd (K, d) at once: item = (argument di, g), g < per; moments per argument at
// mom + di * 4 * nm, outputs at di * per.
KERNEL void k_kboxes_b(long long n_items, long long per, int nm, int nmax, const int* Ls, const long long* bp_ptr,
                       const int* bp_s, const double* bp_ab, const double* mom, int n_first, const double* Ks,
                       const double* ds, double* kb_lo, double* kb_hi) {
  ITEMS(gg, n_items) {
    long long di = gg / per, g = gg % per;
    kbox_one(g, nmax, Ls, bp_ptr, bp_s, bp_ab, mom + di * 4 * nm, n_first, Ks[di], ds[di], kb_lo + di * per + g,
             kb_hi + di * per + g);
  }
}

// kernel_boxes for the shifted series (k_grows_shift): int_K^inf (U / (k + c))^n j_L(k d) dk with u = k + c,
// U = K + c. 1 / ((u - c) d)^j = (u d)^-j sum_i C(j+i-1, i) (c / u)^i (positive terms, c / U < 1) and
// sin / cos((u - c) d) by the angle-difference identity, so it is a sum of the moments J_m(U d),
// m = n + j + i, rotated by c d. item g = (L index, n) of one distance; moments at mom (nm of them).
DEV int kbox_one_shift(long long g, int nmax, const int* Ls, const long long* bp_ptr, const int* bp_s,
                       const double* bp_ab, const double* mom, int n_first, int nm, double U, double c,
                       double d, double* lo, double* hi) {
  int li = (int)(g / (nmax + 1)), n = (int)(g % (nmax + 1));
  int L = Ls[li];
  Iv uu = inp(U), X = mul(uu, inp(d));
  Iv qq; divv(inp(c), uu, &qq);
  Cv ph; if (phase_box(midp(mul(inp(c), inp(d))), &ph)) return 1;
  Iv val = ex(0.0);
  int st = 0;
  if (n >= 2) {
    for (long long t = bp_ptr[L]; t < bp_ptr[L + 1] && !st; ++t) {
      int j = bp_s[t];
      Iv inv; divv(ex(1.0), ivpow(X, j), &inv);
      Iv a = iv(bp_ab[4 * t], bp_ab[4 * t + 1]), b = iv(bp_ab[4 * t + 2], bp_ab[4 * t + 3]);
      bool ha = !(a.lo == 0 && a.hi == 0), hb = !(b.lo == 0 && b.hi == 0);
      Iv coef = ex(1.0);
      double peak = 0;
      for (int i = 0;; ++i) {
        int m = n + j + i;
        if (m - n_first >= nm) { st = 2; break; }
        const double* mm = mom + 4 * (m - n_first);
        Iv re = iv(mm[0], mm[1]), im = iv(mm[2], mm[3]);
        Iv term = ex(0.0);
        if (ha) term = add(term, mul(a, sub(mul(ph.re, im), mul(ph.im, re))));   // sin((u - c) d)
        if (hb) term = add(term, mul(b, add(mul(ph.re, re), mul(ph.im, im))));   // cos((u - c) d)
        val = add(val, mul(mul(coef, inv), term));
        if (j == 0) break;
        coef = divs(muls(mul(coef, qq), (double)(j + i)), (double)(i + 1));
        double cm = abs_hi(coef) / (double)(m > 1 ? m - 1 : 1);  // |J_m| <= 1 / (m - 1)
        if (cm > peak) peak = cm;
        else if (cm < 1e-19 * peak) break;
      }
    }
    val = mul(uu, val);
  }
  *lo = val.lo; *hi = val.hi;
  return st;
}

KERNEL void k_kboxes_bs(long long n_items, long long per, int nm, int nmax, const int* Ls, const long long* bp_ptr,
                        const int* bp_s, const double* bp_ab, const double* mom, int n_first, const double* Us,
                        double c, const double* ds, double* kb_lo, double* kb_hi, int* flag) {
  ITEMS(gg, n_items) {
    long long di = gg / per, g = gg % per;
    flag[gg] = kbox_one_shift(g, nmax, Ls, bp_ptr, bp_s, bp_ab, mom + di * 4 * nm, n_first, nm, Us[di], c, ds[di],
                              kb_lo + di * per + g, kb_hi + di * per + g);
  }
}

// Coupling ball for one (l, l', m, sign) combo over total power s:
// sum_L W_L sign^L KB_L[s], accumulated like kernels._ball_mul_add but with directed rounding.
KERNEL void k_couple(long long n_items, int smax, const long long* cptr, const int* cL,
                     const double* cw, const int* csign, const int* kb_row, const double* kb_lo,
                     const double* kb_hi, int nmax, double* o_mid, double* o_rad) {
  ITEMS(g, n_items) {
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
