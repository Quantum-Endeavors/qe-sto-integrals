#include "interval.cuh"

// General-direction tail kernel block (polyatomic engine, ``gpu/poly.py``).
//
// Rows: keys (l, m, n) of a row group, each on one of up to two row atoms (side 0/1).
// Columns: keys (l', m', n') on one column atom X'. For a row key whose atom is X' the
// entry is the same-centre kernel 8T/(n+n'-1) delta_ll' delta_mm'. Otherwise, with
// d = X_row - X' and Q_d taking d to +z,
//
//   H = sum_mu E^l_{m mu} E^l'_{m' mu} h(l, l', |mu|; |d|)[n + n'],
//
// E[side] the real rotation of Q_d (reference harmonics), packed as
// E[((l * (2LM+1)) + m + LM) * (2LM+1) + mu + LM], with a per-degree radius erad[side][l];
// h the on-axis coupling ball table of that distance (k_couple output, positive d), combo
// id cid[(l * (LM+1) + l') * (LM+1) + |mu|]. Ball arithmetic in round-to-nearest with every
// rounding charged to the radius by upward-rounded accumulation.
KERNEL void k_hgen(long long n_items, int ncols, const int* rl, const int* rm, const int* rn,
                   const int* rside, const int* cl, const int* cm, const int* cn, const int* same,
                   const double* E0, const double* E1, const double* erad0, const double* erad1,
                   const int* cid, int LM, const double* C0m, const double* C0r, const double* C1m,
                   const double* C1r, int smax, double t8m, double t8r, double* o_mid, double* o_rad) {
  ITEMS(g, n_items) {
    long long i = g / ncols; int j = (int)(g % ncols);
    int li = rl[i], mi = rm[i], lj = cl[j], mj = cm[j];
    int s = rn[i] + cn[j];
    int side = rside[i];
    double mid = 0.0, rad = 0.0;
    if (same[side]) {
      if (li == lj && mi == mj) {
        double q = (double)(s - 1);
        mid = t8m / q;
        rad = add_up(div_up(t8r, q), mul_up(2.220446049250313e-16, fabs(mid)));
      }
    } else {
      const double* E = side ? E1 : E0;
      const double* er = side ? erad1 : erad0;
      const double* Cm = side ? C1m : C0m;
      const double* Cr = side ? C1r : C0r;
      int W = 2 * LM + 1;
      double ea_r = er[li], eb_r = er[lj];
      int mu_max = li < lj ? li : lj;
      const double* Ea = E + ((long long)li * W + mi + LM) * W + LM;
      const double* Eb = E + ((long long)lj * W + mj + LM) * W + LM;
      for (int mu = -mu_max; mu <= mu_max; ++mu) {
        double a = Ea[mu], b = Eb[mu];
        if (a == 0.0 && b == 0.0 && ea_r == 0.0 && eb_r == 0.0) continue;
        int amu = mu < 0 ? -mu : mu;
        long long c = (long long)cid[(li * (LM + 1) + lj) * (LM + 1) + amu];
        if (c < 0) continue;  // coupling identically zero (parity / triangle)
        double hm = Cm[c * (smax + 1) + s], hr = Cr[c * (smax + 1) + s];
        if (hm == 0.0 && hr == 0.0) continue;
        double ab = a * b;
        double t = ab * hm;
        double aab = fabs(ab), at = fabs(t);
        // |a b| hr + (ea |b| + eb |a| + ea eb)(|hm| + hr): input radii
        double w = add_up(add_up(mul_up(ea_r, fabs(b)), mul_up(eb_r, fabs(a))), mul_up(ea_r, eb_r));
        double r = add_up(rad, mul_up(add_up(aab, mul_up(4.440892098500626e-16, aab)), hr));
        r = add_up(r, mul_up(w, add_up(fabs(hm), hr)));
        // two roundings in t, one in the sum
        r = add_up(r, mul_up(4.440892098500626e-16, add_up(fabs(mid), add_up(at, at))));
        r = add_up(r, 4.9406564584124654e-324 * 4);
        mid = mid + t;
        rad = r;
      }
    }
#if defined(FLOAT_ONLY)
    rad = 0;
#endif
    o_mid[g] = mid; o_rad[g] = rad;
  }
}

// Batched variant of k_hgen: columns span MANY atoms (catom[j]); the rotation and coupling table
// of each (row side, column atom) combination is reached through pointer tables (int64 device
// addresses, 0 when unused), so one launch builds a row group's kernel against a whole column
// batch. Arithmetic identical to k_hgen.
KERNEL void k_hgen2(long long n_items, int ncols, const int* rl, const int* rm, const int* rn,
                    const int* rside, const int* cl, const int* cm, const int* cn, const int* catom,
                    int row_atom0, int row_atom1, int na, const long long* Eptr, const long long* erptr,
                    const long long* Cmptr, const long long* Crptr, const int* cid, int LM, int smax,
                    double t8m, double t8r, double* o_mid, double* o_rad) {
  ITEMS(g, n_items) {
    long long i = g / ncols; int j = (int)(g % ncols);
    int li = rl[i], mi = rm[i], lj = cl[j], mj = cm[j];
    int s = rn[i] + cn[j];
    int side = rside[i];
    int ra = side ? row_atom1 : row_atom0;
    int X = catom[j];
    double mid = 0.0, rad = 0.0;
    if (ra == X) {
      if (li == lj && mi == mj) {
        double q = (double)(s - 1);
        mid = t8m / q;
        rad = add_up(div_up(t8r, q), mul_up(2.220446049250313e-16, fabs(mid)));
      }
    } else {
      long long idx = (long long)side * na + X;
      const double* E = (const double*)Eptr[idx];
      const double* er = (const double*)erptr[idx];
      const double* Cm = (const double*)Cmptr[idx];
      const double* Cr = (const double*)Crptr[idx];
      int W = 2 * LM + 1;
      double ea_r = er[li], eb_r = er[lj];
      int mu_max = li < lj ? li : lj;
      const double* Ea = E + ((long long)li * W + mi + LM) * W + LM;
      const double* Eb = E + ((long long)lj * W + mj + LM) * W + LM;
      for (int mu = -mu_max; mu <= mu_max; ++mu) {
        double a = Ea[mu], b = Eb[mu];
        if (a == 0.0 && b == 0.0 && ea_r == 0.0 && eb_r == 0.0) continue;
        int amu = mu < 0 ? -mu : mu;
        long long c = (long long)cid[(li * (LM + 1) + lj) * (LM + 1) + amu];
        if (c < 0) continue;
        double hm = Cm[c * (smax + 1) + s], hr = Cr[c * (smax + 1) + s];
        if (hm == 0.0 && hr == 0.0) continue;
        double ab = a * b;
        double t = ab * hm;
        double aab = fabs(ab), at = fabs(t);
        double w = add_up(add_up(mul_up(ea_r, fabs(b)), mul_up(eb_r, fabs(a))), mul_up(ea_r, eb_r));
        double r = add_up(rad, mul_up(add_up(aab, mul_up(4.440892098500626e-16, aab)), hr));
        r = add_up(r, mul_up(w, add_up(fabs(hm), hr)));
        r = add_up(r, mul_up(4.440892098500626e-16, add_up(fabs(mid), add_up(at, at))));
        r = add_up(r, 4.9406564584124654e-324 * 4);
        mid = mid + t;
        rad = r;
      }
    }
#if defined(FLOAT_ONLY)
    rad = 0;
#endif
    o_mid[g] = mid; o_rad[g] = rad;
  }
}

// Tight bound, batched over ALL pairs of ALL atom pairs: per (pair p, panel start a, weight t)
//   q = sum_{i,k in keys(p), m_i = m_k} a~_i a~_k H_{a,t}(i,k),  a~ = a (K/a)^(n + u),  u = t - 2,
// with H the on-axis tail kernel started at a (bond frame of the pair's own atom pair): the same
// centre: 8a/(s-1) delta_ll'; across: sum_L w(l,l',|m|,L) [(-1)^L if d<0] kappa_L(s; R, a), kappa
// from k_kboxes of that (R, a). Entries are sorted by (pair, m); mrun[e] ends the run of entry e's
// (pair, m). Outputs the midpoint value and a rigorous radius (ball arithmetic, upward).
KERNEL void k_tight_q(long long n_items, int nS, int nT, const long long* seg0, const long long* seg1,
                      const long long* mrun1, const int* side, const int* el, const int* em, const int* en,
                      const double* emid, const double* erad, const int* psub, const double* starts,
                      const int* tvals, double K, const double* t8, const long long* cptr, const int* cL,
                      const double* cw, const int* cid, int LM, const double* kb_lo, const double* kb_hi,
                      int nL, int smax, double* o_val, double* o_err) {
  ITEMS(g, n_items) {
    long long p = g / ((long long)nS * nT);
    int ia = (int)((g / nT) % nS), it = (int)(g % nT);
    int u = tvals[it] - 2;
    double a = starts[ia];
    double ratio = K / a;
    const long long kb_base = ((long long)psub[p] * nS + ia) * nL * (long long)(smax + 1);
    double t8m = t8[2 * ia], t8r = t8[2 * ia + 1];
    double val = 0.0, err = 0.0;
    for (long long i = seg0[p]; i < seg1[p]; ++i) {
      // run of entries with the same m as i (entries sorted by pair, then m)
      long long r0 = i, r1 = mrun1[i];
      while (r0 > seg0[p] && em[r0 - 1] == em[i]) --r0;
      double fi = pow(ratio, (double)(en[i] + u));
      double ai = emid[i] * fi;
      double ri = add_up(mul_up(erad[i], fi), mul_up(mul_up(fabs(emid[i]), fi), 1.4210854715202004e-14));
      double si = add_up(fabs(ai), ri);
      for (long long k = r0; k < r1; ++k) {
        int s = en[i] + en[k] + 2 * u;
        double hm = 0.0, hr = 0.0;
        if (side[i] == side[k]) {
          if (el[i] != el[k]) continue;
          double q = (double)(s - 1);
          hm = t8m / q;
          hr = add_up(div_up(t8r, q), mul_up(2.220446049250313e-16, fabs(hm)));
        } else {
          int li = el[i], lk = el[k], am = em[i] < 0 ? -em[i] : em[i];
          long long c = (long long)cid[(li * (LM + 1) + lk) * (LM + 1) + am];
          if (c < 0) continue;
          bool dneg = side[i] == 0;  // row on atom 0 (z = 0), column on atom 1 (z = R): d = -R
          for (long long tt = cptr[c]; tt < cptr[c + 1]; ++tt) {
            Iv w = iv(cw[2 * tt], cw[2 * tt + 1]);
            if (dneg && (cL[tt] & 1)) w = neg(w);
            long long kr = kb_base + (long long)cL[tt] * (smax + 1) + s;
            Iv kb = iv(kb_lo[kr], kb_hi[kr]);
            double wm = midp(w), wr = nxt_up(dmax(w.hi - wm, wm - w.lo));
            double km = midp(kb), krr = nxt_up(dmax(kb.hi - km, km - kb.lo));
            if (kb.lo == 0 && kb.hi == 0) { km = 0; krr = 0; }
            double prod = wm * km;
            double nh = hm + prod;
            double rr = add_up(hr, mul_up(fabs(wm), krr));
            rr = add_up(rr, mul_up(wr, add_up(fabs(km), krr)));
            rr = add_up(rr, mul_up(2.220446049250313e-16, add_up(fabs(hm), fabs(prod))));
            rr = add_up(rr, 4.9406564584124654e-324 * 4);
            hm = nh; hr = rr;
          }
        }
        if (hm == 0.0 && hr == 0.0) continue;
        double fk = pow(ratio, (double)(en[k] + u));
        double ak = emid[k] * fk;
        double rk = add_up(mul_up(erad[k], fk), mul_up(mul_up(fabs(emid[k]), fk), 1.4210854715202004e-14));
        double sk = add_up(fabs(ak), rk);
        double t = ai * ak * hm;
        double ah = fabs(hm);
        // radii: R_i |H| S_k + |a_i| |H| R_k + S_i S_k HR, plus the rounding of t and of the sum
        double e1 = add_up(add_up(mul_up(mul_up(ri, ah), sk), mul_up(mul_up(fabs(ai), ah), rk)),
                           mul_up(mul_up(si, sk), hr));
        double rt = mul_up(6.661338147750939e-16, add_up(fabs(t), fabs(val)));
        err = add_up(err, add_up(e1, add_up(rt, 4.9406564584124654e-324 * 4)));
        val = val + t;
      }
    }
#if defined(FLOAT_ONLY)
    err = 0;
#endif
    o_val[g] = val; o_err[g] = err;
  }
}

// Fused per-ERI bounds + statistics for one row block (rows p0..p1-1, columns p0..P-1): the
// loose bound, the tight bound and their minimum (hybrid), counted per class (3 / 4 atoms) and
// threshold, and their maxima -- one pass instead of one array operation per quantity. Same
// formulas and rounding margins as the host path (_tight_model and the loose expression).
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
DEV void acc_add(unsigned long long* a, unsigned long long v) { if (v) atomicAdd(a, v); }
DEV void acc_max(unsigned long long* a, double v) { if (v > 0) atomicMax(a, __double_as_longlong(v)); }
#else
#include <cstring>
DEV void acc_add(unsigned long long* a, unsigned long long v) { *a += v; }
DEV void acc_max(unsigned long long* a, double v) {
  if (v > 0) { unsigned long long b; std::memcpy(&b, &v, 8); if (b > *a) *a = b; }
}
#endif
KERNEL void k_eri_stats(long long n_items, int width, int p0, int min_atoms, int tight, const int* pa0,
                        const int* pa1, const double* V, const double* E, const double* B, const double* d,
                        const double* A, const double* dl, const int* code, const double* C, const double* s,
                        const double* Ee, const double* W, const double* dC, const double* dW, const double* J,
                        const int* sidx, const double* sqS3, const double* sqS5, double K, double c_pt,
                        double c_l2, const double* ccK, const double* thr, unsigned long long* cnt,
                        unsigned long long* mx) {
  const double u = 1.1102230246251565e-16;
  unsigned int lc[3][2][5];  // per-thread counts (a thread sees far fewer than 2^32 items): fewer registers
  double lm[3][2][4];
  unsigned int ltl = 0;
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 2; ++b) { for (int c = 0; c < 5; ++c) lc[a][b][c] = 0;
    for (int c = 0; c < 4; ++c) lm[a][b][c] = 0; }
  ITEMS(g, n_items) {
    int i = (int)(g / width), jj = (int)(g % width);
    int p = p0 + i, q = p0 + jj;
    // rows of a row chunk start at p0 = first row; columns start at the same p0
    if (q < p) continue;
    int a0 = pa0[p], a1 = pa1[p], b0 = pa0[q], b1 = pa1[q];
    int nat = 1 + (a1 != a0) + ((b0 != a0) && (b0 != a1)) + ((b1 != a0) && (b1 != a1) && (b1 != b0));
    if (nat < 3 || nat < min_atoms) continue;
    int cl = nat - 3;
    double spec = (A[p] * dl[q] + A[q] * dl[p] + dl[p] * dl[q]) * (1 + 8 * u);
    double num = (E[g] + spec) * (1 + 4 * u);
    double ml = (B[p] * d[q] + B[q] * d[p] + d[p] * d[q]) * (1 + 8 * u);
    double errs[3], mods[3];
    mods[0] = ml; errs[0] = (ml + num) * (1 + 4 * u);
    int nk = 1;
    if (tight) {
      double t1 = 0, t2 = 0, t3;
      if (code[p] == 1) t1 = c_pt * C[p] * J[(long long)q * 5 + sidx[p]] + c_l2 * W[p] * sqS5[q];
      else if (code[p] == 2) t1 = c_l2 * Ee[p] * sqS3[q];
      if (code[q] == 1) t2 = c_pt * C[q] * J[(long long)p * 5 + sidx[q]] + c_l2 * W[q] * sqS5[p];
      else if (code[q] == 2) t2 = c_l2 * Ee[q] * sqS3[p];
      if (code[p] == 1 && code[q] == 1) {
        // ccK[s_p + s_q] = 2 / (pi (2 s_p + 2 s_q - 1) K^(2 s_p + 2 s_q - 1)), upward (host table)
        t3 = C[p] * C[q] * ccK[(int)(s[p] + s[q])] * (1 + 16 * u)
             + dC[p] * dW[q] + dW[p] * dC[q] + dW[p] * dW[q];
      } else {
        t3 = d[p] * d[q];
      }
      double tr = d[p] * dl[q] + d[q] * dl[p];
      double mt = nxt_up((t1 + t2 + t3 + tr) * (1 + 32 * u));
      mods[1] = mt; errs[1] = (mt + num) * (1 + 4 * u);
      mods[2] = dmin(mt, ml); errs[2] = dmin(errs[1], errs[0]);
      nk = 3;
      ltl += errs[1] > errs[0];
    }
    double av = fabs(V[g]);
    // constant indices only (registers, no local-memory spills): class and bound kind unrolled
#define ACC_ONE(K_, CL_)                                                                 \
    {                                                                                    \
      lc[K_][CL_][0] += 1;                                                               \
      lc[K_][CL_][1] += errs[K_] > thr[0]; lc[K_][CL_][2] += errs[K_] > thr[1];          \
      lc[K_][CL_][3] += errs[K_] > thr[2]; lc[K_][CL_][4] += errs[K_] > thr[3];          \
      lm[K_][CL_][0] = dmax(lm[K_][CL_][0], errs[K_]); lm[K_][CL_][1] = dmax(lm[K_][CL_][1], av); \
      lm[K_][CL_][2] = dmax(lm[K_][CL_][2], mods[K_]); lm[K_][CL_][3] = dmax(lm[K_][CL_][3], num); \
    }
    if (cl == 0) {
      ACC_ONE(0, 0)
      if (nk == 3) { ACC_ONE(1, 0) ACC_ONE(2, 0) }
    } else {
      ACC_ONE(0, 1)
      if (nk == 3) { ACC_ONE(1, 1) ACC_ONE(2, 1) }
    }
#undef ACC_ONE
  }
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
  // warp reduction first (sums of counts and maxima are exact in any order): one atomic per warp
  // and counter instead of one per thread, all threads hitting the same few addresses
  const bool lead = (threadIdx.x & 31) == 0;
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 2; ++b) {
    for (int c = 0; c < 5; ++c) {
      unsigned int v = lc[a][b][c];
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (lead) acc_add(&cnt[(a * 2 + b) * 5 + c], (unsigned long long)v);
    }
    for (int c = 0; c < 4; ++c) {
      double v = lm[a][b][c];
      for (int o = 16; o > 0; o >>= 1) v = dmax(v, __shfl_down_sync(0xffffffffu, v, o));
      if (lead) acc_max(&mx[(a * 2 + b) * 4 + c], v);
    }
  }
  {
    unsigned int v = ltl;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lead) acc_add(&cnt[30], (unsigned long long)v);
  }
#else
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 2; ++b) {
    for (int c = 0; c < 5; ++c) acc_add(&cnt[(a * 2 + b) * 5 + c], (unsigned long long)lc[a][b][c]);
    for (int c = 0; c < 4; ++c) acc_max(&mx[(a * 2 + b) * 4 + c], lm[a][b][c]);
  }
  acc_add(&cnt[30], (unsigned long long)ltl);
#endif
}
