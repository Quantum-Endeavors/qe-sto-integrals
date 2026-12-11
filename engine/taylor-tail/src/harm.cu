#include "interval.cuh"

// Reference real harmonics Y^ref_lm (Condon-Shortley phase, m > 0 cosine, m < 0 sine,
// sqrt(2) for m != 0) at unit directions, every l <= LM, in one launch: the same normalised
// associated-Legendre recurrences, in the same order, as polyatomic.ref_harmonics_all.
// out[(l*l + l + m) * n + p], LM <= HARM_LMAX.
#define HARM_LMAX 30
KERNEL void k_refharm(long long n, int LM, const double* xyz, double* out) {
  ITEMS(p, n) {
    double x = xyz[3 * p], y = xyz[3 * p + 1], z = xyz[3 * p + 2];
    double ct = z < -1.0 ? -1.0 : (z > 1.0 ? 1.0 : z);
    double s2 = 1.0 - ct * ct;
    double st = sqrt(s2 > 0.0 ? s2 : 0.0);
    double phi = atan2(y, x);
    double P[(HARM_LMAX + 1) * (HARM_LMAX + 1)];
    const int S = HARM_LMAX + 1;
    P[0] = 1.0 / sqrt(4.0 * 3.141592653589793);
    for (int m = 1; m <= LM; ++m) P[m * S + m] = -sqrt((2.0 * m + 1.0) / (2.0 * m)) * st * P[(m - 1) * S + m - 1];
    for (int m = 0; m < LM; ++m) P[(m + 1) * S + m] = sqrt(2.0 * m + 3.0) * ct * P[m * S + m];
    for (int m = 0; m <= LM; ++m) {
      for (int l = m + 2; l <= LM; ++l) {
        double a = sqrt((4.0 * l * l - 1.0) / ((double)l * l - (double)m * m));
        double b = sqrt((((double)l - 1.0) * (l - 1.0) - (double)m * m) / (4.0 * ((double)l - 1.0) * (l - 1.0) - 1.0));
        P[l * S + m] = a * (ct * P[(l - 1) * S + m] - b * P[(l - 2) * S + m]);
      }
    }
    const double r2 = 1.4142135623730951;
    for (int l = 0; l <= LM; ++l) {
      long long base = (long long)l * l + l;
      out[base * n + p] = P[l * S];
      for (int m = 1; m <= l; ++m) {
        out[(base + m) * n + p] = r2 * P[l * S + m] * cos(m * phi);
        out[(base - m) * n + p] = r2 * P[l * S + m] * sin(m * phi);
      }
    }
  }
}
