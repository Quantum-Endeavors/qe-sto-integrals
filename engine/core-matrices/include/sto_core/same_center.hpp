#pragma once

namespace sto_core {

// Exact closed-form S/T for two STOs sharing a center -- see same_center.py
// for the full derivation. Zero unless l1 == l2 and m1 == m2.
double same_center_overlap(
    int n1, int l1, int m1, double alpha1, double norm1,
    int n2, int l2, int m2, double alpha2, double norm2
);

double same_center_kinetic(
    int n1, int l1, int m1, double alpha1, double norm1,
    int n2, int l2, int m2, double alpha2, double norm2
);

} // namespace sto_core
