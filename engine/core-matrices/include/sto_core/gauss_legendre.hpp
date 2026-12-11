#pragma once

#include <utility>
#include <vector>

namespace sto_core {

// n-point Gauss-Legendre nodes/weights on [-1, 1], ascending order (matches
// numpy.polynomial.legendre.leggauss's ordering, for direct comparison
// against the Python implementation this package mirrors). Classic Newton's-
// method root finding on the Legendre polynomial (Numerical Recipes "gauleg").
std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n);

} // namespace sto_core
