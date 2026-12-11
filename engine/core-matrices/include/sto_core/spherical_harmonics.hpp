#pragma once

namespace sto_core {

// Real spherical harmonic Y^R_{l,m}(theta, phi), signed m in [-l, l].
// theta is the polar angle (colatitude, [0, pi]), phi the azimuth ([0, 2pi)).
//
// Must match the Python package's convention EXACTLY (scipy.special.sph_harm_y
// -- physics convention with Condon-Shortley phase -- composed with the real
// conversion in angular.py: Y^R_{l,0} = Y_{l,0}; for q > 0,
// Y^R_{l,q} = sqrt(2)(-1)^q Re(Y_{l,q}), Y^R_{l,-q} = sqrt(2)(-1)^q Im(Y_{l,q})).
// Validated pointwise against that Python implementation in
// tests/test_spherical_harmonics.cpp.
double real_spherical_harmonic(int l, int m, double theta, double phi);

} // namespace sto_core
