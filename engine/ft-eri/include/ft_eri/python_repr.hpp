#pragma once

/*
 * Python-compatible number formatting for the cache definition hash.
 *
 * The original Python implementation hashes json.dumps(definition, sort_keys=True,
 * separators=(",", ":")) of the parsed plan. Python serializes a float with
 * float.__repr__: the shortest digit string that round-trips, written in
 * fixed notation when the decimal exponent lies in [-4, 16) and in
 * scientific notation ("1e-05", "1.5e+16", two exponent digits minimum)
 * otherwise, always with a fractional part in fixed notation ("100.0").
 * std::to_chars gives the same shortest digits; this reproduces the layout.
 */

#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ft_eri {

    /** repr(float) as CPython writes it (finite values only). */
    [[nodiscard]] inline std::string python_float_repr(double value) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("python_float_repr: non-finite value");
        }
        if (value == 0.0) {
            return std::signbit(value) ? "-0.0" : "0.0";
        }
        char buffer[64];
        const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
        if (result.ec != std::errc{}) {
            throw std::runtime_error("python_float_repr: to_chars failed");
        }
        std::string_view text(buffer, static_cast<size_t>(result.ptr - buffer));
        // text: [-]d[.ddd]e[+-]XX (shortest round-trip digits)
        const bool negative = text.front() == '-';
        if (negative) {
            text.remove_prefix(1);
        }
        const size_t e_pos = text.find('e');
        std::string digits;
        for (const char c : text.substr(0, e_pos)) {
            if (c != '.') {
                digits.push_back(c);
            }
        }
        // value = d.ddd * 10^exponent10. std::from_chars accepts no '+' sign,
        // and to_chars writes one ("4e+01"), so the sign is handled here.
        std::string_view exponent_text = text.substr(e_pos + 1);
        bool             exponent_negative = false;
        if (!exponent_text.empty() && (exponent_text.front() == '+' || exponent_text.front() == '-')) {
            exponent_negative = exponent_text.front() == '-';
            exponent_text.remove_prefix(1);
        }
        int exponent10 = 0;
        std::from_chars(exponent_text.data(), exponent_text.data() + exponent_text.size(), exponent10);
        if (exponent_negative) {
            exponent10 = -exponent10;
        }
        // Strip trailing zeros from the digit string (to_chars never emits them in
        // shortest mode, but keep the invariant explicit).
        while (digits.size() > 1 && digits.back() == '0') {
            digits.pop_back();
        }
        const int decpt = exponent10 + 1; // digits with the decimal point after `decpt` of them
        std::string out = negative ? "-" : "";
        if (decpt <= -4 || decpt > 16) {
            // Scientific: d[.ddd]e[+-]XX
            out.push_back(digits[0]);
            if (digits.size() > 1) {
                out.push_back('.');
                out.append(digits, 1);
            }
            out.push_back('e');
            out.push_back(exponent10 < 0 ? '-' : '+');
            const int magnitude = std::abs(exponent10);
            if (magnitude < 10) {
                out.push_back('0');
            }
            out.append(std::to_string(magnitude));
            return out;
        }
        if (decpt <= 0) {
            out.append("0.");
            out.append(static_cast<size_t>(-decpt), '0');
            out.append(digits);
            return out;
        }
        if (static_cast<size_t>(decpt) >= digits.size()) {
            out.append(digits);
            out.append(static_cast<size_t>(decpt) - digits.size(), '0');
            out.append(".0");
            return out;
        }
        out.append(digits, 0, static_cast<size_t>(decpt));
        out.push_back('.');
        out.append(digits, static_cast<size_t>(decpt));
        return out;
    }

    /** repr(int) for the 64-bit integers a plan can carry. */
    [[nodiscard]] inline std::string python_int_repr(int64_t value) {
        return std::to_string(value);
    }

} // namespace ft_eri
