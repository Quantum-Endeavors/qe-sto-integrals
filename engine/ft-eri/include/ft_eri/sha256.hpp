#pragma once

/*
 * SHA-256 (FIPS 180-4), used to reproduce the original Python implementation's
 * definition_sha256 over the canonical JSON serialization of a plan. Plain
 * portable implementation; tested against hashlib.
 */

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace ft_eri {

    class Sha256 {
      public:
        Sha256() { reset(); }

        void reset() {
            state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
            buffer_length_ = 0;
            total_bytes_   = 0;
        }

        void update(const void* data, size_t length) {
            const auto* bytes = static_cast<const uint8_t*>(data);
            total_bytes_ += length;
            while (length > 0) {
                const size_t take = std::min(length, size_t{64} - buffer_length_);
                std::memcpy(buffer_.data() + buffer_length_, bytes, take);
                buffer_length_ += take;
                bytes += take;
                length -= take;
                if (buffer_length_ == 64) {
                    transform(buffer_.data());
                    buffer_length_ = 0;
                }
            }
        }

        void update(std::string_view text) { update(text.data(), text.size()); }

        /** Lower-case hexadecimal digest; the object is reset afterwards. */
        [[nodiscard]] std::string hexdigest() {
            const uint64_t bit_length = total_bytes_ * 8;
            const uint8_t  one        = 0x80;
            update(&one, 1);
            const uint8_t zero = 0;
            while (buffer_length_ != 56) {
                update(&zero, 1);
            }
            uint8_t length_bytes[8];
            for (int i = 0; i < 8; ++i) {
                length_bytes[i] = static_cast<uint8_t>(bit_length >> (56 - 8 * i));
            }
            update(length_bytes, 8);
            static constexpr char hex[] = "0123456789abcdef";
            std::string out;
            out.reserve(64);
            for (const uint32_t word : state_) {
                for (int shift = 28; shift >= 0; shift -= 4) {
                    out.push_back(hex[(word >> shift) & 0xF]);
                }
            }
            reset();
            return out;
        }

        [[nodiscard]] static std::string hex(std::string_view text) {
            Sha256 hasher;
            hasher.update(text);
            return hasher.hexdigest();
        }

      private:
        static constexpr std::array<uint32_t, 64> kRound = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

        static constexpr uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

        void transform(const uint8_t* block) {
            uint32_t w[64];
            for (int i = 0; i < 16; ++i) {
                w[i] = (uint32_t{block[4 * i]} << 24) | (uint32_t{block[4 * i + 1]} << 16)
                       | (uint32_t{block[4 * i + 2]} << 8) | uint32_t{block[4 * i + 3]};
            }
            for (int i = 16; i < 64; ++i) {
                const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
                const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
                w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
            }
            uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
            uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
            for (int i = 0; i < 64; ++i) {
                const uint32_t s1  = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                const uint32_t ch  = (e & f) ^ (~e & g);
                const uint32_t t1  = h + s1 + ch + kRound[i] + w[i];
                const uint32_t s0  = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                const uint32_t t2  = s0 + maj;
                h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
            }
            state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
            state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
        }

        std::array<uint32_t, 8> state_{};
        std::array<uint8_t, 64> buffer_{};
        size_t                  buffer_length_ = 0;
        uint64_t                total_bytes_   = 0;
    };

} // namespace ft_eri
