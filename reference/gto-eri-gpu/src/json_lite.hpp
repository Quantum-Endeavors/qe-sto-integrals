#pragma once

// Minimal strict JSON reader for request files: objects, arrays, numbers, strings, booleans,
// null. Numbers go through strtod in the "C" locale (std::from_chars for double is missing from
// older Apple libc++), and remember whether they were written as integers.

#include <clocale>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace json_lite {

    struct Value;
    using Array  = std::vector<Value>;
    using Object = std::map<std::string, Value>;

    struct Number {
        double  value      = 0.0;
        int64_t integer    = 0;
        bool    is_integer = false;
    };

    struct Value {
        std::variant<std::nullptr_t, bool, Number, std::string, Array, Object> data;

        [[nodiscard]] bool is_number() const noexcept { return std::holds_alternative<Number>(data); }
        [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
        [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
        [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(data); }

        [[nodiscard]] const Number&      number() const { return std::get<Number>(data); }
        [[nodiscard]] const std::string& string() const { return std::get<std::string>(data); }
        [[nodiscard]] const Array&       array() const { return std::get<Array>(data); }
        [[nodiscard]] const Object&      object() const { return std::get<Object>(data); }

        [[nodiscard]] bool contains(std::string_view key) const {
            return is_object() && object().count(std::string{key}) != 0;
        }
        [[nodiscard]] const Value& at(std::string_view key) const {
            const auto found = object().find(std::string{key});
            if (found == object().end()) throw std::invalid_argument("missing key '" + std::string{key} + "'");
            return found->second;
        }
    };

    class Parser {
      public:
        explicit Parser(std::string_view text) : text_(text) { }

        Value document() {
            Value v = value();
            skip();
            if (pos_ != text_.size()) fail("trailing characters");
            return v;
        }

      private:
        std::string_view text_;
        size_t           pos_ = 0;

        [[noreturn]] void fail(const std::string& what) const {
            throw std::runtime_error("JSON parse error at offset " + std::to_string(pos_) + ": " + what);
        }
        void skip() {
            while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\n' || text_[pos_] == '\r' || text_[pos_] == '\t')) ++pos_;
        }
        char peek() {
            skip();
            if (pos_ >= text_.size()) fail("unexpected end of input");
            return text_[pos_];
        }
        void expect(char c) {
            if (peek() != c) fail(std::string("expected '") + c + "'");
            ++pos_;
        }
        bool literal(std::string_view word) {
            if (text_.substr(pos_, word.size()) != word) return false;
            pos_ += word.size();
            return true;
        }

        Value value() {
            const char c = peek();
            if (c == '{') return Value{object()};
            if (c == '[') return Value{array()};
            if (c == '"') return Value{string()};
            if (c == '-' || (c >= '0' && c <= '9')) return Value{number()};
            if (literal("true")) return Value{true};
            if (literal("false")) return Value{false};
            if (literal("null")) return Value{nullptr};
            fail("unexpected character");
        }

        Object object() {
            expect('{');
            Object out;
            if (peek() == '}') {
                ++pos_;
                return out;
            }
            for (;;) {
                if (peek() != '"') fail("expected a key");
                std::string key = string();
                expect(':');
                out[key] = value();
                const char c = peek();
                ++pos_;
                if (c == '}') return out;
                if (c != ',') fail("expected ',' or '}'");
            }
        }

        Array array() {
            expect('[');
            Array out;
            if (peek() == ']') {
                ++pos_;
                return out;
            }
            for (;;) {
                out.push_back(value());
                const char c = peek();
                ++pos_;
                if (c == ']') return out;
                if (c != ',') fail("expected ',' or ']'");
            }
        }

        std::string string() {
            expect('"');
            std::string out;
            while (pos_ < text_.size()) {
                const char c = text_[pos_++];
                if (c == '"') return out;
                if (c != '\\') {
                    out += c;
                    continue;
                }
                if (pos_ >= text_.size()) break;
                const char e = text_[pos_++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (pos_ + 4 > text_.size()) fail("bad \\u escape");
                        const unsigned cp = static_cast<unsigned>(std::strtoul(std::string(text_.substr(pos_, 4)).c_str(), nullptr, 16));
                        pos_ += 4;
                        // UTF-8 encode (labels only; surrogate pairs are passed through as-is).
                        if (cp < 0x80) out += static_cast<char>(cp);
                        else if (cp < 0x800) {
                            out += static_cast<char>(0xC0 | (cp >> 6));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        } else {
                            out += static_cast<char>(0xE0 | (cp >> 12));
                            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    default: fail("bad escape");
                }
            }
            fail("unterminated string");
        }

        Number number() {
            const size_t start = pos_;
            bool         integer = true;
            if (text_[pos_] == '-') ++pos_;
            while (pos_ < text_.size()) {
                const char c = text_[pos_];
                if (c >= '0' && c <= '9') ++pos_;
                else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                    integer = false;
                    ++pos_;
                } else break;
            }
            const std::string token(text_.substr(start, pos_ - start));
            char*             end = nullptr;
            Number            n;
            n.value = std::strtod(token.c_str(), &end);
            if (end != token.c_str() + token.size()) fail("bad number '" + token + "'");
            n.is_integer = integer;
            if (integer) n.integer = std::strtoll(token.c_str(), nullptr, 10);
            return n;
        }
    };

    inline Value parse(std::string_view text) {
        std::setlocale(LC_NUMERIC, "C");
        return Parser{text}.document();
    }

} // namespace json_lite
