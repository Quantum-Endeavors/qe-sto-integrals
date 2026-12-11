#pragma once

/*
 * Minimal strict JSON reader for plan files.
 *
 * The plan format is small (objects, arrays, numbers, strings, booleans,
 * null) and the two things that matter here are exactness and kind
 * fidelity: numbers are parsed with std::from_chars (correctly rounded, like
 * Python's float()) and remember whether they were written as an integer or
 * a floating-point literal — Python's json keeps that distinction too, and
 * the cache definition hash depends on it (an option written as 40 hashes
 * differently from 40.0). No dependency beyond the standard library.
 */

#include <charconv>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ft_eri::json {

    struct Value;
    using Array  = std::vector<Value>;
    using Object = std::map<std::string, Value>; // sorted keys, like json.dumps(sort_keys=True)

    struct Number {
        double  value      = 0.0;
        int64_t integer    = 0;
        bool    is_integer = false; // written without '.', 'e' or 'E'
    };

    struct Value {
        std::variant<std::nullptr_t, bool, Number, std::string, Array, Object> data;

        [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(data); }
        [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(data); }
        [[nodiscard]] bool is_number() const noexcept { return std::holds_alternative<Number>(data); }
        [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
        [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
        [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(data); }

        [[nodiscard]] const Number& number() const { return std::get<Number>(data); }
        [[nodiscard]] const std::string& string() const { return std::get<std::string>(data); }
        [[nodiscard]] const Array& array() const { return std::get<Array>(data); }
        [[nodiscard]] const Object& object() const { return std::get<Object>(data); }
        [[nodiscard]] bool boolean() const { return std::get<bool>(data); }

        [[nodiscard]] bool contains(std::string_view key) const {
            return is_object() && object().find(std::string{key}) != object().end();
        }
        [[nodiscard]] const Value& at(std::string_view key) const {
            const Object& members = object();
            const auto    found   = members.find(std::string{key});
            if (found == members.end()) {
                throw std::runtime_error("plan is missing the key '" + std::string{key} + "'");
            }
            return found->second;
        }
    };

    class Parser {
      public:
        explicit Parser(std::string_view text) : text_(text) { }

        [[nodiscard]] Value parse_document() {
            Value value = parse_value();
            skip_space();
            if (position_ != text_.size()) {
                fail("trailing characters after the JSON document");
            }
            return value;
        }

      private:
        [[noreturn]] void fail(const std::string& what) const {
            throw std::runtime_error("JSON parse error at offset " + std::to_string(position_) + ": " + what);
        }

        void skip_space() {
            while (position_ < text_.size()) {
                const char c = text_[position_];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                    ++position_;
                } else {
                    break;
                }
            }
        }

        [[nodiscard]] char peek() const {
            if (position_ >= text_.size()) {
                fail("unexpected end of input");
            }
            return text_[position_];
        }

        void expect(char c) {
            if (peek() != c) {
                fail(std::string{"expected '"} + c + "'");
            }
            ++position_;
        }

        [[nodiscard]] Value parse_value() {
            skip_space();
            const char c = peek();
            if (c == '{') return Value{parse_object()};
            if (c == '[') return Value{parse_array()};
            if (c == '"') return Value{parse_string()};
            if (c == 't') { consume_literal("true"); return Value{true}; }
            if (c == 'f') { consume_literal("false"); return Value{false}; }
            if (c == 'n') { consume_literal("null"); return Value{nullptr}; }
            if (c == '-' || (c >= '0' && c <= '9')) return Value{parse_number()};
            fail("unexpected character");
        }

        void consume_literal(std::string_view literal) {
            if (text_.substr(position_, literal.size()) != literal) {
                fail("invalid literal");
            }
            position_ += literal.size();
        }

        [[nodiscard]] Object parse_object() {
            expect('{');
            Object members;
            skip_space();
            if (peek() == '}') {
                ++position_;
                return members;
            }
            while (true) {
                skip_space();
                std::string key = parse_string();
                skip_space();
                expect(':');
                Value value = parse_value();
                if (!members.emplace(std::move(key), std::move(value)).second) {
                    fail("duplicate object key");
                }
                skip_space();
                const char c = peek();
                ++position_;
                if (c == '}') return members;
                if (c != ',') fail("expected ',' or '}'");
            }
        }

        [[nodiscard]] Array parse_array() {
            expect('[');
            Array items;
            skip_space();
            if (peek() == ']') {
                ++position_;
                return items;
            }
            while (true) {
                items.push_back(parse_value());
                skip_space();
                const char c = peek();
                ++position_;
                if (c == ']') return items;
                if (c != ',') fail("expected ',' or ']'");
            }
        }

        [[nodiscard]] std::string parse_string() {
            expect('"');
            std::string out;
            while (true) {
                const char c = peek();
                ++position_;
                if (c == '"') return out;
                if (c == '\\') {
                    const char e = peek();
                    ++position_;
                    switch (e) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            if (position_ + 4 > text_.size()) fail("truncated \\u escape");
                            unsigned code = 0;
                            const auto result = std::from_chars(text_.data() + position_, text_.data() + position_ + 4, code, 16);
                            if (result.ptr != text_.data() + position_ + 4) fail("invalid \\u escape");
                            position_ += 4;
                            // Plans are ASCII; encode the code point as UTF-8 for completeness.
                            if (code < 0x80) {
                                out.push_back(static_cast<char>(code));
                            } else if (code < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                            }
                            break;
                        }
                        default: fail("invalid escape sequence");
                    }
                } else {
                    out.push_back(c);
                }
            }
        }

        [[nodiscard]] Number parse_number() {
            const size_t begin = position_;
            if (peek() == '-') ++position_;
            bool is_integer = true;
            while (position_ < text_.size()) {
                const char c = text_[position_];
                if (c >= '0' && c <= '9') {
                    ++position_;
                } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                    is_integer = false;
                    ++position_;
                } else {
                    break;
                }
            }
            const std::string_view token = text_.substr(begin, position_ - begin);
            Number number;
            number.is_integer = is_integer;
            const auto result = std::from_chars(token.data(), token.data() + token.size(), number.value);
            if (result.ec != std::errc{} || result.ptr != token.data() + token.size()) {
                fail("invalid number '" + std::string{token} + "'");
            }
            if (is_integer) {
                const auto int_result = std::from_chars(token.data(), token.data() + token.size(), number.integer);
                if (int_result.ec != std::errc{} || int_result.ptr != token.data() + token.size()) {
                    fail("integer literal out of range: " + std::string{token});
                }
            }
            return number;
        }

        std::string_view text_;
        size_t           position_ = 0;
    };

    [[nodiscard]] inline Value parse(std::string_view text) {
        return Parser{text}.parse_document();
    }

} // namespace ft_eri::json
