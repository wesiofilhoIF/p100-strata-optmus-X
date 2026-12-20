#include "json_util.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>

namespace strata::optmus {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string json_quote(const std::string& s) {
    return "\"" + json_escape(s) + "\"";
}

std::string json_bool(bool v) {
    return v ? "true" : "false";
}

std::string json_string_array(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += ",";
        out += json_quote(items[i]);
    }
    out += "]";
    return out;
}

void JsonBuilder::maybe_comma() {
    if (!first_.empty()) {
        if (!first_.back()) out_ += ",";
        first_.back() = false;
    }
}

void JsonBuilder::begin_object() {
    out_ += "{";
    first_.push_back(true);
}

void JsonBuilder::end_object() {
    out_ += "}";
    if (!first_.empty()) first_.pop_back();
}

void JsonBuilder::key(const std::string& k) {
    maybe_comma();
    out_ += json_quote(k);
    out_ += ":";
}

void JsonBuilder::field_str(const std::string& k, const std::string& v) {
    key(k);
    out_ += json_quote(v);
}

void JsonBuilder::field_int(const std::string& k, int64_t v) {
    key(k);
    out_ += std::to_string(v);
}

void JsonBuilder::field_double(const std::string& k, double v, int precision) {
    key(k);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    out_ += oss.str();
}

void JsonBuilder::field_bool(const std::string& k, bool v) {
    key(k);
    out_ += json_bool(v);
}

void JsonBuilder::field_null(const std::string& k) {
    key(k);
    out_ += "null";
}

void JsonBuilder::field_raw(const std::string& k, const std::string& raw_json) {
    key(k);
    out_ += raw_json;
}

void JsonBuilder::field_str_array(const std::string& k, const std::vector<std::string>& v) {
    key(k);
    out_ += json_string_array(v);
}

void JsonBuilder::field_str_map(const std::string& k, const std::map<std::string, std::string>& m) {
    key(k);
    out_ += "{";
    bool first = true;
    for (const auto& kv : m) {
        if (!first) out_ += ",";
        first = false;
        out_ += json_quote(kv.first) + ":" + json_quote(kv.second);
    }
    out_ += "}";
}

std::string FlatJsonObject::get_str(const std::string& k, const std::string& def) const {
    auto it = strings.find(k);
    return it != strings.end() ? it->second : def;
}

int64_t FlatJsonObject::get_int(const std::string& k, int64_t def) const {
    auto it = ints.find(k);
    return it != ints.end() ? it->second : def;
}

bool FlatJsonObject::get_bool(const std::string& k, bool def) const {
    auto it = bools.find(k);
    return it != bools.end() ? it->second : def;
}

bool FlatJsonObject::has(const std::string& k) const {
    return strings.count(k) || ints.count(k) || bools.count(k) || nulls.count(k);
}

namespace {

void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
}

bool parse_hex4(const std::string& s, size_t pos, unsigned int& out) {
    if (pos + 4 > s.size()) return false;
    out = 0;
    for (size_t i = 0; i < 4; ++i) {
        char c = s[pos + i];
        out <<= 4;
        if (c >= '0' && c <= '9') out |= static_cast<unsigned int>(c - '0');
        else if (c >= 'a' && c <= 'f') out |= static_cast<unsigned int>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') out |= static_cast<unsigned int>(c - 'A' + 10);
        else return false;
    }
    return true;
}

void append_utf8(std::string& dst, unsigned int cp) {
    if (cp <= 0x7F) {
        dst.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        dst.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        dst.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        dst.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool parse_json_string(const std::string& s, size_t& pos, std::string& out, std::string& err) {
    if (pos >= s.size() || s[pos] != '"') {
        err = "expected '\"' in JSON";
        return false;
    }
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) {
                err = "unterminated escape in JSON string";
                return false;
            }
            char esc = s[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned int cp = 0;
                    if (!parse_hex4(s, pos, cp)) {
                        err = "invalid \\u escape in JSON string";
                        return false;
                    }
                    pos += 4;
                    append_utf8(out, cp);
                    break;
                }
                default:
                    err = "unknown escape sequence in JSON string";
                    return false;
            }
        } else {
            out.push_back(c);
        }
    }
    err = "unterminated JSON string";
    return false;
}

}  // namespace

bool parse_flat_json_object(const std::string& text, FlatJsonObject& out, std::string& err) {
    out = FlatJsonObject{};
    size_t pos = 0;
    skip_ws(text, pos);
    if (pos >= text.size() || text[pos] != '{') {
        err = "expected '{' at start of JSON object";
        return false;
    }
    ++pos;
    skip_ws(text, pos);
    if (pos < text.size() && text[pos] == '}') {
        ++pos;
        skip_ws(text, pos);
        if (pos != text.size()) {
            err = "unexpected trailing characters after JSON object";
            return false;
        }
        return true;
    }
    while (pos < text.size()) {
        skip_ws(text, pos);
        std::string k;
        if (!parse_json_string(text, pos, k, err)) return false;
        skip_ws(text, pos);
        if (pos >= text.size() || text[pos] != ':') {
            err = "expected ':' after JSON key '" + k + "'";
            return false;
        }
        ++pos;
        skip_ws(text, pos);
        if (pos >= text.size()) {
            err = "unexpected end of JSON after key '" + k + "'";
            return false;
        }
        char ch = text[pos];
        if (ch == '"') {
            std::string v;
            if (!parse_json_string(text, pos, v, err)) return false;
            out.strings[k] = v;
        } else if (text.compare(pos, 4, "true") == 0) {
            out.bools[k] = true;
            pos += 4;
        } else if (text.compare(pos, 5, "false") == 0) {
            out.bools[k] = false;
            pos += 5;
        } else if (text.compare(pos, 4, "null") == 0) {
            out.nulls[k] = true;
            pos += 4;
        } else if (ch == '-' || (ch >= '0' && ch <= '9')) {
            size_t start = pos;
            if (text[pos] == '-') ++pos;
            while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) ++pos;
            if (pos == start || (text[start] == '-' && pos == start + 1)) {
                err = "invalid integer for key '" + k + "'";
                return false;
            }
            const std::string num_str = text.substr(start, pos - start);
            char* endp = nullptr;
            long long val = std::strtoll(num_str.c_str(), &endp, 10);
            if (endp == nullptr || *endp != '\0') {
                err = "integer out of range for key '" + k + "'";
                return false;
            }
            out.ints[k] = static_cast<int64_t>(val);
        } else {
            err = "unsupported JSON value for key '" + k + "'";
            return false;
        }
        skip_ws(text, pos);
        if (pos >= text.size()) {
            err = "unterminated JSON object";
            return false;
        }
        if (text[pos] == ',') {
            ++pos;
            continue;
        }
        if (text[pos] == '}') {
            ++pos;
            skip_ws(text, pos);
            if (pos != text.size()) {
                err = "unexpected trailing characters after JSON object";
                return false;
            }
            return true;
        }
        err = "expected ',' or '}' in JSON object";
        return false;
    }
    err = "unterminated JSON object";
    return false;
}

}  // namespace strata::optmus
