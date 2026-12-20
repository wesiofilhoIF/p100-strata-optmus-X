#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::optmus {

std::string json_escape(const std::string& s);
std::string json_quote(const std::string& s);
std::string json_bool(bool v);
std::string json_string_array(const std::vector<std::string>& items);

class JsonBuilder {
public:
    void begin_object();
    void end_object();
    void key(const std::string& k);
    void field_str(const std::string& k, const std::string& v);
    void field_int(const std::string& k, int64_t v);
    void field_double(const std::string& k, double v, int precision = 3);
    void field_bool(const std::string& k, bool v);
    void field_null(const std::string& k);
    void field_raw(const std::string& k, const std::string& raw_json);
    void field_str_array(const std::string& k, const std::vector<std::string>& v);
    void field_str_map(const std::string& k, const std::map<std::string, std::string>& m);
    std::string str() const { return out_; }

private:
    void maybe_comma();
    std::string out_;
    std::vector<bool> first_;
};

// Parses a flat JSON object into string/int/bool/null entries (stored as raw string values for
// strings, "true"/"false" for bools, decimal text for numbers, "" with present=false for null).
struct FlatJsonObject {
    std::map<std::string, std::string> strings;
    std::map<std::string, int64_t> ints;
    std::map<std::string, bool> bools;
    std::map<std::string, bool> nulls;

    std::string get_str(const std::string& k, const std::string& def = "") const;
    int64_t get_int(const std::string& k, int64_t def = 0) const;
    bool get_bool(const std::string& k, bool def = false) const;
    bool has(const std::string& k) const;
};

bool parse_flat_json_object(const std::string& text, FlatJsonObject& out, std::string& err);

}  // namespace strata::optmus
