#pragma once

#include "cli_types.hpp"

#include <string>
#include <vector>

namespace strata::optmus {

Config default_config();
bool parse_config_toml(const std::string& text, Config& out, std::string& err);
bool load_config_file(const std::string& path, Config& out, bool& existed, std::string& err);
std::string serialize_config_toml(const Config& cfg);
bool save_config_file(const std::string& path, const Config& cfg, std::string& err);

bool validate_config(const Config& cfg,
                     std::vector<std::string>& errors,
                     std::vector<std::string>& warnings);

std::vector<std::string> list_config_keys();
bool config_get(const Config& cfg, const std::string& key, std::string& value, std::string& err);
bool config_set(Config& cfg, const std::string& key, const std::string& raw_value, std::string& err);
bool config_unset(Config& cfg, const std::string& key, std::string& err);

}  // namespace strata::optmus
