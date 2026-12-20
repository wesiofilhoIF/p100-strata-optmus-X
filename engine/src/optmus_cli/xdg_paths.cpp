#include "xdg_paths.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

extern char** environ;

namespace strata::optmus {

namespace {

std::string env_get(const EnvMap& env, const char* name) {
    auto it = env.find(name);
    if (it != env.end() && !it->second.empty()) return it->second;
    return {};
}

std::string join_path(const std::string& base, const std::string& leaf) {
    if (base.empty()) return leaf;
    if (base.back() == '/') return base + leaf;
    return base + "/" + leaf;
}

}  // namespace

XdgPaths resolve_xdg_paths(const EnvMap& env) {
    std::string home = env_get(env, "HOME");
    if (home.empty()) home = "/tmp";

    std::string cfg_root = env_get(env, "XDG_CONFIG_HOME");
    if (cfg_root.empty() || cfg_root[0] != '/') cfg_root = join_path(home, ".config");

    std::string state_root = env_get(env, "XDG_STATE_HOME");
    if (state_root.empty() || state_root[0] != '/') state_root = join_path(home, ".local/state");

    std::string cache_root = env_get(env, "XDG_CACHE_HOME");
    if (cache_root.empty() || cache_root[0] != '/') cache_root = join_path(home, ".cache");

    XdgPaths p;
    p.config_dir = join_path(cfg_root, "strata-optmus");
    p.state_dir = join_path(state_root, "strata-optmus");
    p.cache_dir = join_path(cache_root, "strata-optmus");
    p.config_file = join_path(p.config_dir, "config.toml");
    p.state_file = join_path(p.state_dir, "instance.json");
    p.runconfig_file = join_path(p.state_dir, "runconfig.json");
    p.log_file = join_path(p.state_dir, "logs/strata-optmus.log");
    p.bench_dir = join_path(p.cache_dir, "benchmarks");
    return p;
}

XdgPaths resolve_xdg_paths_from_process() {
    EnvMap env;
    if (environ != nullptr) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            std::string entry(*ep);
            size_t eq = entry.find('=');
            if (eq != std::string::npos) {
                env[entry.substr(0, eq)] = entry.substr(eq + 1);
            }
        }
    }
    return resolve_xdg_paths(env);
}

bool ensure_dir(const std::string& dir_path, std::string& err) {
    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    if (ec) {
        err = "cannot create directory '" + dir_path + "': " + ec.message();
        return false;
    }
    return true;
}

bool ensure_parent_dir(const std::string& file_path, std::string& err) {
    std::filesystem::path p(file_path);
    if (!p.has_parent_path()) return true;
    return ensure_dir(p.parent_path().string(), err);
}

bool file_exists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

bool read_text_file(const std::string& path, std::string& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open '" + path + "' for reading: " + std::strerror(errno);
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    if (ifs.bad()) {
        err = "failed reading '" + path + "'";
        return false;
    }
    return true;
}

bool write_file_atomic(const std::string& path, const std::string& content, std::string& err) {
    if (!ensure_parent_dir(path, err)) return false;
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err = "cannot open temporary file '" + tmp + "' for writing: " + std::strerror(errno);
            return false;
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs) {
            err = "failed writing temporary file '" + tmp + "'";
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "cannot replace '" + path + "': " + std::strerror(errno);
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

bool remove_file_if_exists(const std::string& path, std::string& err) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return true;
    std::filesystem::remove(path, ec);
    if (ec) {
        err = "cannot remove '" + path + "': " + ec.message();
        return false;
    }
    return true;
}

}  // namespace strata::optmus
