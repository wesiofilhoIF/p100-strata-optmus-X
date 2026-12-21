#include "xdg_paths.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#include <sys/stat.h>
#include <sys/types.h>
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

bool write_all_fd(int fd, const char* data, size_t n) {
    while (n > 0) {
        const ssize_t w = ::write(fd, data, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        data += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

void fsync_parent_dir(const std::string& file_path) {
    std::filesystem::path parent = std::filesystem::path(file_path).parent_path();
    if (parent.empty()) parent = ".";
    const int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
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

// Creates every missing component with mode 0700 (the process umask can only make it stricter). An existing
// directory is never touched; use ensure_private_dir() for the directories this program owns.
bool ensure_dir(const std::string& dir_path, std::string& err) {
    if (dir_path.empty()) return true;
    std::error_code ec;
    if (std::filesystem::is_directory(dir_path, ec)) return true;

    std::filesystem::path p = std::filesystem::path(dir_path).lexically_normal();
    if (!p.has_filename() && p.has_parent_path()) p = p.parent_path();
    std::vector<std::filesystem::path> missing;
    for (std::filesystem::path cur = p; !cur.empty(); cur = cur.parent_path()) {
        std::error_code e2;
        if (std::filesystem::exists(cur, e2)) break;
        missing.push_back(cur);
        if (cur == cur.parent_path()) break;
    }
    for (auto it = missing.rbegin(); it != missing.rend(); ++it) {
        if (::mkdir(it->c_str(), 0700) == 0) {
            // An extreme umask (e.g. 0777) strips even the owner's bits from the mode above: restore 0700 on what we created.
            if (::chmod(it->c_str(), 0700) != 0) {
                err = "cannot set mode 0700 on '" + it->string() + "': " + std::strerror(errno);
                return false;
            }
        } else if (errno != EEXIST) {
            err = "cannot create directory '" + it->string() + "': " + std::strerror(errno);
            return false;
        }
    }
    if (!std::filesystem::is_directory(p, ec)) {
        err = "'" + dir_path + "' exists but is not a directory";
        return false;
    }
    return true;
}

// A directory that holds this program's own state (config with the API key, logs, runconfig). It must be a
// directory owned by the current user; loose group/other permission bits are removed. A symbolic link to such a
// directory is accepted (users do move logs to a larger disk); a link to somebody else's directory is refused.
bool ensure_private_dir(const std::string& dir_path, std::string& err) {
    if (!ensure_dir(dir_path, err)) return false;
    // One descriptor for check and chmod: the directory cannot be swapped for another object in between.
    const int fd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) {
        err = errno == ENOTDIR ? "'" + dir_path + "' is not a directory" : "cannot open '" + dir_path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    bool ok = true;
    if (::fstat(fd, &st) != 0) {
        err = "cannot stat '" + dir_path + "': " + std::strerror(errno);
        ok = false;
    } else if (!S_ISDIR(st.st_mode)) {
        err = "'" + dir_path + "' is not a directory";
        ok = false;
    } else if (st.st_uid != ::geteuid()) {
        err = "refusing to use '" + dir_path + "': it is owned by uid " + std::to_string(static_cast<long long>(st.st_uid)) +
              ", not by the current user";
        ok = false;
    } else if ((st.st_mode & 077) != 0) {
        const mode_t tightened = (st.st_mode & 07777 & ~static_cast<mode_t>(077)) | 0700;
        if (::fchmod(fd, tightened) != 0) {
            err = "cannot restrict permissions of '" + dir_path + "': " + std::strerror(errno);
            ok = false;
        }
    }
    ::close(fd);
    return ok;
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

bool read_regular_file(const std::string& path, std::string& out, std::string& err, size_t max_bytes, bool nofollow,
                       bool require_own) {
    out.clear();
    // O_NONBLOCK: opening a FIFO must not hang; it is refused right after by the S_ISREG check.
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | (nofollow ? O_NOFOLLOW : 0));
    if (fd < 0) {
        err = (errno == ELOOP ? "refusing to follow a symbolic link at '" + path + "'"
                              : "cannot open '" + path + "' for reading: " + std::strerror(errno));
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = "'" + path + "' is not a regular file";
        ::close(fd);
        return false;
    }
    if (require_own && st.st_uid != ::geteuid()) {
        err = "refusing to read '" + path + "': it is owned by another user";
        ::close(fd);
        return false;
    }
    if (static_cast<uint64_t>(st.st_size) > max_bytes) {
        err = "'" + path + "' is too large (max " + std::to_string(max_bytes) + " bytes)";
        ::close(fd);
        return false;
    }
    char buf[65536];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "failed reading '" + path + "': " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        out.append(buf, static_cast<size_t>(n));
        if (out.size() > max_bytes) {   // grew while reading
            err = "'" + path + "' is too large (max " + std::to_string(max_bytes) + " bytes)";
            ::close(fd);
            return false;
        }
    }
    ::close(fd);
    return true;
}

bool read_text_file(const std::string& path, std::string& out, std::string& err) {
    return read_regular_file(path, out, err, 64u << 20, /*nofollow=*/false, /*require_own=*/false);
}

// Crash-safe replacement: the data goes to a new file in the same directory (O_EXCL|O_NOFOLLOW, so a pre-planted
// file or symlink is never written through), is fsync()ed, and is renamed over the target. The result has exactly
// `mode` (default 0600) whatever the umask or the previous file was. A symlink or a non-regular file at the target
// is refused instead of being silently replaced.
bool write_file_atomic(const std::string& path, const std::string& content, std::string& err, mode_t mode) {
    if (!ensure_parent_dir(path, err)) return false;

    struct stat lst {};
    if (::lstat(path.c_str(), &lst) == 0) {
        if (S_ISLNK(lst.st_mode)) {
            err = "refusing to replace symbolic link '" + path + "'; remove the link or point the option at the real file";
            return false;
        }
        if (!S_ISREG(lst.st_mode)) {
            err = "refusing to replace '" + path + "': it is not a regular file";
            return false;
        }
    } else if (errno != ENOENT) {
        err = "cannot stat '" + path + "': " + std::strerror(errno);
        return false;
    }

    int fd = -1;
    std::string tmp;
    for (int attempt = 0; attempt < 16 && fd < 0; ++attempt) {
        tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) +
              (attempt == 0 ? std::string() : "." + std::to_string(attempt));
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
        if (fd < 0 && errno != EEXIST) {
            err = "cannot create temporary file '" + tmp + "': " + std::strerror(errno);
            return false;
        }
    }
    if (fd < 0) {
        err = "cannot create a unique temporary file next to '" + path + "'";
        return false;
    }
    auto fail = [&](const std::string& msg) {
        err = msg + ": " + std::strerror(errno);
        ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    };
    if (::fchmod(fd, mode) != 0) return fail("cannot set permissions on '" + tmp + "'");
    if (!write_all_fd(fd, content.data(), content.size())) return fail("failed writing temporary file '" + tmp + "'");
    if (::fsync(fd) != 0) return fail("failed flushing temporary file '" + tmp + "'");
    if (::close(fd) != 0) {
        err = "failed closing temporary file '" + tmp + "': " + std::strerror(errno);
        ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "cannot replace '" + path + "': " + std::strerror(errno);
        ::unlink(tmp.c_str());
        return false;
    }
    fsync_parent_dir(path);
    return true;
}

// For files that may hold secrets and live in one of this program's own directories.
bool write_private_file_atomic(const std::string& path, const std::string& content, std::string& err) {
    std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty() && !ensure_private_dir(parent.string(), err)) return false;
    return write_file_atomic(path, content, err, 0600);
}

// Opens (creating it 0600 if needed) a file for appending; never follows a symlink. An older, looser file that is
// ours is tightened to 0600. Returns the descriptor or -1 with err set.
int open_private_append(const std::string& path, std::string& err) {
    std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty() && !ensure_private_dir(parent.string(), err)) return -1;
    const int fd = ::open(path.c_str(), O_CREAT | O_APPEND | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cannot open '" + path + "': " + std::strerror(errno);
        return -1;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err = "cannot stat '" + path + "': " + std::strerror(errno);
        ::close(fd);
        return -1;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "refusing to log into '" + path + "': not a regular file";
        ::close(fd);
        return -1;
    }
    if (st.st_uid != ::geteuid()) {
        err = "refusing to log into '" + path + "': it is owned by another user";
        ::close(fd);
        return -1;
    }
    // A log written by an older version may be 0644. If it cannot be tightened (a filesystem without permission bits),
    // refuse rather than keep writing server output into a file other users can read.
    if ((st.st_mode & 077) != 0 && ::fchmod(fd, 0600) != 0) {
        err = "cannot restrict '" + path + "' to mode 0600: " + std::strerror(errno);
        ::close(fd);
        return -1;
    }
    return fd;
}

// Empties a log file the user owns. Never follows a symlink and never touches anything but a regular file: the check is made on the
// opened descriptor, so a path swapped after the check cannot redirect the truncation. A missing file is not an error (the caller
// reports "nothing to clear"); a dangling or planted symlink is.
bool truncate_private_file(const std::string& path, std::string& err) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ENOENT) return true;
        err = errno == ELOOP ? "refusing to truncate '" + path + "': it is a symbolic link"
                             : "cannot truncate '" + path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = "refusing to truncate '" + path + "': not a regular file";
        ::close(fd);
        return false;
    }
    if (st.st_uid != ::geteuid()) {
        err = "refusing to truncate '" + path + "': it is owned by another user";
        ::close(fd);
        return false;
    }
    if (::ftruncate(fd, 0) != 0) {
        err = "cannot truncate '" + path + "': " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    if ((st.st_mode & 077) != 0) (void)::fchmod(fd, 0600);
    ::close(fd);
    return true;
}

// Permission bits of a path (without following a final symlink), or -1 when it does not exist.
int path_mode_bits(const std::string& path) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) return -1;
    return static_cast<int>(st.st_mode & 07777);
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
