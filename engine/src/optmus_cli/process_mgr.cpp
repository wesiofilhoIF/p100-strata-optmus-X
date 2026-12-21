#include "process_mgr.hpp"
#include "json_util.hpp"
#include "xdg_paths.hpp"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <sstream>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace strata::optmus {

namespace {

volatile sig_atomic_t g_child_pid = -1;

bool pid_alive(pid_t pid);

void forward_signal_handler(int sig) {
    pid_t p = static_cast<pid_t>(g_child_pid);
    if (p > 1) ::kill(p, sig);
}

// Identity of a managed process: some argument of its command line must be EXACTLY the signature recorded at launch
// (the full path of server.py, or of the engine binary) or the recorded engine binary. A bare interpreter name such as
// "python3" or a matching basename is NOT enough: it would accept any unrelated python process. An empty signature
// (a state written by something else) never matches.
bool cmdline_matches_state(const std::vector<std::string>& cmdline, const InstanceState& st) {
    if (cmdline.empty()) return false;
    for (const auto& arg : cmdline) {
        if (!st.signature.empty() && arg == st.signature) return true;
        if (!st.engine_bin.empty() && arg == st.engine_bin) return true;
    }
    return false;
}

// /proc/<pid>/stat fields after the ')' of comm: state ppid pgrp session ... starttime(22)
bool read_proc_group_fields(pid_t pid, long long& pgrp, long long& sess, std::string& starttime) {
    std::string text, err;
    if (!read_text_file("/proc/" + std::to_string(static_cast<long long>(pid)) + "/stat", text, err)) return false;
    size_t close_paren = text.rfind(')');
    if (close_paren == std::string::npos || close_paren + 2 >= text.size()) return false;
    std::istringstream iss(text.substr(close_paren + 2));
    std::string tok;
    std::vector<std::string> f;
    while (iss >> tok) f.push_back(tok);
    if (f.size() < 20) return false;
    pgrp = std::strtoll(f[2].c_str(), nullptr, 10);
    sess = std::strtoll(f[3].c_str(), nullptr, 10);
    starttime = f[19];
    return true;
}

// Exclusive lock on <state>.lock so two launch/stop operations cannot interleave read-verify-write of instance.json.
// O_CLOEXEC: the managed child does not keep the lock after exec.
class StateLock {
public:
    StateLock() = default;
    StateLock(const StateLock&) = delete;
    StateLock& operator=(const StateLock&) = delete;
    ~StateLock() { if (fd_ >= 0) ::close(fd_); }
    bool acquire(const std::string& state_file, std::string& err) {
        const std::string path = state_file + ".lock";
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) {
            err = "cannot open lock file '" + path + "': " + std::strerror(errno);
            return false;
        }
        for (int i = 0; i < 100; ++i) {  // up to ~5 s: another operation is usually brief
            if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) return true;
            if (errno != EWOULDBLOCK && errno != EINTR) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        err = "another strata-optmus launch/stop is in progress (lock " + path + ")";
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    void release() { if (fd_ >= 0) { ::close(fd_); fd_ = -1; } }
private:
    int fd_ = -1;
};

// True when pid is the leader of a process group AND session that this program created with setsid() for a background
// launch. Only then is signalling -pid allowed: the group cannot contain anything but the managed tree.
bool owns_group(const InstanceState& st) {
    if (st.pgid <= 1 || st.pgid != st.pid) return false;
    const pid_t pid = static_cast<pid_t>(st.pid);
    return ::getpgid(pid) == pid && ::getsid(pid) == pid;
}

bool group_alive(pid_t pgid) {
    if (pgid <= 1) return false;
    if (::kill(-pgid, 0) == 0) return true;
    return errno == EPERM;
}

// The leader of the group is gone but the group still has live members (typically a strata-optmus-engine whose
// server.py was killed). They are ours only if: no live process owns the pid number any more (so none of them can be a
// new group leader that reused it), every live member of group/session pgid started no earlier than the leader, and
// the leader's pid is not among them. Returns the number of such members, or -1 if any member does not qualify.
int count_orphans(const InstanceState& st) {
    if (st.pgid <= 1 || st.starttime_ticks.empty()) return 0;
    const pid_t pgid = static_cast<pid_t>(st.pgid);
    if (pid_alive(static_cast<pid_t>(st.pid))) return -1;
    const unsigned long long leader_start = std::strtoull(st.starttime_ticks.c_str(), nullptr, 10);
    int n = 0;
    DIR* d = ::opendir("/proc");
    if (!d) return -1;
    while (dirent* e = ::readdir(d)) {
        char* end = nullptr;
        const long v = std::strtol(e->d_name, &end, 10);
        if (!end || *end != '\0' || v <= 1) continue;
        long long pgrp = 0, sess = 0;
        std::string start;
        if (!read_proc_group_fields(static_cast<pid_t>(v), pgrp, sess, start)) continue;
        if (pgrp != pgid && sess != pgid) continue;
        if (pgrp != pgid || sess != pgid || v == pgid || std::strtoull(start.c_str(), nullptr, 10) < leader_start) {
            n = -1;
            break;
        }
        ++n;
    }
    ::closedir(d);
    return n;
}

bool pid_alive(pid_t pid) {
    if (pid <= 1) return false;
    if (::kill(pid, 0) == 0) return true;
    return errno == EPERM;
}

}  // namespace

bool parse_proc_stat_starttime(const std::string& stat_line, std::string& starttime_out) {
    // Field 2 is (comm) which may contain spaces or ')'. Split at the LAST ')'.
    size_t close_paren = stat_line.rfind(')');
    if (close_paren == std::string::npos || close_paren + 2 >= stat_line.size()) return false;
    std::istringstream iss(stat_line.substr(close_paren + 2));
    std::string tok;
    // After ') ', first token is field 3 (state); field 22 (starttime) is index 19 (0-based).
    for (int i = 0; i <= 19; ++i) {
        if (!(iss >> tok)) return false;
    }
    starttime_out = tok;
    return !starttime_out.empty();
}

std::string read_proc_starttime(pid_t pid) {
    if (pid <= 0) return {};
    std::string text, err;
    if (!read_text_file("/proc/" + std::to_string(static_cast<long long>(pid)) + "/stat", text, err)) return {};
    std::string st;
    if (!parse_proc_stat_starttime(text, st)) return {};
    return st;
}

std::vector<std::string> read_proc_cmdline(pid_t pid) {
    std::vector<std::string> out;
    if (pid <= 0) return out;
    std::string raw, err;
    if (!read_text_file("/proc/" + std::to_string(static_cast<long long>(pid)) + "/cmdline", raw, err)) return out;
    size_t start = 0;
    while (start < raw.size()) {
        size_t nul = raw.find('\0', start);
        if (nul == std::string::npos) {
            out.push_back(raw.substr(start));
            break;
        }
        if (nul > start) out.push_back(raw.substr(start, nul - start));
        start = nul + 1;
    }
    return out;
}

int64_t read_proc_rss_kib(pid_t pid) {
    if (pid <= 0) return 0;
    std::string text, err;
    if (!read_text_file("/proc/" + std::to_string(static_cast<long long>(pid)) + "/status", text, err)) return 0;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            size_t i = 6;
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
            return std::strtoll(line.c_str() + i, nullptr, 10);
        }
    }
    return 0;
}

std::string current_iso_utc() {
    std::time_t now = std::time(nullptr);
    struct tm tmbuf {};
    gmtime_r(&now, &tmbuf);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmbuf);
    return std::string(buf);
}

std::string serialize_instance_state(const InstanceState& st) {
    JsonBuilder jb;
    jb.begin_object();
    jb.field_int("pid", st.pid);
    jb.field_int("pgid", st.pgid);
    jb.field_str("starttime_ticks", st.starttime_ticks);
    jb.field_str("mode", st.mode);
    jb.field_str("profile", st.profile);
    jb.field_str("executable", st.executable);
    jb.field_str("engine_bin", st.engine_bin);
    jb.field_str("host", st.host);
    jb.field_int("port", st.port);
    jb.field_str("model_path", st.model_path);
    jb.field_str("kernel_mode", st.kernel_mode);
    jb.field_str("log_file", st.log_file);
    jb.field_str("runconfig_file", st.runconfig_file);
    jb.field_str("started_at_iso", st.started_at_iso);
    jb.field_str("signature", st.signature);
    jb.end_object();
    return jb.str() + "\n";
}

bool parse_instance_state(const std::string& json_text, InstanceState& out, std::string& err) {
    FlatJsonObject obj;
    if (!parse_flat_json_object(json_text, obj, err)) return false;
    out = InstanceState{};
    out.pid = obj.get_int("pid", 0);
    out.pgid = obj.get_int("pgid", 0);
    out.starttime_ticks = obj.get_str("starttime_ticks");
    out.mode = obj.get_str("mode");
    out.profile = obj.get_str("profile");
    out.executable = obj.get_str("executable");
    out.engine_bin = obj.get_str("engine_bin");
    out.host = obj.get_str("host");
    out.port = static_cast<int>(obj.get_int("port", 0));
    out.model_path = obj.get_str("model_path");
    out.kernel_mode = obj.get_str("kernel_mode");
    out.log_file = obj.get_str("log_file");
    out.runconfig_file = obj.get_str("runconfig_file");
    out.started_at_iso = obj.get_str("started_at_iso");
    out.signature = obj.get_str("signature");
    return true;
}

bool load_instance_state(const std::string& path, InstanceState& out, bool& existed, std::string& err) {
    out = InstanceState{};
    // lstat, not file_exists(): a symlink (even a dangling one) is an anomaly to report, never to follow or to ignore (NEW-06)
    struct stat lst {};
    existed = false;
    if (::lstat(path.c_str(), &lst) != 0) {
        if (errno == ENOENT) return true;
        existed = true;
        err = "cannot stat '" + path + "': " + std::strerror(errno);
        return false;
    }
    existed = true;
    if (S_ISLNK(lst.st_mode)) {
        err = "'" + path + "' is a symbolic link; the instance state is never read through links";
        return false;
    }
    std::string text;
    if (!read_regular_file(path, text, err, 1u << 20, /*nofollow=*/true, /*require_own=*/true)) return false;
    return parse_instance_state(text, out, err);
}

VerifyStatus verify_managed_instance(const InstanceState& st, std::string& detail_out) {
    if (st.pid <= 1) {
        detail_out = "invalid PID in instance state";
        return VerifyStatus::NotRunning;
    }
    const pid_t pid = static_cast<pid_t>(st.pid);
    if (!pid_alive(pid)) {
        detail_out = "process " + std::to_string(st.pid) + " is not running";
        return VerifyStatus::NotRunning;
    }
    const std::string cur_start = read_proc_starttime(pid);
    if (cur_start.empty()) {
        detail_out = "cannot read /proc/" + std::to_string(st.pid) + "/stat";
        return VerifyStatus::IdentityMismatch;
    }
    if (st.starttime_ticks.empty()) {
        detail_out = "instance state has no starttime_ticks; cannot prove PID " + std::to_string(st.pid) + " is the process we started";
        return VerifyStatus::IdentityMismatch;
    }
    if (cur_start != st.starttime_ticks) {
        detail_out = "PID " + std::to_string(st.pid) + " was reused by another process (starttime mismatch)";
        return VerifyStatus::StalePidReused;
    }
    const auto cmdline = read_proc_cmdline(pid);
    if (!cmdline_matches_state(cmdline, st)) {
        detail_out = "PID " + std::to_string(st.pid) + " command line does not match managed Optmus instance";
        return VerifyStatus::IdentityMismatch;
    }
    detail_out = "verified running instance (PID " + std::to_string(st.pid) + ")";
    return VerifyStatus::RunningVerified;
}

ExitCode launch_managed(const LaunchSpec& spec,
                        const XdgPaths& xdg,
                        bool foreground,
                        bool dry_run,
                        InstanceState& out_state,
                        std::string& err) {
    out_state = InstanceState{};

    // Serialize launch/stop on this state file (read-verify-write of instance.json must not interleave).
    StateLock lock;
    if (!dry_run) {
        const std::string sdir = std::filesystem::path(xdg.state_file).parent_path().string();
        if (!sdir.empty() && !ensure_private_dir(sdir, err)) return ExitCode::RuntimeError;
        if (!lock.acquire(xdg.state_file, err)) return ExitCode::ProcessStateError;
    }

    // Check existing state first
    InstanceState existing;
    bool existed = false;
    std::string load_err;
    const bool loaded = load_instance_state(xdg.state_file, existing, existed, load_err);
    if (existed && !loaded) {
        // A damaged state file could belong to a live instance: do not guess, do not overwrite it.
        err = "instance state file " + xdg.state_file + " is unreadable or corrupt (" + load_err +
              "); if no strata-optmus process is running, remove it and launch again";
        return ExitCode::ProcessStateError;
    }
    if (loaded && existed) {
        std::string vdetail;
        VerifyStatus vs = verify_managed_instance(existing, vdetail);
        if (vs == VerifyStatus::RunningVerified) {
            err = "a managed strata-optmus instance is already running (PID " + std::to_string(existing.pid) +
                  "). Run 'strata-optmus stop' first.";
            return ExitCode::ProcessStateError;
        }
        if (vs == VerifyStatus::IdentityMismatch) {
            err = "existing state file points to an unverified live process (" + vdetail +
                  "). Refusing to overwrite automatically; inspect " + xdg.state_file;
            return ExitCode::ProcessStateError;
        }
        if (!dry_run) {
            if (vs == VerifyStatus::NotRunning && existing.pgid > 1 && group_alive(static_cast<pid_t>(existing.pgid))) {
                err = "the previous instance (PID " + std::to_string(existing.pid) + ") is gone but its process group " +
                      std::to_string(existing.pgid) + " still has live members (an orphaned engine may hold GPU memory). "
                      "Run 'strata-optmus stop' to clean it up.";
                return ExitCode::ProcessStateError;
            }
            std::string rm_err;
            remove_file_if_exists(xdg.state_file, rm_err);
        }
    }

    if (dry_run) {
        out_state.mode = spec.mode;
        out_state.profile = spec.profile;
        out_state.executable = spec.executable;
        out_state.engine_bin = spec.engine_bin;
        out_state.host = spec.host;
        out_state.port = spec.port;
        out_state.model_path = spec.model_path;
        out_state.kernel_mode = spec.kernel_mode;
        out_state.log_file = xdg.log_file;
        out_state.runconfig_file = spec.write_runconfig ? spec.runconfig_path : "";
        out_state.signature = spec.signature;
        return ExitCode::Ok;
    }

    // Everything below lives in this program's own directories and may hold secrets (the runconfig, the engine
    // log): private directories (0700), private files (0600), no symlink followed.
    for (const std::string* f : {&xdg.state_file, &xdg.log_file}) {
        const std::string dir = std::filesystem::path(*f).parent_path().string();
        if (!dir.empty() && !ensure_private_dir(dir, err)) return ExitCode::RuntimeError;
    }

    if (spec.write_runconfig) {
        if (!write_private_file_atomic(spec.runconfig_path, spec.runconfig_json, err)) {
            return ExitCode::RuntimeError;
        }
    }

    int log_fd = -1;
    if (!foreground) {
        log_fd = open_private_append(xdg.log_file, err);
        if (log_fd < 0) return ExitCode::RuntimeError;
    }

    // Handshake pipe (close-on-exec). The child holds the write end until execvp (or _exit), so EOF on the read end means
    // "setsid() has run" (or the child is gone). Only then is kill(-pid) meaningful: before setsid() the group does not exist.
    int sync_fd[2] = {-1, -1};
    if (!foreground && ::pipe2(sync_fd, O_CLOEXEC) != 0) {
        err = std::string("pipe failed: ") + std::strerror(errno);
        if (log_fd >= 0) ::close(log_fd);
        return ExitCode::RuntimeError;
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        err = std::string("fork failed: ") + std::strerror(errno);
        if (log_fd >= 0) ::close(log_fd);
        if (sync_fd[0] >= 0) { ::close(sync_fd[0]); ::close(sync_fd[1]); }
        return ExitCode::RuntimeError;
    }
    if (pid == 0) {
        if (!foreground) {
            // New session AND process group led by this child: pgid == pid, so the whole tree can be stopped together.
            if (::setsid() < 0) {
                ::dprintf(STDERR_FILENO, "strata-optmus: setsid failed: %s\n", std::strerror(errno));
                _exit(126);
            }
            int devnull = ::open("/dev/null", O_RDONLY);
            if (devnull >= 0) {
                ::dup2(devnull, STDIN_FILENO);
                ::close(devnull);
            }
            ::dup2(log_fd, STDOUT_FILENO);
            ::dup2(log_fd, STDERR_FILENO);
            ::close(log_fd);
        }
        for (const auto& uk : spec.unset_env) ::unsetenv(uk.c_str());
        for (const auto& kv : spec.env) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        std::vector<char*> cargv;
        cargv.reserve(spec.argv.size() + 1);
        for (const auto& a : spec.argv) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::dprintf(STDERR_FILENO, "strata-optmus: exec failed for '%s': %s\n", cargv[0], std::strerror(errno));
        _exit(127);
    }

    if (log_fd >= 0) ::close(log_fd);
    if (sync_fd[0] >= 0) {
        ::close(sync_fd[1]);
        char b;
        ssize_t rn;
        do { rn = ::read(sync_fd[0], &b, 1); } while (rn < 0 && errno == EINTR);
        ::close(sync_fd[0]);
    }
    // Abandon a launched child: SIGKILL (SIGTERM could be ignored and waitpid would then block for as long as the engine
    // runs). The group exists by now (see the handshake), so the whole tree goes; foreground has no group of its own.
    auto abandon_child = [&]() {
        ::kill(foreground ? pid : -pid, SIGKILL);
        if (!foreground) ::kill(pid, SIGKILL);
        int w = 0;
        while (::waitpid(pid, &w, 0) < 0 && errno == EINTR) {}
    };

    InstanceState st;
    st.pid = static_cast<int64_t>(pid);
    st.starttime_ticks = read_proc_starttime(pid);
    st.pgid = foreground ? 0 : static_cast<int64_t>(pid);
    if (st.starttime_ticks.empty()) {
        // Without a start time the instance could never be verified later: do not leave an unmanageable process behind.
        abandon_child();
        err = "cannot read the start time of the launched process (/proc/" + std::to_string(static_cast<long long>(pid)) + "/stat)";
        return ExitCode::RuntimeError;
    }
    st.mode = spec.mode;
    st.profile = spec.profile;
    st.executable = spec.executable;
    st.engine_bin = spec.engine_bin;
    st.host = spec.host;
    st.port = spec.port;
    st.model_path = spec.model_path;
    st.kernel_mode = spec.kernel_mode;
    st.log_file = foreground ? "" : xdg.log_file;
    st.runconfig_file = spec.write_runconfig ? spec.runconfig_path : "";
    st.started_at_iso = current_iso_utc();
    st.signature = spec.signature;

    if (!write_private_file_atomic(xdg.state_file, serialize_instance_state(st), err)) {
        abandon_child();
        return ExitCode::RuntimeError;
    }

    if (foreground) {
        lock.release();  // stop must be able to run while a foreground instance is alive
        g_child_pid = pid;
        struct sigaction sa {};
        sa.sa_handler = forward_signal_handler;
        sigemptyset(&sa.sa_mask);
        struct sigaction old_int {}, old_term {};
        ::sigaction(SIGINT, &sa, &old_int);
        ::sigaction(SIGTERM, &sa, &old_term);

        int status = 0;
        while (::waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) break;
        }
        ::sigaction(SIGINT, &old_int, nullptr);
        ::sigaction(SIGTERM, &old_term, nullptr);
        g_child_pid = -1;

        {   // remove the state only under the lock and only if it still describes THIS instance
            StateLock rl;
            std::string lerr;
            if (rl.acquire(xdg.state_file, lerr)) {
                InstanceState cur;
                bool cur_existed = false;
                std::string cerr;
                if (load_instance_state(xdg.state_file, cur, cur_existed, cerr) && cur_existed &&
                    cur.pid == st.pid && cur.starttime_ticks == st.starttime_ticks) {
                    std::string rm_err;
                    remove_file_if_exists(xdg.state_file, rm_err);
                }
            }
        }
        out_state = st;
        if (WIFEXITED(status)) {
            int code = WEXITSTATUS(status);
            if (code == 0) return ExitCode::Ok;
            err = "managed process exited with status " + std::to_string(code);
            return ExitCode::RuntimeError;
        }
        err = "managed process terminated by signal";
        return ExitCode::RuntimeError;
    }

    // Brief startup health check to catch immediate exec/config failures.
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    int wstatus = 0;
    pid_t wr = ::waitpid(pid, &wstatus, WNOHANG);
    if (wr == pid) {
        std::string rm_err;
        remove_file_if_exists(xdg.state_file, rm_err);
        int code = WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : 128 + WTERMSIG(wstatus);
        err = "process exited immediately with status " + std::to_string(code) +
              "; check logs with 'strata-optmus logs' (" + xdg.log_file + ")";
        return ExitCode::RuntimeError;
    }

    out_state = st;
    return ExitCode::Ok;
}

ExitCode stop_managed(const XdgPaths& xdg,
                      int timeout_sec,
                      bool force,
                      bool dry_run,
                      StopResult& out_res,
                      std::string& err) {
    out_res = StopResult{};
    out_res.dry_run = dry_run;

    StateLock lock;
    if (!dry_run) {
        // always take the lock when the state directory exists (a concurrent launch may be writing the file right now)
        std::error_code dec;
        const std::string sdir = std::filesystem::path(xdg.state_file).parent_path().string();
        if (!sdir.empty() && std::filesystem::is_directory(sdir, dec) && !lock.acquire(xdg.state_file, err))
            return ExitCode::ProcessStateError;
    }

    InstanceState st;
    bool existed = false;
    if (!load_instance_state(xdg.state_file, st, existed, err)) {
        err = "instance state file " + xdg.state_file + " is unreadable or corrupt (" + err +
              "); no process was signalled. Inspect or remove it manually.";
        return ExitCode::ProcessStateError;
    }
    if (!existed) {
        err = "no managed strata-optmus instance state found (" + xdg.state_file + ")";
        return ExitCode::ProcessStateError;
    }

    out_res.pid = st.pid;
    std::string detail;
    VerifyStatus vs = verify_managed_instance(st, detail);
    const pid_t pid = static_cast<pid_t>(st.pid);

    if (vs == VerifyStatus::NotRunning || vs == VerifyStatus::StalePidReused) {
        // The leader is gone. Members of its group may survive (an engine whose server.py was killed): they are
        // cleaned up only when provably ours (count_orphans), never by guessing.
        const int orphans = (vs == VerifyStatus::NotRunning) ? count_orphans(st) : 0;
        if (orphans > 0) {
            if (dry_run) {
                out_res.message = "dry-run: would terminate " + std::to_string(orphans) + " orphaned process(es) of group " +
                                  std::to_string(st.pgid);
                return ExitCode::Ok;
            }
            const pid_t g = static_cast<pid_t>(st.pgid);
            ::kill(-g, SIGTERM);
            bool gone = false;
            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(1, timeout_sec));
            while (std::chrono::steady_clock::now() < dl) {
                if (!group_alive(g)) { gone = true; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (!gone && force && count_orphans(st) > 0) {
                ::kill(-g, SIGKILL);
                out_res.used_sigkill = true;
                for (int i = 0; i < 40 && group_alive(g); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                gone = !group_alive(g);
            }
            if (!gone) {
                err = "orphaned processes of group " + std::to_string(st.pgid) + " did not stop (use --force)";
                return ExitCode::RuntimeError;
            }
            std::string rm_err;
            remove_file_if_exists(xdg.state_file, rm_err);
            out_res.stopped = true;
            out_res.message = "leader already gone; terminated " + std::to_string(orphans) + " orphaned process(es) of group " +
                              std::to_string(st.pgid);
            return ExitCode::Ok;
        }
        if (orphans < 0) {   // also in --dry-run: it must not announce a cleanup the real run would refuse
            out_res.refused = true;
            err = "the instance leader is gone and group " + std::to_string(st.pgid) +
                  " contains processes that cannot be proven to be ours; refusing to signal them. Inspect " + xdg.state_file;
            return ExitCode::ProcessStateError;
        }
        out_res.stale_cleaned = true;
        out_res.message = (vs == VerifyStatus::StalePidReused)
                              ? ("stale state detected (PID reused by another process); no signal sent" +
                                 std::string(dry_run ? " (dry-run: state file kept)" : "; removed stale state file"))
                              : ("process already exited" +
                                 std::string(dry_run ? " (dry-run: state file kept)" : "; removed stale state file"));
        if (!dry_run) {
            std::string rm_err;
            remove_file_if_exists(xdg.state_file, rm_err);
        }
        return ExitCode::Ok;
    }

    if (vs == VerifyStatus::IdentityMismatch) {
        out_res.refused = true;
        out_res.message = "refusing to signal unverified PID " + std::to_string(st.pid) + ": " + detail;
        err = out_res.message;
        return ExitCode::ProcessStateError;
    }

    // Verified. Signal the whole group only when we created it (setsid at launch) and the leader is still pid ==
    // pgid == sid; otherwise (foreground launch) only the verified pid.
    const bool use_group = owns_group(st);
    if (dry_run) {
        out_res.message = std::string("dry-run: would send SIGTERM to verified ") + (use_group ? "process group " : "PID ") +
                          std::to_string(st.pid) + " (" + st.executable + ")";
        return ExitCode::Ok;
    }
    const pid_t target = use_group ? -pid : pid;
    auto stopped_now = [&]() { return use_group ? !group_alive(pid) : !pid_alive(pid); };

    if (::kill(target, SIGTERM) != 0) {
        if (errno == ESRCH) {
            std::string rm_err;
            remove_file_if_exists(xdg.state_file, rm_err);
            out_res.stale_cleaned = true;
            out_res.message = "process exited before SIGTERM; removed stale state file";
            return ExitCode::Ok;
        }
        err = "failed sending SIGTERM to " + std::string(use_group ? "process group " : "PID ") + std::to_string(st.pid) + ": " + std::strerror(errno);
        return ExitCode::RuntimeError;
    }

    const int max_ms = std::max(1, timeout_sec) * 1000;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
    bool gone = false;
    while (std::chrono::steady_clock::now() < deadline) {
        int wst = 0;
        ::waitpid(pid, &wst, WNOHANG);  // reaps the leader when it is our child; harmless otherwise
        if (stopped_now()) {
            gone = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    if (!gone && force) {
        // Re-verify identity right before SIGKILL: the leader must still be the process we started (starttime), and a
        // group is only signalled while its leader still owns it.
        const std::string cur_start = read_proc_starttime(pid);
        const bool leader_ok = !st.starttime_ticks.empty() && cur_start == st.starttime_ticks;
        const bool leader_gone_group_ours = cur_start.empty() && use_group && count_orphans(st) >= 0;
        if (leader_ok || leader_gone_group_ours) {
            if (use_group && leader_ok && !owns_group(st)) {
                out_res.refused = true;
                err = "process group ownership changed before SIGKILL; refusing to kill";
                return ExitCode::ProcessStateError;
            }
            ::kill(target, SIGKILL);
            out_res.used_sigkill = true;
            for (int i = 0; i < 40; ++i) {
                int wst = 0;
                ::waitpid(pid, &wst, WNOHANG);
                if (stopped_now()) {
                    gone = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        } else {
            out_res.refused = true;
            err = "PID changed identity before SIGKILL; refusing to kill";
            return ExitCode::ProcessStateError;
        }
    }

    if (!gone) {
        err = "process " + std::to_string(st.pid) + " did not stop within " + std::to_string(timeout_sec) +
              "s (use --force to send SIGKILL)";
        return ExitCode::RuntimeError;
    }

    std::string rm_err;
    remove_file_if_exists(xdg.state_file, rm_err);
    out_res.stopped = true;
    out_res.message = std::string("stopped ") + (use_group ? "process group " : "PID ") + std::to_string(st.pid) +
                      (out_res.used_sigkill ? " with SIGKILL" : " cleanly");
    return ExitCode::Ok;
}

}  // namespace strata::optmus
