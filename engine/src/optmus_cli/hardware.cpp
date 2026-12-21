#include "hardware.hpp"
#include "xdg_paths.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <netdb.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace strata::optmus {

namespace {

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::vector<std::string> split_char(const std::string& s, char delim) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        size_t pos = s.find(delim, start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

bool has_word(const std::string& haystack, const std::string& needle) {
    std::istringstream iss(haystack);
    std::string tok;
    while (iss >> tok) {
        if (tok == needle) return true;
    }
    return false;
}

int64_t parse_first_int64(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i == s.size()) return 0;
    return std::strtoll(s.c_str() + i, nullptr, 10);
}

std::string read_small_file(const std::string& path) {
    std::string content, err;
    if (!read_text_file(path, content, err)) return {};
    return trim(content);
}

bool check_libcuda_dlopen() {
    void* handle = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (handle != nullptr) {
        ::dlclose(handle);
        return true;
    }
    return false;
}

}  // namespace

bool parse_cpuinfo(const std::string& text, HardwareInfo& hw) {
    std::istringstream iss(text);
    std::string line;
    int processors = 0;
    while (std::getline(iss, line)) {
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = trim(line.substr(0, colon));
        std::string val = trim(line.substr(colon + 1));
        if (key == "processor") {
            ++processors;
        } else if (key == "model name" && hw.cpu_model.empty()) {
            hw.cpu_model = val;
        } else if (key == "flags") {
            if (has_word(val, "avx2")) hw.has_avx2 = true;
            if (has_word(val, "avx512f")) hw.has_avx512f = true;
        }
    }
    hw.cpu_cores = processors;
    return processors > 0 || !hw.cpu_model.empty();
}

bool parse_meminfo(const std::string& text, HardwareInfo& hw) {
    std::istringstream iss(text);
    std::string line;
    bool got_total = false;
    while (std::getline(iss, line)) {
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = trim(line.substr(0, colon));
        int64_t kib = parse_first_int64(line.substr(colon + 1));
        if (key == "MemTotal") {
            hw.ram_total_mib = kib / 1024;
            got_total = true;
        } else if (key == "MemAvailable") {
            hw.ram_available_mib = kib / 1024;
        } else if (key == "SwapTotal") {
            hw.swap_total_mib = kib / 1024;
        } else if (key == "SwapFree") {
            hw.swap_free_mib = kib / 1024;
        }
    }
    return got_total;
}

std::vector<GpuInfo> parse_nvidia_smi_csv(const std::string& csv) {
    std::vector<GpuInfo> out;
    std::istringstream iss(csv);
    std::string line;
    while (std::getline(iss, line)) {
        std::string t = trim(line);
        if (t.empty()) continue;
        auto cols = split_char(t, ',');
        if (cols.size() < 6) continue;
        GpuInfo g;
        g.index = std::atoi(trim(cols[0]).c_str());
        g.name = trim(cols[1]);
        g.memory_total_mib = std::strtoll(trim(cols[2]).c_str(), nullptr, 10);
        g.memory_free_mib = std::strtoll(trim(cols[3]).c_str(), nullptr, 10);
        g.compute_cap = trim(cols[4]);
        g.driver_version = trim(cols[5]);
        std::string lname = to_lower(g.name);
        g.is_p100 = (g.compute_cap == "6.0") && (lname.find("p100") != std::string::npos || lname.find("gp100") != std::string::npos);
        if (!g.is_p100 && g.compute_cap == "6.0") {
            g.is_p100 = true;
        }
        out.push_back(g);
    }
    return out;
}

bool parse_cuda_version_output(const std::string& text, std::string& version_out, int& major_out, int& minor_out) {
    version_out.clear();
    major_out = 0;
    minor_out = 0;
    const std::string marker = "release ";
    size_t pos = text.find(marker);
    if (pos == std::string::npos) return false;
    pos += marker.size();
    size_t end = pos;
    while (end < text.size() && (std::isdigit(static_cast<unsigned char>(text[end])) || text[end] == '.')) ++end;
    if (end == pos) return false;
    version_out = text.substr(pos, end - pos);
    auto parts = split_char(version_out, '.');
    if (parts.empty()) return false;
    major_out = std::atoi(parts[0].c_str());
    if (parts.size() >= 2) minor_out = std::atoi(parts[1].c_str());
    return major_out > 0;
}

bool is_p100_pci_device(const std::string& vendor_hex, const std::string& device_hex, std::string& label_out) {
    std::string v = to_lower(trim(vendor_hex));
    std::string d = to_lower(trim(device_hex));
    if (v != "0x10de") return false;
    if (d == "0x15f8") {
        label_out = "NVIDIA Tesla P100 PCIe 16GB (GP100)";
        return true;
    }
    if (d == "0x15f7") {
        label_out = "NVIDIA Tesla P100 PCIe 12GB (GP100)";
        return true;
    }
    if (d == "0x15f9") {
        label_out = "NVIDIA Tesla P100 SXM2 16GB (GP100)";
        return true;
    }
    label_out = "NVIDIA PCI device (" + d + ")";
    return false;
}

bool is_executable_file(const std::string& path) {
    if (path.empty()) return false;
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return ::access(path.c_str(), X_OK) == 0;
}

std::string find_in_path(const std::string& name, const std::string& path_env) {
    if (name.empty() || path_env.empty()) return {};
    for (const auto& dir : split_char(path_env, ':')) {
        if (dir.empty()) continue;
        std::string cand = (dir.back() == '/') ? (dir + name) : (dir + "/" + name);
        if (is_executable_file(cand)) return cand;
    }
    return {};
}

bool run_command_ex(const CommandSpec& spec, CommandResult& res) {
    res = CommandResult{};
    if (spec.argv.empty()) {
        res.error = "empty command";
        return false;
    }
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
        res.error = std::string("pipe failed: ") + std::strerror(errno);
        return false;
    }
    const auto t_start = std::chrono::steady_clock::now();
    pid_t pid = ::fork();
    if (pid < 0) {
        res.error = std::string("fork failed: ") + std::strerror(errno);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return false;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::setpgid(0, 0);  // own process group: a timeout can then take down the whole tree, not only the direct child
        int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        for (const auto& k : spec.unset_env) ::unsetenv(k.c_str());
        for (const auto& kv : spec.env) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        std::vector<char*> cargv;
        cargv.reserve(spec.argv.size() + 1);
        for (const auto& a : spec.argv) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        _exit(127);
    }

    ::setpgid(pid, pid);  // also from the parent: closes the race with the child's own call
    ::close(pipefd[1]);
    int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    const auto deadline = t_start + std::chrono::milliseconds(spec.timeout_ms);
    const size_t max_out = spec.max_output_bytes > 0 ? spec.max_output_bytes : (size_t{1} << 20);
    bool eof = false;
    char buf[4096];

    while (!eof) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            break;
        }
        int remain_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd {};
        pfd.fd = pipefd[0];
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, remain_ms > 0 ? remain_ms : 1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr > 0) {
            while (true) {
                ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
                if (n > 0) {
                    // Keep draining past the cap so the child never blocks on a full pipe.
                    if (res.output.size() < max_out) {
                        res.output.append(buf, static_cast<size_t>(n));
                    } else {
                        res.truncated = true;
                    }
                } else if (n == 0) {
                    eof = true;
                    break;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                } else if (errno == EINTR) {
                    continue;
                } else {
                    eof = true;
                    break;
                }
            }
        }
    }
    ::close(pipefd[0]);

    if (res.timed_out) {
        // pid is the leader of a group we created just above (pgid == pid): kill the group, then make sure of the leader.
        if (::getpgid(pid) == pid) ::kill(-pid, SIGKILL);
        ::kill(pid, SIGKILL);
    }

    int status = 0;
    struct rusage ru {};
    pid_t wr;
    while ((wr = ::wait4(pid, &status, 0, &ru)) < 0) {
        if (errno != EINTR) {
            res.error = std::string("wait4 failed: ") + std::strerror(errno);
            return false;
        }
    }
    (void)wr;
    res.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    res.max_rss_kib = static_cast<int64_t>(ru.ru_maxrss);  // KiB on Linux
    if (res.timed_out) {
        res.error = "command timed out";
        return false;
    }
    if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
        return true;
    }
    if (WIFSIGNALED(status)) {
        res.exit_code = 128 + WTERMSIG(status);
        return true;
    }
    res.error = "command terminated abnormally";
    return false;
}

bool run_command_capture(const std::vector<std::string>& argv,
                         std::string& stdout_out,
                         int& exit_code_out,
                         std::string& err,
                         int timeout_ms) {
    CommandSpec spec;
    spec.argv = argv;
    spec.timeout_ms = timeout_ms;
    CommandResult res;
    const bool ok = run_command_ex(spec, res);
    stdout_out = res.output;
    exit_code_out = res.exit_code;
    err = res.error;
    return ok;
}

bool is_tcp_port_listening(const std::string& host, int port, int timeout_ms) {
    if (port < 1 || port > 65535) return false;
    std::string target = host.empty() ? "127.0.0.1" : host;
    if (target == "0.0.0.0") target = "127.0.0.1";
    if (target == "::") target = "::1";

    struct addrinfo hints {};
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    if (::getaddrinfo(target.c_str(), port_str.c_str(), &hints, &res) != 0 || res == nullptr) {
        return false;
    }
    bool listening = false;
    for (struct addrinfo* p = res; p != nullptr && !listening; p = p->ai_next) {
        int fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
        if (rc == 0) {
            listening = true;
        } else if (errno == EINPROGRESS) {
            struct pollfd pfd {};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            if (::poll(&pfd, 1, timeout_ms) > 0) {
                int so_err = 0;
                socklen_t len = sizeof(so_err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 && so_err == 0) {
                    listening = true;
                }
            }
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);
    return listening;
}

HardwareInfo detect_hardware(const std::string& python_bin) {
    HardwareInfo hw;
    const char* path_c = std::getenv("PATH");
    const std::string path_env = path_c ? path_c : "";

    std::string cpuinfo, meminfo, err;
    if (read_text_file("/proc/cpuinfo", cpuinfo, err)) parse_cpuinfo(cpuinfo, hw);
    if (read_text_file("/proc/meminfo", meminfo, err)) parse_meminfo(meminfo, hw);

    hw.libcuda_available = check_libcuda_dlopen();

    // nvidia-smi probe (safe execvp, never shell)
    const std::string smi = find_in_path("nvidia-smi", path_env);
    if (!smi.empty()) {
        hw.nvidia_smi_found = true;
        std::string out;
        int rc = -1;
        if (run_command_capture({smi,
                                 "--query-gpu=index,name,memory.total,memory.free,compute_cap,driver_version",
                                 "--format=csv,noheader,nounits"},
                                out, rc, err, 4000) &&
            rc == 0) {
            hw.gpus = parse_nvidia_smi_csv(out);
        }
    }

    // PCI scan for NVIDIA GPUs even when no driver/nvidia-smi is loaded
    std::error_code ec;
    const std::filesystem::path pci_root("/sys/bus/pci/devices");
    if (std::filesystem::exists(pci_root, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(pci_root, ec)) {
            if (ec) break;
            std::string vendor = read_small_file((entry.path() / "vendor").string());
            if (to_lower(vendor) != "0x10de") continue;
            std::string dev = read_small_file((entry.path() / "device").string());
            PciNvidiaDevice pd;
            pd.slot = entry.path().filename().string();
            pd.vendor_id = vendor;
            pd.device_id = dev;
            pd.is_p100 = is_p100_pci_device(vendor, dev, pd.label);
            hw.pci_nvidia_devices.push_back(pd);
        }
    }

    // CUDA toolkit probe (prefer CUDA 12.x for sm_60!)
    std::vector<std::string> nvcc_candidates;
    if (const char* cuda_home = std::getenv("CUDA_HOME"); cuda_home && *cuda_home) {
        nvcc_candidates.push_back(std::string(cuda_home) + "/bin/nvcc");
    }
    nvcc_candidates.push_back("/opt/cuda-12.8/bin/nvcc");
    nvcc_candidates.push_back("/opt/cuda-12.9/bin/nvcc");
    nvcc_candidates.push_back("/opt/cuda-12.6/bin/nvcc");
    nvcc_candidates.push_back("/opt/cuda/bin/nvcc");
    std::string path_nvcc = find_in_path("nvcc", path_env);
    if (!path_nvcc.empty()) nvcc_candidates.push_back(path_nvcc);

    std::string fallback_nvcc, fallback_ver;
    int fallback_maj = 0, fallback_min = 0;
    for (const auto& cand : nvcc_candidates) {
        if (!is_executable_file(cand)) continue;
        std::string out;
        int rc = -1;
        if (!run_command_capture({cand, "--version"}, out, rc, err, 4000) || rc != 0) continue;
        std::string ver;
        int maj = 0, min = 0;
        if (!parse_cuda_version_output(out, ver, maj, min)) continue;
        if (maj == 12) {
            hw.nvcc_path = cand;
            hw.cuda_version = ver;
            hw.cuda_major = maj;
            hw.cuda_minor = min;
            hw.cuda_sm60_capable = true;
            break;
        }
        if (fallback_nvcc.empty()) {
            fallback_nvcc = cand;
            fallback_ver = ver;
            fallback_maj = maj;
            fallback_min = min;
        }
    }
    if (hw.nvcc_path.empty() && !fallback_nvcc.empty()) {
        hw.nvcc_path = fallback_nvcc;
        hw.cuda_version = fallback_ver;
        hw.cuda_major = fallback_maj;
        hw.cuda_minor = fallback_min;
        hw.cuda_sm60_capable = (fallback_maj == 12);
    }

    hw.has_cmake = !find_in_path("cmake", path_env).empty();
    hw.has_ninja = !find_in_path("ninja", path_env).empty();
    hw.has_gxx14 = is_executable_file("/usr/bin/g++-14") || !find_in_path("g++-14", path_env).empty();
    hw.has_gcc14 = is_executable_file("/usr/bin/gcc-14") || !find_in_path("gcc-14", path_env).empty();

    std::string py_path = python_bin.empty() ? "python3" : python_bin;
    if (py_path.find('/') != std::string::npos) {
        hw.has_python3 = is_executable_file(py_path);
    } else {
        py_path = find_in_path(py_path, path_env);
        hw.has_python3 = !py_path.empty();
    }
    if (hw.has_python3) {
        const std::string probe_code =
            "import importlib.util\n"
            "mods = ('jinja2','yaml','regex','psutil','requests','numpy','PIL')\n"
            "print(','.join(m for m in mods if importlib.util.find_spec(m) is None))\n";
        std::string out;
        int rc = -1;
        if (run_command_capture({py_path, "-c", probe_code}, out, rc, err, 4000) && rc == 0) {
            std::string trimmed = trim(out);
            if (!trimmed.empty()) {
                hw.missing_server_py_modules = split_char(trimmed, ',');
            }
        }
    }

    hw.hub_port_20120_listening = is_tcp_port_listening("127.0.0.1", kHubReservedPort, 120);
    return hw;
}

}  // namespace strata::optmus
