// tests/core/native_dense_zero_heads_test.cpp - STRATA_ZERO_ATTN_HEADS masks selected attention heads
// in blk.<layer>.attn_output.weight at load time (both plain Q8_0 and STRATA_Q8_INPLACE=1 packed layouts).
// Ported from zzzprojectpage/P100-Strata-Special-Kernels, commit 511a175 (MITNC-1.0, see notices/P100-STRATA-SPECIAL-KERNELS.txt).
#include "gguf_fixture.hpp"

#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::NativeDense;
using strata::core::WeightTable;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-80s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}
void unset_env(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

bool env_is(const char* name, char expect) {
    const char* v = std::getenv(name);
    return v && v[0] == expect && v[1] == '\0';
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-zero-heads-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

const auto& geom = strata::core::kCompiledGeometry;
const uint64_t N_HEAD = (uint64_t) geom.n_head;
const uint64_t HEAD_DIM = N_HEAD <= 128
                              ? std::max<uint64_t>(32, std::min<uint64_t>(256, ((4096 / N_HEAD) / 32) * 32))
                              : (uint64_t) geom.head_dim;
const uint64_t NE0 = N_HEAD * HEAD_DIM;
const uint64_t NE1 = std::max<uint64_t>(2048, (uint64_t) geom.n_embd);
const int64_t L_OTHER = geom.n_layers - 5;
const int64_t L_TARGET = geom.n_layers - 1;
const int64_t L_MISSING = geom.n_layers - 2;
const int H1 = N_HEAD > 10 ? 9 : 1;
const int H2 = N_HEAD > 13 ? 12 : (int) (N_HEAD > 2 ? N_HEAD - 2 : 0);

std::string layer_name(int64_t layer) {
    return "blk." + std::to_string(layer) + ".attn_output.weight";
}

std::vector<fixture::Kv> arch_keys() {
    return {fixture::str("general.architecture", "qwen4exp"),
            fixture::u32("qwen4exp.block_count", (uint32_t) geom.n_layers),
            fixture::u32("qwen4exp.embedding_length", (uint32_t) geom.n_embd),
            fixture::u32("qwen4exp.expert_count", (uint32_t) geom.n_expert),
            fixture::u32("qwen4exp.expert_used_count", (uint32_t) geom.n_expert_used),
            fixture::u32("qwen4exp.attention.head_count", (uint32_t) N_HEAD),
            fixture::u32("qwen4exp.attention.head_count_kv", (uint32_t) geom.n_head_kv)};
}

void write_pack(const fs::path& dir, const std::string& name_a, const std::string& name_b) {
    fs::create_directories(dir);
    std::string idx = "# align 256 pool 256 tensors 2\n";
    idx += name_a + " 0 0 0 0 0 0 " + std::to_string(NE0) + " " + std::to_string(NE1) + " 8 0 32 0 0 0 0 0 0 0\n";
    idx += name_b + " 0 0 0 0 0 0 " + std::to_string(NE0) + " " + std::to_string(NE1) + " 8 0 32 0 0 0 0 0 0 0\n";
    std::ofstream(dir / "index.txt", std::ios::binary) << idx;
    std::vector<char> dummy(256, 0);
    std::ofstream(dir / "dense.bin", std::ios::binary).write(dummy.data(), (std::streamsize) dummy.size());
}

struct Loaded {
    bool ok = false;
    std::string err;
    std::set<std::string> skip;
    WeightTable wt;
    NativeDense dense;
    void* arena = nullptr;
    ~Loaded() { if (arena) cudaFree(arena); }
};

void load_model(const fs::path& pack, const std::string& shard, Loaded& l) {
    const std::vector<std::string> shards{shard};
    if (!NativeDense::served_names(shards, true, l.skip, l.err)) return;
    uint64_t pool = 0;
    if (!WeightTable::pool_bytes(pack.string(), pool, l.err, &l.skip)) return;
    if (cudaMalloc(&l.arena, pool ? pool : 256) != cudaSuccess) { l.err = "cudaMalloc"; return; }
    if (!l.wt.load(pack.string(), l.arena, pool ? pool : 256, l.err, &l.skip)) return;
    l.ok = l.dense.load(shards, l.wt, l.err, true);
}

bool verify_q8_tensor(const strata::core::WeightRef* w, uint8_t seed, bool zero_heads_h1_h2, int h1, int h2) {
    if (!w || !w->native_data || w->native_type != 8) return false;
    const size_t row_blocks = NE0 / 32;
    const size_t total_blocks = row_blocks * NE1;
    const size_t bytes = total_blocks * 34;
    const size_t blocks_per_head = HEAD_DIM / 32;

    std::vector<uint8_t> raw(bytes);
    if (cudaMemcpy(raw.data(), w->native_data, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;

    const int8_t* packed_qs = nullptr;
    const void* packed_d = nullptr;
    int pin = 0, pout = 0;
    const bool is_packed = strata::kernels::native_q8_0_packed_lookup(w->native_data, &packed_qs, &packed_d, &pin, &pout);
    const bool is_inplace = is_packed && static_cast<const void*>(packed_qs) == w->native_data;
    if (is_packed) {
        if (pin != (int) NE0 || pout != (int) NE1 || !packed_qs || !packed_d) return false;
    }

    std::vector<uint8_t> packed_plane;
    if (is_inplace) {
        if (!strata::kernels::native_q8_0_is_inplace(w->native_data)) return false;
        packed_plane.resize(total_blocks * 32 + total_blocks * 2);
        if (cudaMemcpy(packed_plane.data(), packed_qs, total_blocks * 32, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        if (cudaMemcpy(packed_plane.data() + total_blocks * 32, packed_d, total_blocks * 2, cudaMemcpyDeviceToHost) !=
            cudaSuccess)
            return false;
    } else if (is_packed && packed_qs) {
        packed_plane.resize(total_blocks * 32 + total_blocks * 2);
        if (cudaMemcpy(packed_plane.data(), packed_qs, total_blocks * 32, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        if (cudaMemcpy(packed_plane.data() + total_blocks * 32, packed_d, total_blocks * 2, cudaMemcpyDeviceToHost) !=
            cudaSuccess)
            return false;
    }

    for (size_t r = 0; r < NE1; ++r) {
        for (size_t b = 0; b < row_blocks; ++b) {
            const size_t head = b / blocks_per_head;
            const bool expect_zero = zero_heads_h1_h2 && (head == (size_t) h1 || head == (size_t) h2);
            const size_t blk_idx = r * row_blocks + b;

            uint8_t expected[34];
            if (expect_zero) {
                std::memset(expected, 0, sizeof(expected));
            } else {
                const size_t base = blk_idx * 34;
                for (size_t k = 0; k < 34; ++k) expected[k] = fixture::pattern(seed, base + k);
            }

            auto packed_block_matches = [&]() {
                const uint8_t* got_qs = packed_plane.data() + blk_idx * 32;
                const uint8_t* got_d = packed_plane.data() + total_blocks * 32 + blk_idx * 2;
                return std::memcmp(got_d, expected, 2) == 0 && std::memcmp(got_qs, expected + 2, 32) == 0;
            };

            if (is_inplace) {
                if (!packed_block_matches()) return false;
            } else if (is_packed) {
                if (std::memcmp(raw.data() + blk_idx * 34, expected, 34) != 0) return false;
                if (!packed_block_matches()) return false;
            } else {
                if (std::memcmp(raw.data() + blk_idx * 34, expected, 34) != 0) return false;
            }
        }
    }
    return true;
}

void check_q8_layout_contract(const strata::core::WeightRef* w) {
    if (!w || !w->native_data) return;
    const int8_t* packed_qs = nullptr;
    const void* packed_d = nullptr;
    int pin = 0, pout = 0;
    const bool is_packed =
        strata::kernels::native_q8_0_packed_lookup(w->native_data, &packed_qs, &packed_d, &pin, &pout);
    const bool inplace_eligible = strata::kernels::native_q8_0_inplace_eligible((int) NE0, (int) NE1);
    const bool packed_eligible = strata::kernels::native_q8_0_packed_eligible((int) NE0, (int) NE1);
    const bool raw_variant = !env_is("STRATA_Q8_INPLACE", '1') && !env_is("STRATA_Q8_PACKED", '1') &&
                             !env_is("STRATA_Q8_SM60", '1');
    if (raw_variant) check(!is_packed, "raw variant: attn_output is not packed");
    if (env_is("STRATA_Q8_INPLACE", '1')) {
        if (inplace_eligible) {
            check(strata::kernels::native_q8_0_is_inplace(w->native_data),
                  "STRATA_Q8_INPLACE=1: attn_output is in-place packed");
        } else {
            check(!is_packed, "STRATA_Q8_INPLACE=1: ineligible shape is not packed");
        }
    }
    if (env_is("STRATA_Q8_PACKED", '1') && !env_is("STRATA_Q8_INPLACE", '1')) {
        if (packed_eligible) {
            check(is_packed && static_cast<const void*>(packed_qs) != w->native_data,
                  "STRATA_Q8_PACKED=1 (inplace off): separate packed decode copy");
        } else {
            check(!is_packed, "STRATA_Q8_PACKED=1: ineligible shape is not packed");
        }
    }
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("native_dense_zero_heads_test: no CUDA device, skipped\n");
        return 77;
    }

    const std::string name_other = layer_name(L_OTHER);
    const std::string name_target = layer_name(L_TARGET);

    TempDir tmp;
    const fs::path pack = tmp.path / "pack";
    write_pack(pack, name_other, name_target);
    const std::string shard = (tmp.path / "model.gguf").string();
    fixture::write(shard, arch_keys(), {{name_other, {NE0, NE1}, 8, 3}, {name_target, {NE0, NE1}, 8, 5}});

    std::printf("1. Unset STRATA_ZERO_ATTN_HEADS leaves all weights untouched\n");
    {
        unset_env("STRATA_ZERO_ATTN_HEADS");
        Loaded l;
        load_model(pack, shard, l);
        check(l.ok, "loads without env var: " + l.err);
        check(verify_q8_tensor(l.wt.find(name_other), 3, false, H1, H2), "other layer unchanged");
        check(verify_q8_tensor(l.wt.find(name_target), 5, false, H1, H2), "target layer unchanged");
        check_q8_layout_contract(l.wt.find(name_other));
        check_q8_layout_contract(l.wt.find(name_target));
    }

    const std::string spec =
        std::to_string(L_TARGET) + ":" + std::to_string(H1) + "," + std::to_string(H2);
    std::printf("2. STRATA_ZERO_ATTN_HEADS=%s zeroes heads on target layer only\n", spec.c_str());
    {
        set_env("STRATA_ZERO_ATTN_HEADS", spec.c_str());
        Loaded l;
        load_model(pack, shard, l);
        check(l.ok, "loads with STRATA_ZERO_ATTN_HEADS: " + l.err);
        check(verify_q8_tensor(l.wt.find(name_other), 3, false, H1, H2), "other layer untouched");
        check(verify_q8_tensor(l.wt.find(name_target), 5, true, H1, H2), "target layer selected heads zeroed, others intact");
        check_q8_layout_contract(l.wt.find(name_other));
        check_q8_layout_contract(l.wt.find(name_target));
    }

    std::printf("3. Validation errors for invalid layer, head index, syntax, trailing comma, overflow\n");
    {
        set_env("STRATA_ZERO_ATTN_HEADS", (std::to_string(L_TARGET) + ":" + std::to_string(N_HEAD)).c_str());
        Loaded l1;
        load_model(pack, shard, l1);
        check(!l1.ok && l1.err.find("out of range") != std::string::npos, "rejects out-of-range head");

        set_env("STRATA_ZERO_ATTN_HEADS", (std::to_string(L_MISSING) + ":0").c_str());
        Loaded l2;
        load_model(pack, shard, l2);
        check(!l2.ok && l2.err.find(layer_name(L_MISSING)) != std::string::npos, "rejects missing layer");

        set_env("STRATA_ZERO_ATTN_HEADS", (std::to_string(L_TARGET) + ":").c_str());
        Loaded l3;
        load_model(pack, shard, l3);
        check(!l3.ok && !l3.err.empty(), "rejects malformed spec (empty head list)");

        set_env("STRATA_ZERO_ATTN_HEADS", (std::to_string(L_TARGET) + ":" + std::to_string(H1) + ",").c_str());
        Loaded l4;
        load_model(pack, shard, l4);
        check(!l4.ok && l4.err.find("trailing comma") != std::string::npos, "rejects trailing comma");

        set_env("STRATA_ZERO_ATTN_HEADS", "99999999999999999999999:0");
        Loaded l5;
        load_model(pack, shard, l5);
        check(!l5.ok && !l5.err.empty(), "rejects numeric overflow in layer index");
    }

    unset_env("STRATA_ZERO_ATTN_HEADS");
    std::printf(g_fail ? "native_dense_zero_heads_test: %d FAILED\n" : "native_dense_zero_heads_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}