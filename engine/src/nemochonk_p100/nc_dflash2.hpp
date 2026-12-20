#pragma once
// nc_dflash2.hpp - placeholder written for this fork, not part of the Special bundle.
// The bundle's nc_engine.cu includes nc_dflash2.hpp, but the author's nc_dflash2.{cu,hpp} were never published
// (CHANGED-FILES.txt lists both as untracked). This class has the interface nc_engine.cu uses; load() refuses, so
// --dflash2 stops with a message and no other member runs. MTP and lookup drafting do not use it.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct NcDFlash2Config {
    std::vector<int> target_layer_ids;
    int mask_token_id = 0;
    int block_size = 1;
    int sliding_window = 0;
};

class NcDFlash2 {
public:
    bool load(const std::string&, int, int, std::string& err) {
        err = "--dflash2 is not available in strata-nemochonk-p100: the author's nc_dflash2 source was not published (use --mtp)";
        return false;
    }
    bool is_loaded() const { return false; }
    const NcDFlash2Config& config() const { return cfg_; }
    std::size_t vram_bytes() const { return 0; }
    void reset() {}
    void rollback(int) {}
    template <typename... A> void update_context(A&&...) {}
    template <typename... A> bool draft(A&&...) { return false; }

private:
    NcDFlash2Config cfg_;
};
