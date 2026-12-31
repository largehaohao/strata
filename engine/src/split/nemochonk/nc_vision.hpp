// The vision encoder of NemoChonk-Nano-95B-A7B (Pixtral: 30 layers of width 2048) on one card, from the model's mmproj GGUF file.
#pragma once

#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <vector>

#include "nc_images.hpp"

namespace fnx::nc {

class NcVision {
public:
    // Checks the file. Nothing stays on card `dev` between pictures: open() works in memory that the caller lends it, and the 3.4 GB
    // of weights stay in the file. Every picture streams them through the card, layer by layer.
    NcVision(const std::string& mmproj, int dev);
    ~NcVision();
    NcVision(const NcVision&) = delete;
    NcVision& operator=(const NcVision&) = delete;

    size_t memory_bytes() const;   // that open() needs, enough for the largest picture (about 450 MiB)

    // Reads the picture files of one prompt and encodes those it has not kept. rows() has them until the next call. False: cancelled.
    // Throws when a file is no picture or the card fails.
    bool open(const std::vector<std::string>& files, const std::atomic<bool>& cancel, void* memory, std::vector<Picture>& out);
    const uint16_t* rows() const { return rows_; }   // bf16 [cells of all pictures][N], in pinned memory

private:
    struct Gpu;
    struct Kept { Picture pic; std::vector<uint16_t> rows; };

    std::unique_ptr<Gpu> gpu_;
    std::list<Kept> kept_;       // last used first
    uint16_t* rows_ = nullptr;
    size_t rows_cap_ = 0;        // values
};

}  // namespace fnx::nc
