// Pictures in a prompt (--mmproj): where their rows stand among the tokens, and the ids that stand for them.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "nc_config.hpp"

namespace fnx::nc {

// The vision encoder's geometry (params.json, vision_encoder). One row of the model stands for a cell of 2 x 2 patches.
constexpr int VIT_PATCH    = 14;
constexpr int VIT_CELL     = 2 * VIT_PATCH;
constexpr int VIT_MAX_SIDE = 1540;
constexpr int VIT_PATCH_IN = 3 * VIT_PATCH * VIT_PATCH;

struct Picture {
    uint64_t hash = 0;   // of the file's bytes
    int gh = 0, gw = 0;  // cells
    int rows() const { return gh * gw; }
};

// The pictures of one prompt, as eval_prompt() takes them. The prompt holds picture_id() at every cell.
struct PromptImages {
    const uint16_t* bf16 = nullptr;    // [rows][N], in memory the cards can read
    std::vector<int32_t> row_of;       // per prompt token: its row in `bf16`, or -1
};

// The id of cell `i` of a picture: past the vocabulary, and the same for the same picture only. The history and the prefix cache
// compare ids, so with these they tell two pictures of the same size apart.
inline int picture_id(uint64_t hash, int i) {
    uint64_t x = hash ^ ((uint64_t) (uint32_t) i * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return VOCAB + (int) ((x ^ (x >> 31)) % (uint64_t) (INT_MAX - VOCAB));
}

// Puts the pictures' ids at the [IMG] tokens of `ids`: the server writes one per cell, picture after picture.
inline std::vector<int> place_pictures(std::vector<int> ids, const std::vector<Picture>& pictures, std::vector<int32_t>& row_of) {
    size_t cells = 0;
    for (const Picture& p : pictures) cells += (size_t) p.rows();
    const auto places = (size_t) std::count(ids.begin(), ids.end(), IMG_ID);
    if (places != cells) {
        throw std::runtime_error("image_token_count " + std::to_string(places) + " placeholders vs " + std::to_string(cells) + " image tokens");
    }
    if (!ids.empty() && ids.back() == IMG_ID) throw std::runtime_error("image_token_count the prompt ends inside a picture");
    row_of.assign(ids.size(), -1);
    size_t pic = 0;
    int cell = 0, row = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != IMG_ID) continue;
        ids[i] = picture_id(pictures[pic].hash, cell);
        row_of[i] = row++;
        if (++cell == pictures[pic].rows()) { ++pic; cell = 0; }
    }
    return ids;
}

// A picture file as the encoder's input: [4 * gh * gw][VIT_PATCH_IN], patches row by row. Throws when the file is no picture.
std::vector<float> read_picture(const std::vector<uint8_t>& file, int& gh, int& gw);

}  // namespace fnx::nc
