// Pictures in a prompt (--mmproj): the vision encoder of engine/src/glimmer, and where the pictures stand among the tokens.
#pragma once

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::glimmer { class GlimmerVision; }

namespace fnx::gl {

constexpr int TOK_IMAGE_START = 200080;
constexpr int TOK_IMAGE_END   = 200081;
constexpr int TOK_IMAGE       = 200090;
constexpr int TOK_PATCH       = 200092;      // what the chat template writes for a picture

// A picture file, as the encoder sees it.
struct Picture {
    uint64_t hash = 0;       // of the file's bytes
    int      n    = 0;       // rows
    std::vector<uint8_t> file;
};

// The id at row `i` of a picture: past the vocabulary, and the same for the same picture only.
inline int picture_id(uint64_t hash, int i, int vocab) {
    uint64_t x = hash ^ ((uint64_t) (uint32_t) i * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return vocab + (int) ((x ^ (x >> 31)) % (uint64_t) (INT_MAX - vocab));
}

// The prompt the model reads: every placeholder becomes <|image_start|>, the picture's rows and <|image_end|>. `at` gets the position
// of each picture's first row.
inline std::vector<int> place_pictures(const std::vector<int>& ids, const std::vector<Picture>& pictures, int vocab, std::vector<int>& at) {
    const auto is_picture = [](int id) { return id == TOK_PATCH || id == TOK_IMAGE; };
    const auto places = (size_t) std::count_if(ids.begin(), ids.end(), is_picture);
    if (places != pictures.size())
        throw std::runtime_error("the prompt has " + std::to_string(places) + " places for pictures and came with " + std::to_string(pictures.size()));
    at.clear();
    std::vector<int> out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!is_picture(ids[i])) { out.push_back(ids[i]); continue; }
        const Picture& p = pictures[at.size()];
        if (out.empty() || out.back() != TOK_IMAGE_START) out.push_back(TOK_IMAGE_START);
        at.push_back((int) out.size());
        for (int r = 0; r < p.n; ++r) out.push_back(picture_id(p.hash, r, vocab));
        if (i + 1 == ids.size() || ids[i + 1] != TOK_IMAGE_END) out.push_back(TOK_IMAGE_END);
    }
    return out;
}

class ImageEncoder {
public:
    // Throws when the file cannot be used for a model of width `width`.
    ImageEncoder(const std::string& mmproj, int width);
    ~ImageEncoder();

    // Reads a picture file. One it has not seen before is encoded here, for its size. False: cancelled.
    bool open(const std::string& path, const std::atomic<bool>& cancel, Picture& out);
    // Its embeddings, [n, width]. Valid until the next call.
    const float* rows(const Picture& p);

private:
    struct Rows { uint64_t hash; std::vector<float> data; };
    bool encode(const std::vector<uint8_t>& file, uint64_t hash, const std::atomic<bool>* cancel);

    std::unique_ptr<strata::glimmer::GlimmerVision> vision_;
    int width_;
    std::unordered_map<uint64_t, int> sizes_;
    std::list<Rows> kept_;       // last used first
};

}  // namespace fnx::gl
