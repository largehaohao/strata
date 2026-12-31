#include "gl_images.hpp"

#include <cstring>
#include <fstream>

#include "../../glimmer/glimmer_vision.hpp"

namespace fnx::gl {

namespace {

constexpr size_t KEPT_PICTURES = 8;      // embeddings in host memory, up to 27 MB each; an agent sends all its pictures again every turn

uint64_t hash_bytes(const std::vector<uint8_t>& bytes) {
    uint64_t h = 14695981039346656037ULL ^ bytes.size();
    for (size_t i = 0; i < bytes.size(); i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, bytes.data() + i, std::min<size_t>(8, bytes.size() - i));
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
    }
    return h;
}

#if defined(FNX_HIP)
// A grey BMP, wide enough for several attention windows.
std::vector<uint8_t> blank_picture() {
    constexpr uint32_t W = 960, H = 480, HEAD = 54, SIZE = HEAD + W * H * 3;
    std::vector<uint8_t> f(SIZE, 128);
    std::fill_n(f.begin(), HEAD, uint8_t{0});
    const auto put = [&](size_t at, uint32_t v) { for (int i = 0; i < 4; ++i) f[at + i] = (uint8_t) (v >> 8 * i); };
    f[0] = 'B'; f[1] = 'M';
    put(2, SIZE); put(10, HEAD); put(14, 40); put(18, W); put(22, H);
    f[26] = 1;       // plane
    f[28] = 24;      // bits
    return f;
}
#endif

}  // namespace

ImageEncoder::ImageEncoder(const std::string& mmproj, int width) : vision_(std::make_unique<strata::glimmer::GlimmerVision>()), width_(width) {
    std::string err;
    if (!vision_->load(mmproj, err)) throw std::runtime_error("--mmproj " + mmproj + ": " + err);
    if (vision_->proj_dim() != width)
        throw std::runtime_error("--mmproj " + mmproj + ": made for a model of width " + std::to_string(vision_->proj_dim()) + ", not " + std::to_string(width));
    vision_->set_use_gpu(true);      // it goes on with the CPU where the card has no room
#if defined(FNX_HIP)
    // The weights go to the cards now, not while the first picture waits.
    const std::vector<uint8_t> blank = blank_picture();
    strata::glimmer::VisionImageResult unused;
    if (!vision_->encode_image_bytes(blank.data(), blank.size(), unused, err)) throw std::runtime_error("--mmproj " + mmproj + ": " + err);
#endif
}

ImageEncoder::~ImageEncoder() = default;

bool ImageEncoder::encode(const std::vector<uint8_t>& file, uint64_t hash, const std::atomic<bool>* cancel) {
    strata::glimmer::VisionImageResult result;
    std::string err;
    const auto stop = [&] { return cancel && cancel->load(std::memory_order_acquire); };
    if (!vision_->encode_image_bytes(file.data(), file.size(), result, err, stop)) {
        if (stop()) return false;
        throw std::runtime_error("the picture could not be read: " + err);
    }
    if (result.n_tokens <= 0 || result.emb.size() != (size_t) result.n_tokens * (size_t) width_) throw std::runtime_error("the vision encoder returned no rows");
    sizes_[hash] = result.n_tokens;
    kept_.push_front({hash, std::move(result.emb)});
    if (kept_.size() > KEPT_PICTURES) kept_.pop_back();
    return true;
}

bool ImageEncoder::open(const std::string& path, const std::atomic<bool>& cancel, Picture& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = f ? (std::streamoff) f.tellg() : 0;
    out.file.resize(size > 0 ? (size_t) size : 0);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.file.data()), size);
    if (!f || out.file.empty()) throw std::runtime_error("the picture file could not be read");
    out.hash = hash_bytes(out.file);
    if (!sizes_.count(out.hash) && !encode(out.file, out.hash, &cancel)) return false;
    out.n = sizes_.at(out.hash);
    return true;
}

const float* ImageEncoder::rows(const Picture& p) {
    const auto it = std::find_if(kept_.begin(), kept_.end(), [&](const Rows& r) { return r.hash == p.hash; });
    if (it == kept_.end()) (void) encode(p.file, p.hash, nullptr);
    else kept_.splice(kept_.begin(), kept_, it);
    return kept_.front().data.data();
}

}  // namespace fnx::gl
