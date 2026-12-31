#include "gl_images.hpp"

#include <fstream>
#include <iterator>

#include "../../glimmer/glimmer_vision.hpp"

namespace fnx::gl {

namespace {

constexpr size_t KEPT_PICTURES = 8;      // embeddings in host memory, up to 27 MB each; an agent sends all its pictures again every turn

uint64_t hash_bytes(const std::vector<uint8_t>& bytes) {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : bytes) h = (h ^ b) * 1099511628211ULL;
    return h;
}

}  // namespace

ImageEncoder::ImageEncoder(const std::string& mmproj, int width) : vision_(std::make_unique<strata::glimmer::GlimmerVision>()), width_(width) {
    std::string err;
    if (!vision_->load(mmproj, err)) throw std::runtime_error("--mmproj " + mmproj + ": " + err);
    if (vision_->proj_dim() != width)
        throw std::runtime_error("--mmproj " + mmproj + ": made for a model of width " + std::to_string(vision_->proj_dim()) + ", not " + std::to_string(width));
    vision_->set_use_gpu(true);      // it goes on with the CPU where the card has no room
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
    std::ifstream f(path, std::ios::binary);
    out.file.assign(std::istreambuf_iterator<char>(f), {});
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
