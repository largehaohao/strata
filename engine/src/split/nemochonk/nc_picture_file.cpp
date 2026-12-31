// Picture file -> the vision encoder's patches, as mistral_common's ImageEncoder prepares them: alpha on white, the longer side at most
// 1540 px, each side up to the next multiple of 28, bicubic resize as PIL does it, CLIP mean and deviation.
// From ncx_vision_img.cpp of the one-card engine; terminal/serve/nemochonk_images.py computes the same size.
#include "nc_images.hpp"

#include <cmath>
#include <thread>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "stb_image.h"

namespace fnx::nc {

namespace {

constexpr long long MAX_PIXELS = 64LL * 1000 * 1000;   // decoding takes 16 bytes per pixel

double cubic(double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

float clip8(double v) { return (float) std::min(255.0, std::max(0.0, std::floor(v + 0.5))); }

// fn(from, to) over [0, rows), on a few threads
template <typename F>
void in_parts(int rows, const F& fn) {
    const int parts = std::max(1, std::min({8, (int) std::thread::hardware_concurrency(), rows / 64}));
    std::vector<std::thread> others;
    for (int i = 1; i < parts; ++i) others.emplace_back([&fn, rows, parts, i] { fn((int) ((long long) rows * i / parts), (int) ((long long) rows * (i + 1) / parts)); });
    fn(0, rows / parts);
    for (std::thread& t : others) t.join();
}

// The input pixels of each output pixel and their weights, as PIL has them
struct Taps {
    struct Span { int first = 0; std::vector<double> w; };
    std::vector<Span> of;

    Taps(int in, int out) : of((size_t) out) {
        const double scale = (double) in / out, widen = std::max(1.0, scale), support = 2.0 * widen;
        for (int i = 0; i < out; ++i) {
            const double center = (i + 0.5) * scale;
            const int x0 = std::max(0, (int) std::floor(center - support + 0.5));
            const int x1 = std::min(in, (int) std::floor(center + support + 0.5));
            Span& s = of[(size_t) i];
            s.first = x0;
            double sum = 0.0;
            for (int x = x0; x < x1; ++x) {
                s.w.push_back(cubic((x - center + 0.5) / widen));
                sum += s.w.back();
            }
            if (sum != 0.0) for (double& v : s.w) v /= sum;
        }
    }
};

// [h][w][3] -> [h][out][3], or with `down` [out][w][3]; rounded to 8 bits, as PIL does after each direction
std::vector<float> resize(const std::vector<float>& px, int w, int h, int out, bool down) {
    const Taps taps(down ? h : w, out);
    const int ow = down ? w : out, oh = down ? out : h;
    const size_t step = down ? (size_t) w * 3 : 3;
    std::vector<float> dst((size_t) ow * oh * 3);
    in_parts(oh, [&](int from, int to) {
        for (int y = from; y < to; ++y) {
            for (int x = 0; x < ow; ++x) {
                const Taps::Span& s = taps.of[(size_t) (down ? y : x)];
                const float* src = px.data() + (down ? ((size_t) s.first * w + x) * 3 : ((size_t) y * w + s.first) * 3);
                double sum[3] = {};
                for (size_t t = 0; t < s.w.size(); ++t) {
                    for (int c = 0; c < 3; ++c) sum[c] += s.w[t] * src[t * step + c];
                }
                for (int c = 0; c < 3; ++c) dst[((size_t) y * ow + x) * 3 + c] = clip8(sum[c]);
            }
        }
    });
    return dst;
}

}  // namespace

std::vector<float> read_picture(const std::vector<uint8_t>& file, int& gh, int& gw) {
    int w = 0, h = 0, comp = 0;
    if (file.size() > (size_t) INT_MAX || !stbi_info_from_memory(file.data(), (int) file.size(), &w, &h, &comp) || w <= 0 || h <= 0) {
        throw std::runtime_error("the picture could not be read");
    }
    if ((long long) w * h > MAX_PIXELS) throw std::runtime_error("the picture has more than 64 megapixels");
    unsigned char* rgba = stbi_load_from_memory(file.data(), (int) file.size(), &w, &h, &comp, 4);
    if (!rgba) throw std::runtime_error("the picture could not be read");
    std::vector<float> px((size_t) w * h * 3);
    in_parts(h, [&](int from, int to) {
        for (size_t i = (size_t) from * w; i < (size_t) to * w; ++i) {
            const float a = rgba[i * 4 + 3] / 255.0f;
            for (int c = 0; c < 3; ++c) px[i * 3 + c] = clip8(rgba[i * 4 + c] * a + 255.0f * (1.0f - a));
        }
    });
    stbi_image_free(rgba);

    double sw = w, sh = h;
    const double ratio = std::max(sh / VIT_MAX_SIDE, sw / VIT_MAX_SIDE);
    if (ratio > 1.0) {
        sw = std::round(sw / ratio);
        sh = std::round(sh / ratio);
    }
    gw = ((int) sw - 1) / VIT_CELL + 1;
    gh = ((int) sh - 1) / VIT_CELL + 1;
    const int tw = gw * VIT_CELL, th = gh * VIT_CELL;
    if (tw != w) px = resize(px, w, h, tw, false);
    if (th != h) px = resize(px, tw, h, th, true);

    static constexpr float MEAN[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr float DEV[3]  = {0.26862954f, 0.26130258f, 0.27577711f};
    const int pw = 2 * gw, ph = 2 * gh;
    std::vector<float> patches((size_t) ph * pw * VIT_PATCH_IN);
    in_parts(th, [&](int from, int to) {
        for (int y = from; y < to; ++y) {
            for (int x = 0; x < tw; ++x) {
                float* patch = patches.data() + ((size_t) (y / VIT_PATCH) * pw + x / VIT_PATCH) * VIT_PATCH_IN;
                const float* src = px.data() + ((size_t) y * tw + x) * 3;
                const int at = (y % VIT_PATCH) * VIT_PATCH + x % VIT_PATCH;
                for (int c = 0; c < 3; ++c) patch[c * VIT_PATCH * VIT_PATCH + at] = (src[c] / 255.0f - MEAN[c]) / DEV[c];
            }
        }
    });
    return patches;
}

}  // namespace fnx::nc
