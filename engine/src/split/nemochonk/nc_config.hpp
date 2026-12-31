// NemoChonk-Nano-95B-A7B (Mistral 5 Nano Preview, MXFP4_MOE) dual-GPU split configuration and shared math helpers.
// No peer-to-peer GPU access is used anywhere: all cross-card reductions go through page-locked host memory.
#pragma once

#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef FNX_NCARD
#define FNX_NCARD 2
#endif

namespace fnx::nc {

constexpr int NCARD = FNX_NCARD;
static_assert(NCARD == 2, "strata-split-nemochonk supports 2 cards");
constexpr int PREFILL_MAX_B = 2048;

// FNX_NC_FAST=1 turns the faster prefill and decode paths on (AMD). Without it the engine computes as it did before they were added.
// The switches of the single paths (FNX_PREFILL_PAIR, FNX_VERIFY_FORK, FNX_MOE_FETCH_SLOTS) take their default from it.
inline bool nc_fast_paths() {
    static const bool on = [] { const char* v = std::getenv("FNX_NC_FAST"); return v && std::atoi(v) != 0; }();
    return on;
}
constexpr int GDP_CONV_BT   = 256;
constexpr int MAX_VERIFY_B    = 8;

// What a card sends of one row of logits when the best tokens are enough: one block for every CAND_BLOCKS-th run of 256 tokens
constexpr int CAND_BLOCKS = 32;
struct CandBlock {
    static constexpr int CAP = 31;
    float   row_max;     // over the card's half of the row
    int32_t n;           // tokens found; only the first CAP are kept
    int32_t id[CAP];     // rows of the card's half, in no order
    float   logit[CAP];
};
constexpr int IDX_SUB_B       = 64;
constexpr int IDX_ENV_PAGE    = 64;
constexpr int MQA_SPLIT_K_V   = 32;
constexpr int IDX_VERIFY_HIST_BINS = 1024;
constexpr uint64_t P2P_AR_TAG_STRIDE = 1024ULL;

// NemoChonk-Nano-95B-A7B canonical geometry (verified against AtomicChat MXFP4_MOE GGUF & llama.cpp PR #35028)
constexpr int N           = 3072;    // embedding_length
constexpr int HC          = 3;       // hyper_connection.count (wide residual streams)
constexpr int NL          = 40;      // block_count
constexpr int VOCAB       = 262144;  // Tekken vocabulary size
constexpr int BOS_ID      = 1;       // <s>
constexpr int EOS_ID      = 2;       // </s>
constexpr int IMG_ID      = 10;      // [IMG]
constexpr int THINK_ID     = 34;     // [THINK]
constexpr int THINK_END_ID = 35;     // [/THINK]

// Tekken keeps the ids below 1000 for control tokens. The ones without a name (<SPECIAL_n>) are never part of a reply, and a reply
// that has one drifts into more of them.
constexpr int N_CONTROL_IDS = 1000;
constexpr bool is_unnamed_control_id(int id) {
    return id >= 0 && id < N_CONTROL_IDS && !(id <= 19 || id == 24 || id == 25 || (id >= 32 && id <= 37));
}

// MQA + Lightning Indexer (DSA) layers: 8 layers (3, 7, 12, 17, 22, 27, 32, 36)
constexpr int N_HEAD      = 16;
constexpr int N_KV        = 1;
constexpr int HD          = 256;     // key_length = value_length = 256
constexpr int N_HEAD_CARD = N_HEAD / NCARD;
static_assert(N_HEAD % NCARD == 0, "N_HEAD must divide evenly across NCARD");
constexpr int IDX_HEADS   = 4;
constexpr int IDX_DIM     = 128;
constexpr int IDX_TOP_K   = 2048;

// GDP (Gated Delta Product, Householder r=3) recurrent layers: 32 layers
constexpr int GDP_H       = 24;      // ssm.group_count = ssm.time_step_rank
constexpr int GDP_D       = 128;     // ssm.state_size (key/query dim)
constexpr int GDP_V       = 64;      // ssm.inner_size / GDP_H = 1536 / 24
constexpr int GDP_R       = 3;       // ssm_householder_count
constexpr int GDP_K       = 4;       // ssm.conv_kernel
constexpr int GDP_H_CARD  = GDP_H / NCARD;
static_assert(GDP_H % NCARD == 0, "GDP_H must divide evenly across NCARD");
constexpr int GDP_C_CARD  = GDP_H_CARD * (GDP_D + GDP_R * (GDP_D + GDP_V));  // 12 * (128 + 3*192) = 8448

// FFN & Latent MoE geometry
constexpr int NEXP          = 512;
constexpr int TOPK          = 10;
constexpr int MOE_LATENT    = 768;
constexpr int FF_EXP        = 4096;
constexpr int FF_EXP_CARD   = FF_EXP / NCARD;
static_assert(FF_EXP % NCARD == 0 && (FF_EXP_CARD % 32) == 0, "FF_EXP_CARD must be a multiple of 32");
constexpr int FF_SH         = 4096;
constexpr int FF_SH_CARD    = FF_SH / NCARD;
static_assert(FF_SH % NCARD == 0 && (FF_SH_CARD % 32) == 0, "FF_SH_CARD must be a multiple of 32");
constexpr int FF_DENSE      = 12288;
constexpr int FF_DENSE_CARD = FF_DENSE / NCARD;
static_assert(FF_DENSE % NCARD == 0 && (FF_DENSE_CARD % 32) == 0, "FF_DENSE_CARD must be a multiple of 32");
constexpr int VOCAB_CARD    = VOCAB / NCARD;
static_assert(VOCAB % NCARD == 0, "VOCAB must divide evenly across NCARD");

// Constants from llama.cpp nemochonk.cpp
constexpr float RELU_CLAMP   = 16.0f;
constexpr float RMS_EPS      = 1e-5f;
constexpr float LN_EPS       = 1e-6f;
constexpr float GDP_L2_EPS   = 1e-6f;
constexpr float EXPERT_SCALE = 3.16f;

// MXFP4 block format: 1 byte E8M0 exponent + 16 bytes packed 4-bit nibbles (32 elements per 17-byte block)
constexpr int QK_MXFP4_NC      = 32;
constexpr int MXFP4_BLOCK_SIZE = 17;
constexpr int QK_Q8_0_NC       = 32;
constexpr int Q8_0_BLOCK_SIZE  = 34;

// Per-expert byte sizes on a single card (Split-MXFP4 layout: contiguous 16B-aligned qs, then uint8 E8M0 scales)
constexpr int    EXP_UP_NB           = MOE_LATENT / QK_MXFP4_NC;                    // 24
constexpr size_t EXP_UP_QS_ROW_BYTES = (size_t) EXP_UP_NB * 16;                     // 384 B (16B-aligned)
constexpr size_t EXP_UP_QS_BYTES     = (size_t) FF_EXP_CARD * EXP_UP_QS_ROW_BYTES;  // 786,432 B
constexpr size_t EXP_UP_SC_BYTES     = (size_t) FF_EXP_CARD * EXP_UP_NB;            // 49,152 B
constexpr size_t EXP_UP_ROW_BYTES    = EXP_UP_NB * MXFP4_BLOCK_SIZE;                // 408 B (raw GGUF)
constexpr size_t EXP_UP_BYTES        = EXP_UP_QS_BYTES + EXP_UP_SC_BYTES;           // 835,584 B

constexpr int    EXP_DN_NB           = FF_EXP_CARD / QK_MXFP4_NC;                   // 64
constexpr size_t EXP_DN_QS_ROW_BYTES = (size_t) EXP_DN_NB * 16;                     // 1,024 B (16B-aligned)
constexpr size_t EXP_DN_QS_BYTES     = (size_t) MOE_LATENT * EXP_DN_QS_ROW_BYTES;   // 786,432 B
constexpr size_t EXP_DN_SC_BYTES     = (size_t) MOE_LATENT * EXP_DN_NB;             // 49,152 B
constexpr size_t EXP_DN_ROW_BYTES    = EXP_DN_NB * MXFP4_BLOCK_SIZE;                // 1,088 B (raw GGUF)
constexpr size_t EXP_DN_BYTES        = EXP_DN_QS_BYTES + EXP_DN_SC_BYTES;           // 835,584 B

constexpr size_t EXP_SLOT_BYTES      = EXP_UP_BYTES + EXP_DN_BYTES;                 // 1,671,168 B (~1.594 MiB, 16B-aligned)
constexpr int    MOE_MAX_TILES       = 1024;                                        // >= ceil(PREFILL_MAX_B * TOPK / 64) + NEXP (832)
constexpr int    MOE_BUCKET_TILES    = PREFILL_MAX_B * TOPK / 33;                   // 620: tiles of one FNX_MOE_PF_I8 bucket
static_assert(MOE_BUCKET_TILES >= NEXP, "an expert may add one tile to each of the small buckets");
constexpr int    MOE_TILE_ENTRIES    = 3 * MOE_BUCKET_TILES > MOE_MAX_TILES ? 3 * MOE_BUCKET_TILES : MOE_MAX_TILES;

// Split-Q8_0 matrix on device: 16B-aligned int8 weights [n_out, n_in] + uint16_t fp16 scales [n_out, n_in / 32]
struct Q8Split {
    const int8_t*   q = nullptr;
    const uint16_t* d = nullptr;
};

// Layer topology loaded from GGUF metadata
struct NcLayerMeta {
    bool is_attn      = false;   // head_count_kv[l] == 1 (MQA + Lightning Indexer); else GDP recurrent
    int  ffn_dense    = 0;       // feed_forward_length[l] (12288 for dense FFN layers, else 0)
    int  ffn_exp      = 0;       // expert_feed_forward_length[l] (4096 for MoE layers, else 0)
    int  attn_idx     = -1;      // 0..7 index into KV/indexer cache arrays if is_attn
    int  gdp_idx      = -1;      // 0..31 index into GDP recurrent state arrays if !is_attn
    int  moe_idx      = -1;      // 0..27 index into MoE expert cache layers if ffn_exp > 0
};

struct NcArch {
    int n_layers      = NL;
    int n_attn_layers = 0;
    int n_gdp_layers  = 0;
    int n_moe_layers  = 0;
    float rms_eps     = RMS_EPS;
    float ln_eps      = LN_EPS;
    float expert_scale = EXPERT_SCALE;
    bool expert_norm  = true;
    bool router_bias_on_logits = false;  // "score" => false, "logit" => true
    float ssm_decay_min = 0.0f;
    NcLayerMeta layers[NL];
};

// Shared host/device helpers
#if defined(__CUDACC__) || defined(__HIPCC__)
#define NC_HD __host__ __device__ __forceinline__
#else
#define NC_HD inline
#endif

NC_HD float e8m0_to_fp32_half(uint8_t x) {
    if (x == 255) return 0.0f;  // OCP MXFP4 E8M0 NaN sentinel
    const uint32_t bits = (x < 2) ? (0x00200000u << x) : (uint32_t(x - 1) << 23);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

NC_HD int8_t mxfp4_kval(uint8_t nibble) {
    static constexpr int8_t LUT[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    return LUT[nibble & 0x0Fu];
}

NC_HD float clamped_relu_sqr(float x) {
    if (x <= 0.0f) return 0.0f;
    const float a = RELU_CLAMP * tanhf(x * (1.0f / RELU_CLAMP));
    return a * a;
}

NC_HD float sigmoid_f(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

NC_HD float silu_f(float x) {
    return x * sigmoid_f(x);
}

NC_HD float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// IEEE-754 half-precision (uint16_t) to float32 conversion (host-safe)
inline float fp16_to_fp32_host(uint16_t h) {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// IEEE-754 float32 -> half-precision (uint16_t) conversion (host-safe, RNE with monotonic finite saturation)
inline uint16_t fp32_to_fp16_host(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x7F800000u) {
        return (uint16_t) (sign | 0x7C00u | ((abs_x > 0x7F800000u) ? 0x0200u : 0u));
    }
    // Saturate monotonically at max finite FP16 (65504.0f) for any finite input >= 65520.0f (0x477FE000)
    if (abs_x >= 0x477FE000u) {
        return (uint16_t) (sign | 0x7BFFu);
    }
    if (abs_x < 0x38800000u) {
        // Underflow to signed zero when <= 2^-25 (halfway to smallest subnormal 2^-24 rounds to even 0)
        if (abs_x <= 0x33000000u) return (uint16_t) sign;
        const int rshift = (113 - (int) (abs_x >> 23)) + 13;  // [14, 24]
        const uint32_t mant = 0x00800000u | (x & 0x007FFFFFu);
        uint32_t q = mant >> rshift;
        const uint32_t rem = mant & ((1u << rshift) - 1u);
        const uint32_t half = 1u << (rshift - 1);
        if (rem > half || (rem == half && (q & 1u))) q += 1u;
        return (uint16_t) (sign | q);
    }
    const uint32_t exp = ((abs_x >> 23) - 112u) << 10;
    const uint32_t mant = (abs_x >> 13) & 0x03FFu;
    const uint32_t rem = abs_x & 0x1FFFu;
    uint32_t out = sign | exp | mant;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) out += 1u;
    return (uint16_t) out;
}

// Host reference dequantization for MXFP4 (used in unit tests)
inline void dequant_mxfp4_row_host(const uint8_t* src, float* dst, int n) {
    const int nb = n / QK_MXFP4_NC;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t) b * MXFP4_BLOCK_SIZE;
        const float d = e8m0_to_fp32_half(blk[0]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = blk[1 + j];
            dst[b * 32 + j]      = d * (float) mxfp4_kval(q & 0x0Fu);
            dst[b * 32 + j + 16] = d * (float) mxfp4_kval(q >> 4);
        }
    }
}

// Host reference dot product for MXFP4 x FP32
inline float dot_mxfp4_f32_host(const uint8_t* src, const float* x, int n) {
    const int nb = n / QK_MXFP4_NC;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t) b * MXFP4_BLOCK_SIZE;
        const float d = e8m0_to_fp32_half(blk[0]);
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = blk[1 + j];
            acc += (float) mxfp4_kval(q & 0x0Fu) * x[b * 32 + j];
            acc += (float) mxfp4_kval(q >> 4)    * x[b * 32 + j + 16];
        }
        sum += d * acc;
    }
    return sum;
}

// Host reference dot product for Q8_0 x FP32
inline float dot_q8_0_f32_host(const uint8_t* src, const float* x, int n) {
    const int nb = n / QK_Q8_0_NC;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t) b * Q8_0_BLOCK_SIZE;
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float d = fp16_to_fp32_host(d16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float acc = 0.0f;
        for (int j = 0; j < 32; ++j) acc += (float) qs[j] * x[b * 32 + j];
        sum += d * acc;
    }
    return sum;
}

// One step of a wait for another thread. Waits here last microseconds; after that the thread offers its core to others, because
// the awaited one may be off its core (other processes on the machine). It never sleeps: a wake-up would take longer than the wait.
inline void spin_wait(unsigned& n) {
    if (++n < 2048) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    } else {
        std::this_thread::yield();
    }
}

}  // namespace fnx::nc
