// Device operations the DFlash drafter needs beyond the GGUF engine's
// (gguf/hip/gguf_ops.hpp). Own work (MIT). One work-group per row (and head)
// with a fixed reduction order, as in gguf_ops, so a row's bits do not depend
// on how many rows a launch holds.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace muse_glimmer::draft_ops {

// DFlash-2. Select needs this many scratch ints per row and one result id.
inline constexpr std::size_t kSelectorScratch = 1600;

void Bf16Projection(const void* weights, const float* x, float* out,
                    unsigned rows, unsigned width, unsigned outputs,
                    hipStream_t stream);

void DynamicConv(const float* x, const float* base, const float* coeff,
                 float* out, unsigned rows, unsigned width, unsigned side,
                 hipStream_t stream);

// Writes -1 for a row with a nonfinite candidate transition score. The
// predecessor and successor tables are BF16 unless q8_codebooks is set.
// With confidence enabled, each result is a draft_verify::Pack word.
void Select(const float* logits, const float* gate, const void* prev,
            const void* next, int anchor, unsigned rows, int* scratch,
            int* result, hipStream_t stream, bool q8_codebooks = false,
            bool confidence = false);

// NEOX rotary embedding (pairs (i, i + dim/2); llama.cpp
// LLAMA_ROPE_TYPE_NEOX, which the dflash architecture uses,
// src/llama-model.cpp:3624-3630), in place on values [rows][heads][dim] with
// `row_stride` floats between rows, row r at position start + r. The FP32
// tables are [position][dim/2] (gguf_plan::RopeTables: ggml's own angle
// recurrence), pair i reads column i.
void RopeNeox(float* values, std::size_t rows, std::size_t heads,
              std::size_t dim, std::size_t row_stride, std::size_t start,
              const float* cosines, const float* sines, hipStream_t stream);

// Non-causal block attention: query row r (position start + r) of q
// [rows][q_heads][dim] reads the cached keys and values of positions
// FirstKey(start + r, window) .. last_key (inclusive); the block's own K/V
// must already be in the cache at start .. last_key. Scores scaled by
// `scale`, FP32 online softmax over fixed 64-key tiles starting at the row's
// first visible key; out [rows][q_heads][dim]. Query head h reads KV head
// h / (q_heads / kv_heads). Every block key is visible to every block row when
// window > last_key - start (checked by the caller).
// force_generic selects the reference for the device parity test.
void BlockAttention(const float* q, const void* k_cache, const void* v_cache,
                    float* out, std::size_t rows, std::size_t start,
                    std::size_t last_key, std::size_t q_heads,
                    std::size_t kv_heads, std::size_t dim, std::size_t window,
                    float scale, bool fp32, hipStream_t stream,
                    bool force_generic = false);

}  // namespace muse_glimmer::draft_ops
