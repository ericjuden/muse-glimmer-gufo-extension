// The rounding points of the fast prefill route, shared by its device
// kernels (prefill_fast.hip) and the CPU test muse_glimmer.prefill_fast_cpu.
// Own work (MIT). HIP-free: under hipcc the functions are also device
// functions; elsewhere plain inline host code. Every file that includes this
// one must be built with -ffp-contract=off (extension.cmake), so that
// `scale * q - offset` is the product rounded to FP32 and then the
// difference, as llama.cpp's dequantize_row_* computes it.
//
// Weights: the vendored device decode (third_party/gufo-qwen-kernels
// quant_blocks.hpp DecodeQuantSub16, the decode the exact kernels run) gives
// each element in FP32, bit-equal to llama.cpp b11719's dequantizer
// (muse_glimmer.gguf_kquant_cpu); that value is rounded once to BF16, nearest
// even (numerics.hpp RoundBf16). Activations: each FP32 value rounded once to
// BF16 the same way. Products: BF16 x BF16 is exact in FP32 and hipBLASLt
// accumulates in FP32; its output is FP32, or BF16 widened when the device
// has no FP32-output product (docs/MODEL-CONTRACTS.md, "Fast prefill").
#pragma once

#include <cstddef>
#include <cstdint>

#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "third_party/gufo-qwen-kernels/quant_blocks.hpp"

namespace muse_glimmer::prefill_fast {

// Values of one 16-element sub-block of a stored row: `row` points at the
// row's first block (an F32 row: its first value), `sub` counts sub-blocks of
// sixteen from the row start. Out: sixteen BF16 values, nearest even.
MUSE_KQ_FN void DecodeSixteenBf16(QuantType type, const void* row,
                                  std::size_t sub, numerics::Bf16 out[16]) {
  if (type == QuantType::kF32) {
    const float* values = static_cast<const float*>(row) + sub * 16;
    for (int j = 0; j < 16; ++j)
      out[j] = numerics::RoundBf16(values[j]);
    return;
  }
  gufo_kernels::QuantSub16 decoded;
  gufo_kernels::DecodeQuantSub16(
      static_cast<gufo_kernels::GgmlType>(static_cast<std::uint16_t>(type)),
      row, sub, decoded);
  for (int j = 0; j < 16; ++j)
    out[j] = numerics::RoundBf16(
        (decoded.scale * static_cast<float>(decoded.q[j])) - decoded.offset);
}

// The BF16 of one activation.
MUSE_KQ_FN numerics::Bf16 ActivationBf16(float value) {
  return numerics::RoundBf16(value);
}

}  // namespace muse_glimmer::prefill_fast
