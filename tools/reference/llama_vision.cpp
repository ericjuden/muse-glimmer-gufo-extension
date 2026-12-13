// SPDX-License-Identifier: MIT
// Image oracle from the pinned llama.cpp (b11719, mtmd, projector muse-glimmer), CPU only.
//
// For one image file and the projector GGUF it writes a safetensors file with
//   pixels_chw.image    F32 [3, H, W]        the graph's `inp_raw` input (llama.cpp's own preprocessed pixels,
//                                            planar, rescaled and normalised)
//   pixel_values.image  F32 [P, 1176]        the same pixels laid out as the transformers processor does
//                                            (raster patch order, each row [temporal 2][channel 3][14][14],
//                                            the temporal copies equal), the layout `--pixels` of
//                                            gpu.q4_vision reads
//   image_features.image F32 [rows, width]  the rows as the text model sees them: mtmd_get_output_embd
//                                            followed by the parameterless RMS norm that llama.cpp's
//                                            muse-glimmer graph applies to every input embedding
//                                            ("embd_norm"; eps = the file's rms epsilon). The official tower
//                                            ends in the same norm (RmsNormToF32), so these are comparable
//                                            with its features. rows = P / merge^2, raster order of the
//                                            merged grid.
//   image_features_raw.image F32 [rows, width]  mtmd_get_output_embd as returned (before that norm)
//   grid.image          I64 [1, 3]           [1, grid_h, grid_w] in patches
// Adapted from the medgemma extension's tools/llama_vision.cpp (own work, MIT): the same mtmd calls, the
// Gemma-specific token budget and logits mode removed, the pixel tensor captured through the scheduler's
// eval callback (the first node that reads `inp_raw`). The text model is memory-mapped (the default).
// Build: tools/reference/build_llama_vision.sh <llama.cpp build dir>
//   llama_vision --model GGUF --mmproj GGUF --image FILE --out OUT.safetensors
// The text model is opened with no layers offloaded (only its hyperparameters are read; memory-mapped).
#include <ggml-backend.h>
#include <ggml.h>
#include <llama.h>
#include <mtmd-helper.h>
#include <mtmd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

[[noreturn]] void Die(const std::string& message) {
  std::fprintf(stderr, "llama_vision: %s\n", message.c_str());
  std::exit(1);
}

struct Capture {
  std::vector<float> pixels;  // inp_raw as stored: [3][ny][nx]
  std::int64_t nx = 0, ny = 0, channels = 0, batch = 0;
  bool done = false;
};

bool EvalCallback(struct ggml_tensor* node, bool ask, void* user) {
  auto* capture = static_cast<Capture*>(user);
  if (!ask || capture->done)
    return false;
  for (int i = 0; i < GGML_MAX_SRC; ++i) {
    const ggml_tensor* src = node->src[i];
    if (src != nullptr && std::strcmp(ggml_get_name(src), "inp_raw") == 0 &&
        src->type == GGML_TYPE_F32) {
      capture->nx = src->ne[0];
      capture->ny = src->ne[1];
      capture->channels = src->ne[2];
      capture->batch = src->ne[3];
      capture->pixels.resize(static_cast<std::size_t>(ggml_nelements(src)));
      ggml_backend_tensor_get(src, capture->pixels.data(), 0,
                              capture->pixels.size() * sizeof(float));
      capture->done = true;
      break;
    }
  }
  return false;
}

struct Tensor {
  std::string name, dtype;
  std::vector<std::int64_t> shape;
  const void* data;
  std::size_t bytes;
};

void WriteSafetensors(const std::string& path, const std::vector<Tensor>& tensors) {
  std::string header = "{";
  std::size_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    header += (i ? ",\"" : "\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (std::size_t d = 0; d < t.shape.size(); ++d)
      header += (d ? "," : "") + std::to_string(t.shape[d]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + t.bytes) + "]}";
    offset += t.bytes;
  }
  header += "}";
  while (header.size() % 8 != 0)
    header += ' ';
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t n = header.size();
  out.write(reinterpret_cast<const char*>(&n), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& t : tensors)
    out.write(static_cast<const char*>(t.data), static_cast<std::streamsize>(t.bytes));
  if (!out)
    Die("cannot write " + path);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, mmproj_path, image_path, out_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc)
        Die("missing value after " + arg);
      return argv[++i];
    };
    if (arg == "--model") model_path = value();
    else if (arg == "--mmproj") mmproj_path = value();
    else if (arg == "--image") image_path = value();
    else if (arg == "--out") out_path = value();
    else Die("usage: llama_vision --model GGUF --mmproj GGUF --image FILE --out OUT.safetensors");
  }
  if (model_path.empty() || mmproj_path.empty() || image_path.empty() || out_path.empty())
    Die("usage: llama_vision --model GGUF --mmproj GGUF --image FILE --out OUT.safetensors");

  ggml_backend_load_all_from_path(LLAMA_VISION_BACKEND_DIR);
  llama_backend_init();
  llama_model_params mparams = llama_model_default_params();
  mparams.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
  if (model == nullptr)
    Die("cannot load " + model_path);

  Capture capture;
  mtmd_context_params params = mtmd_context_params_default();
  params.use_gpu = false;
  params.print_timings = false;
  params.warmup = false;
  params.cb_eval = EvalCallback;
  params.cb_eval_user_data = &capture;
  mtmd_context* mtmd = mtmd_init_from_file(mmproj_path.c_str(), model, params);
  if (mtmd == nullptr)
    Die("cannot load " + mmproj_path);

  mtmd_helper_bitmap_wrapper loaded = mtmd_helper_bitmap_init_from_file(mtmd, image_path.c_str(), false, mtmd_helper_init_opt_default());
  if (loaded.bitmap == nullptr)
    Die("cannot read image " + image_path);
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  const std::string marker = mtmd_get_marker(mtmd);
  const mtmd_input_text text{marker.c_str(), marker.size(), false, true};
  const mtmd_bitmap* bitmaps[] = {loaded.bitmap};
  if (mtmd_tokenize(mtmd, chunks, &text, bitmaps, 1) != 0)
    Die("mtmd_tokenize failed");
  const mtmd_input_chunk* chunk = nullptr;
  for (std::size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
    const auto* candidate = mtmd_input_chunks_get(chunks, c);
    if (mtmd_input_chunk_get_type(candidate) == MTMD_INPUT_CHUNK_TYPE_IMAGE)
      chunk = candidate;
  }
  if (chunk == nullptr)
    Die("no image chunk");
  const std::size_t rows = mtmd_input_chunk_get_n_tokens(chunk);
  if (mtmd_encode_chunk(mtmd, chunk) != 0)
    Die("encode failed");
  const std::size_t width = llama_model_n_embd_inp(model);
  const float* out = mtmd_get_output_embd(mtmd);
  const std::vector<float> raw(out, out + rows * width);
  // llama.cpp's text graph: inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS) on every input embedding.
  double eps = 1e-5;
  {
    char buffer[64] = {0};
    if (llama_model_meta_val_str(model, "muse-glimmer.attention.layer_norm_rms_epsilon", buffer, sizeof(buffer)) > 0)
      eps = std::atof(buffer);
    else
      std::fprintf(stderr, "llama_vision: rms epsilon not in the metadata, using %g\n", eps);
  }
  std::vector<float> features(raw.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double sum = 0;
    for (std::size_t c = 0; c < width; ++c)
      sum += static_cast<double>(raw[r * width + c]) * raw[r * width + c];
    const double scale = 1.0 / std::sqrt(sum / static_cast<double>(width) + eps);
    for (std::size_t c = 0; c < width; ++c)
      features[r * width + c] = static_cast<float>(raw[r * width + c] * scale);
  }
  std::fprintf(stderr, "llama_vision: rms epsilon %g\n", eps);
  if (!capture.done)
    Die("the eval callback never saw inp_raw");
  if (capture.channels != 3 || capture.batch != 1)
    Die("unexpected inp_raw shape");

  // transformers layout: raster patches of 14 x 14, each row [temporal 2][channel][y][x].
  constexpr std::int64_t kPatch = 14, kTemporal = 2;
  const std::int64_t W = capture.nx, H = capture.ny;
  if (W % kPatch != 0 || H % kPatch != 0)
    Die("image sides are not multiples of 14");
  const std::int64_t gw = W / kPatch, gh = H / kPatch;
  const std::int64_t dim = 3 * kTemporal * kPatch * kPatch;
  std::vector<float> patches(static_cast<std::size_t>(gw * gh * dim));
  for (std::int64_t py = 0; py < gh; ++py)
    for (std::int64_t px = 0; px < gw; ++px) {
      float* row = &patches[static_cast<std::size_t>((py * gw + px) * dim)];
      for (std::int64_t t = 0; t < kTemporal; ++t)
        for (std::int64_t c = 0; c < 3; ++c)
          for (std::int64_t y = 0; y < kPatch; ++y)
            for (std::int64_t x = 0; x < kPatch; ++x)
              *row++ = capture.pixels[static_cast<std::size_t>(
                  (c * H + py * kPatch + y) * W + px * kPatch + x)];
    }
  if (static_cast<std::size_t>(gw * gh) != rows * 4)
    Die("patch count " + std::to_string(gw * gh) + " is not 4 x " + std::to_string(rows) + " rows");
  const std::int64_t grid[3] = {1, gh, gw};
  WriteSafetensors(out_path,
                   {{"grid.image", "I64", {1, 3}, grid, sizeof(grid)},
                    {"image_features.image", "F32", {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(width)},
                     features.data(), features.size() * 4},
                    {"image_features_raw.image", "F32", {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(width)},
                     raw.data(), raw.size() * 4},
                    {"pixel_values.image", "F32", {gw * gh, dim}, patches.data(), patches.size() * 4},
                    {"pixels_chw.image", "F32", {3, H, W}, capture.pixels.data(), capture.pixels.size() * 4}});
  std::fprintf(stderr, "llama_vision: %lld x %lld pixels, %lld patches, %zu rows x %zu -> %s\n",
               static_cast<long long>(W), static_cast<long long>(H), static_cast<long long>(gw * gh), rows, width,
               out_path.c_str());
  mtmd_bitmap_free(loaded.bitmap);
  mtmd_input_chunks_free(chunks);
  mtmd_free(mtmd);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
