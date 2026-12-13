// SPDX-License-Identifier: MIT
// Teacher-forced reference capture "q4v1" from a pinned llama.cpp build, CPU
// backend only.
//
// Adapted from tools/llama_logits.cpp of the medgemma-gufo-extension tree (same
// author): the eval-callback trace of "l_out-<n>" tensors and the llama_batch
// loop are kept; the output format, the greedy loop, the top-2 margins and the
// CPU-only context are new.
//
// For each case <p> given as "--case <p>=<ids.i32>" (little-endian int32 token
// ids) it writes, in safetensors format (names as the v1 transformers capture):
//   ids.<p>           I64 [T]    the input ids
//   top1.<p>          I64 [T]    argmax of the logits at every position (lowest
//   index on ties) margin.<p>        F32 [T]    top-1 minus top-2 logit at
//   every position logits_last.<p>   F32 [V]    logits of the last position
//   taps.<p>          F32 [K,H]  last-position residual after the layers given
//   by --taps greedy.<p>        I64 [N]    N ids from this tool's own greedy
//   loop (no EOS stop) greedy_margin.<p> F32 [N]    top-1 minus top-2 logit of
//   the step that produced each id
// plus a JSON file (--meta) with what the build exposed (tensor name families,
// taps seen, threads). Positions are evaluated in ONE batch with logits at
// every position (the prompt must fit
// --batch); K/V are the context defaults (f16). No GPU: n_gpu_layers is 0 and
// the build is expected to have no GPU backend (the tool refuses to run if a
// GPU device is registered). Build: tools/reference/build_llama_capture.sh
// <llama.cpp build dir>
#include <ggml-backend.h>
#include <ggml.h>
#include <llama.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

[[noreturn]] void Die(const std::string& message) {
  std::fprintf(stderr, "llama_capture: %s\n", message.c_str());
  std::exit(1);
}

struct Tap {
  std::set<int> wanted;
  bool active{false};
  std::map<int, std::vector<float>>
      rows;                        // layer -> last row of the prompt pass
  std::set<int> seen_layers;       // every l_out-<n> offered by the graph
  std::set<std::string> families;  // tensor names with digits folded to N
  std::uint32_t width{0};
  bool all_layers{false};  // --all-layers: every l_out-<n>, every row
  std::map<int, std::vector<float>> full;  // layer -> [rows][width]
  std::int64_t full_rows{0};
};

std::string Family(const std::string& name) {
  std::string out;
  for (std::size_t i = 0; i < name.size(); ++i) {
    if (name[i] >= '0' && name[i] <= '9') {
      while (i + 1 < name.size() && name[i + 1] >= '0' && name[i + 1] <= '9')
        ++i;
      out += 'N';
    } else {
      out += name[i];
    }
  }
  return out;
}

bool TapCallback(struct ggml_tensor* t, bool ask, void* user) {
  auto* tap = static_cast<Tap*>(user);
  const std::string name = ggml_get_name(t);
  if (ask) {
    tap->families.insert(Family(name));
  }
  if (name.rfind("l_out-", 0) != 0) {
    return ask ? false : true;
  }
  const int layer = std::atoi(name.c_str() + 6);
  if (ask) {
    tap->seen_layers.insert(layer);
    return tap->active && t->type == GGML_TYPE_F32 &&
           (tap->all_layers || tap->wanted.count(layer) != 0);
  }
  if (!tap->active || t->type != GGML_TYPE_F32 ||
      (!tap->all_layers && tap->wanted.count(layer) == 0))
    return true;
  const std::int64_t width = t->ne[0], rows = t->ne[1];
  if (tap->all_layers) {
    std::vector<float> every(static_cast<std::size_t>(width * rows));
    ggml_backend_tensor_get(t, every.data(), 0, every.size() * sizeof(float));
    tap->width = static_cast<std::uint32_t>(width);
    tap->full_rows = rows;
    tap->full[layer] = std::move(every);
  }
  if (tap->wanted.count(layer) == 0)
    return true;
  std::vector<float> last(static_cast<std::size_t>(width));
  ggml_backend_tensor_get(t, last.data(),
                          static_cast<std::size_t>(rows - 1) * t->nb[1],
                          last.size() * sizeof(float));
  tap->width = static_cast<std::uint32_t>(width);
  tap->rows[layer] = std::move(last);
  return true;
}

struct Tensor {
  std::string name, dtype;
  std::vector<std::uint64_t> shape;
  std::vector<char> bytes;
};

void WriteSafetensors(const std::string& path,
                      const std::vector<Tensor>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  bool first = true;
  for (const auto& t : tensors) {
    if (!first)
      header += ",";
    first = false;
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i) {
      header += (i ? "," : "") + std::to_string(t.shape[i]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + t.bytes.size()) + "]}";
    offset += t.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0)
    header += ' ';
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t n = header.size();
  out.write(reinterpret_cast<const char*>(&n), 8);  // little-endian host
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& t : tensors)
    out.write(t.bytes.data(), static_cast<std::streamsize>(t.bytes.size()));
  if (!out)
    Die("cannot write " + path);
}

template<typename T>
Tensor Make(const std::string& name, const char* dtype,
            std::vector<std::uint64_t> shape, const std::vector<T>& v) {
  Tensor t{name, dtype, std::move(shape), {}};
  t.bytes.resize(v.size() * sizeof(T));
  std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
  return t;
}

// Top-1 (lowest index on ties) and top-1 minus top-2 of one logits row.
void Top2(const float* row, std::int32_t n, std::int64_t* id, float* margin) {
  std::int32_t best = 0;
  for (std::int32_t i = 1; i < n; ++i) {
    if (row[i] > row[best])
      best = i;
  }
  float second = -3.4e38f;
  for (std::int32_t i = 0; i < n; ++i) {
    if (i != best && row[i] > second)
      second = row[i];
  }
  *id = best;
  *margin = row[best] - second;
}

void Usage() {
  std::fprintf(stderr,
               "usage: llama_capture --model GGUF --case NAME=IDS.i32 [--case "
               "...] --output "
               "capture.safetensors --meta meta.json\n"
               "       [--taps 1,13,25,37,49,51] [--greedy 32] [--threads N] "
               "[--batch 512]\n"
               "       [--all-layers] (resid.<case> [layers][T][H]: every "
               "l_out, every position)\n"
               "       [--kv f16|f32] [--flash auto|off]\n");
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, output_path, meta_path;
  std::vector<std::pair<std::string, std::string>> cases;
  Tap tap;
  std::vector<int> tap_order;
  int greedy_n = 32, threads = 24;
  std::uint32_t batch = 512;
  std::string kv = "f16", flash = "auto";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc)
        Usage();
      return argv[++i];
    };
    if (arg == "--model")
      model_path = value();
    else if (arg == "--output")
      output_path = value();
    else if (arg == "--meta")
      meta_path = value();
    else if (arg == "--greedy")
      greedy_n = std::stoi(value());
    else if (arg == "--threads")
      threads = std::stoi(value());
    else if (arg == "--batch")
      batch = std::stoul(value());
    else if (arg == "--kv")
      kv = value();
    else if (arg == "--flash")
      flash = value();
    else if (arg == "--all-layers")
      tap.all_layers = true;
    else if (arg == "--case") {
      const std::string v = value();
      const auto eq = v.find('=');
      if (eq == std::string::npos)
        Usage();
      cases.emplace_back(v.substr(0, eq), v.substr(eq + 1));
    } else if (arg == "--taps") {
      std::stringstream ss(value());
      for (std::string item; std::getline(ss, item, ',');) {
        tap_order.push_back(std::stoi(item));
        tap.wanted.insert(tap_order.back());
      }
    } else
      Usage();
  }
  if (model_path.empty() || output_path.empty() || cases.empty() || batch == 0)
    Usage();

  ggml_backend_load_all();
  for (std::size_t d = 0; d < ggml_backend_dev_count(); ++d) {
    const auto type = ggml_backend_dev_type(ggml_backend_dev_get(d));
    if (type == GGML_BACKEND_DEVICE_TYPE_GPU ||
        type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
      Die("a GPU backend is registered in this build; this tool is CPU only");
    }
  }
  llama_backend_init();
  llama_model_params mparams = llama_model_default_params();
  mparams.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
  if (model == nullptr)
    Die("cannot load " + model_path);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const std::int32_t n_vocab = llama_vocab_n_tokens(vocab);

  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = 1024;
  cparams.n_batch = batch;
  cparams.n_ubatch = batch;
  cparams.n_seq_max = 1;
  cparams.n_threads = threads;
  cparams.n_threads_batch = threads;
  cparams.cb_eval = TapCallback;
  cparams.cb_eval_user_data = &tap;
  // K/V types and flash attention stay at the library defaults (f16 K/V, flash
  // AUTO) unless --kv f32 or --flash off is given (the bisect of package M6).
  if (kv != "f16" && kv != "f32")
    Die("--kv must be f16 or f32");
  if (flash != "auto" && flash != "off")
    Die("--flash must be auto or off");
  if (kv == "f32") {
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
  }
  if (flash == "off")
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  llama_context* ctx = llama_init_from_model(model, cparams);
  if (ctx == nullptr)
    Die("cannot create context");

  std::vector<Tensor> out;
  std::ostringstream meta_cases;
  bool first_case = true;
  for (const auto& [name, path] : cases) {
    std::ifstream in(path, std::ios::binary);
    std::vector<llama_token> tokens;
    for (std::int32_t t; in.read(reinterpret_cast<char*>(&t), sizeof(t));)
      tokens.push_back(t);
    if (tokens.empty())
      Die("no ids in " + path);
    const auto n = static_cast<std::uint32_t>(tokens.size());
    if (n > batch)
      Die("prompt " + name + " does not fit --batch");
    if (n + static_cast<std::uint32_t>(greedy_n) > cparams.n_ctx)
      Die("context too small");

    llama_memory_clear(llama_get_memory(ctx), true);
    tap.rows.clear();
    tap.full.clear();
    tap.active = true;
    llama_batch b = llama_batch_init(static_cast<std::int32_t>(batch), 0, 1);
    b.n_tokens = static_cast<std::int32_t>(n);
    for (std::uint32_t j = 0; j < n; ++j) {
      b.token[j] = tokens[j];
      b.pos[j] = static_cast<llama_pos>(j);
      b.n_seq_id[j] = 1;
      b.seq_id[j][0] = 0;
      b.logits[j] = 1;
    }
    if (llama_decode(ctx, b) != 0)
      Die("decode failed for " + name);
    tap.active = false;

    std::vector<std::int64_t> ids(tokens.begin(), tokens.end()), top1(n);
    std::vector<float> margin(n), last;
    for (std::uint32_t j = 0; j < n; ++j) {
      const float* row =
          llama_get_logits_ith(ctx, static_cast<std::int32_t>(j));
      if (row == nullptr)
        Die("missing logits");
      Top2(row, n_vocab, &top1[j], &margin[j]);
      if (j + 1 == n)
        last.assign(row, row + n_vocab);
    }
    std::vector<std::int64_t> greedy;
    std::vector<float> greedy_margin;
    std::vector<float> cur = last;
    for (int step = 0; step < greedy_n; ++step) {
      std::int64_t id;
      float m;
      Top2(cur.data(), n_vocab, &id, &m);
      greedy.push_back(id);
      greedy_margin.push_back(m);
      if (step + 1 == greedy_n)
        break;
      llama_token tok =
          static_cast<llama_token>(id);  // the batch keeps this pointer
      llama_batch one = llama_batch_get_one(&tok, 1);
      if (llama_decode(ctx, one) != 0)
        Die("greedy decode failed for " + name);
      const float* row = llama_get_logits_ith(ctx, 0);
      if (row == nullptr)
        Die("missing greedy logits");
      cur.assign(row, row + n_vocab);
    }
    llama_batch_free(b);

    out.push_back(Make("ids." + name, "I64", {n}, ids));
    out.push_back(Make("top1." + name, "I64", {n}, top1));
    out.push_back(Make("margin." + name, "F32", {n}, margin));
    out.push_back(Make("logits_last." + name, "F32",
                       {static_cast<std::uint64_t>(n_vocab)}, last));
    if (!tap_order.empty() && tap.rows.size() == tap.wanted.size()) {
      std::vector<float> taps;
      for (int layer : tap_order)
        taps.insert(taps.end(), tap.rows[layer].begin(), tap.rows[layer].end());
      out.push_back(
          Make("taps." + name, "F32", {tap_order.size(), tap.width}, taps));
    }
    if (tap.all_layers) {
      const auto layers = static_cast<std::uint64_t>(tap.full.size());
      if (layers == 0 || tap.full_rows != static_cast<std::int64_t>(n))
        Die("--all-layers: l_out tensors do not hold every position");
      std::vector<float> resid;
      std::uint64_t expect = 0;
      for (const auto& [layer, values] : tap.full) {  // ascending layer order
        if (static_cast<std::uint64_t>(layer) != expect++)
          Die("--all-layers: a layer is missing");
        resid.insert(resid.end(), values.begin(), values.end());
      }
      out.push_back(Make("resid." + name, "F32", {layers, n, tap.width}, resid));
    }
    out.push_back(Make("greedy." + name, "I64", {greedy.size()}, greedy));
    out.push_back(
        Make("greedy_margin." + name, "F32", {greedy.size()}, greedy_margin));
    meta_cases << (first_case ? "" : ",") << "\"" << name
               << "\":{\"tokens\":" << n
               << ",\"taps_captured\":" << tap.rows.size() << "}";
    first_case = false;
    std::fprintf(stderr,
                 "llama_capture: %s: %u positions, %zu taps, %zu greedy\n",
                 name.c_str(), n, tap.rows.size(), greedy.size());
  }
  WriteSafetensors(output_path, out);

  if (!meta_path.empty()) {
    std::ofstream m(meta_path);
    m << "{\"n_vocab\":" << n_vocab
      << ",\"n_layer\":" << llama_model_n_layer(model)
      << ",\"threads\":" << threads
      << ",\"n_gpu_layers\":0,\"n_ctx\":" << cparams.n_ctx
      << ",\"n_batch\":" << batch << ",\"flash_attn_requested\":\"" << flash << "\""
      << ",\"cache_type_k\":\"" << kv << "\",\"cache_type_v\":\"" << kv << "\""
      << ",\"all_layers\":" << (tap.all_layers ? "true" : "false")
      << ",\"system_info\":"
         "\"";
    for (const char* p = llama_print_system_info(); *p; ++p) {
      if (*p == '"' || *p == '\\')
        m << '\\';
      if (*p == '\n')
        m << ' ';
      else
        m << *p;
    }
    m << "\",\"l_out_layers_seen\":[";
    bool f = true;
    for (int l : tap.seen_layers) {
      m << (f ? "" : ",") << l;
      f = false;
    }
    m << "],\"tap_layers\":[";
    f = true;
    for (int l : tap_order) {
      m << (f ? "" : ",") << l;
      f = false;
    }
    m << "],\"tensor_name_families\":[";
    f = true;
    for (const auto& s : tap.families) {
      m << (f ? "" : ",") << "\"" << s << "\"";
      f = false;
    }
    m << "],\"cases\":{" << meta_cases.str() << "}}\n";
  }
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
