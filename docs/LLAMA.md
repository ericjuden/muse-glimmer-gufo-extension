# Muse Glimmer 1.5 on the Radeon 8060S

This comparison records the first INT4 build. See the [Strix Halo report](STRIX-HALO.md)
for later W4A8, DFlash-2 and attention results.

These tests compare the extension's HIP backend with [llama.cpp b13494](https://github.com/ggml-org/llama.cpp/releases/tag/b13494)
on the same Ryzen AI Max+ 395 (gfx1151), with the same [Meta INT4 GGUF and
DFlash-2 files](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa).
Both engines received the [frozen prompts](../tools/reference/prompts_draft.json)
with the fixture date. The prose input has 186 tokens and the tool prompt
has 944. No tool ran.

The shortest tested draft length, **3**, gave the fastest prose decode
in both engines. For the tool fixture, the fastest Vulkan setting was
**4** and the fastest Gufo setting was **15**. Vulkan spent less time on
prefill for both inputs. For the tool prompt the prefill difference was
large enough to outweigh Gufo's peak decode advantage over 256 tokens.

## Measurements

The llama.cpp rates and prefill times show two observations in run order.
Acceptance counts were identical across repetitions. Gufo figures come
from the [optimized HIP measurement](evidence/device/glimmer15-optimized.log).
Its [benchmark](DFLASH2.md) calls the provider loop directly. The Vulkan
figures use the server's own prompt and decode timers, excluding HTTP
transport and model load. Vulkan counts 255 steps after the first token. Gufo divides 256 output tokens by its generation loop time. This
counting difference is about 0.4%. Host overhead also differs. Comparisons are
specific to these builds, prompts and generated continuations.

| Input | Max draft | Gufo tokens/s | llama.cpp tokens/s | Gufo prefill (s) | llama.cpp prefill (s) | llama.cpp accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 0 | 12.34 | 13.07 / 14.36 | 1.38 | 1.013 / 0.815 | — |
| Prose | 3 | 25.16 | 29.59 / 30.08 | 1.44 | 0.909 / 0.906 | 165 / 265 |
| Prose | 4 | 24.32 | 24.77 / 25.51 | 1.44 | 0.885 / 0.907 | 158 / 379 |
| Prose | 8 | 21.90 | 12.31 / 12.60 | 1.44 | 0.885 / 0.921 | 169 / 666 |
| Prose | 15 | 18.10 | 13.04 / 13.63 | 1.45 | 1.057 / 0.890 | 178 / 1112 |
| Tool | 0 | 11.60 | 13.26 / 14.34 | 7.24 | 2.912 / 2.387 | — |
| Tool | 3 | 33.16 | 39.92 / 39.35 | 7.38 | 2.520 / 2.503 | 184 / 210 |
| Tool | 4 | 38.79 | 48.56 / 48.46 | 7.39 | 2.481 / 2.456 | 199 / 224 |
| Tool | 8 | 47.03 | 28.21 / 29.70 | 7.39 | 2.484 / 2.460 | 219 / 287 |
| Tool | 15 | 51.66 | 27.92 / 44.71 | 7.40 | 3.221 / 2.454 | 230 / 360 |

The tool prompt at 15 varied from 27.92 to 44.71 tokens/s with identical
IDs and acceptance. This setting ran first and last, with warmup disabled.
The runs cannot explain the timing spread.

## Token checks

All 20 requests generated exactly 256 tokens with no cached prompt tokens.
Both repetitions at each maximum matched ID for ID. Across draft lengths,
all tool outputs matched the target-only output. Every drafted prose output
matched the target-only sequence for 58 tokens, then diverged at token 59.
The four drafted outputs subsequently diverged from one another. This is a repeatable difference on this Vulkan build. The
test does not isolate a cause or measure which answer is better.

In the Gufo run, every drafted sequence matched its undrafted counterpart.
That within-engine check alone does not establish agreement between engines.

SHA-256 digests below cover the 256 returned IDs encoded as little-endian
signed 32-bit integers. The common prefix counts consecutive IDs from the
start that match the corresponding llama.cpp target-only result.

| Input | Max draft | Common prefix | SHA-256 |
| --- | --- | ---: | --- |
| Prose | 0 | 256 | `35342eafbe8f384eb28888502fd7e5a97b03f8bb822c14ba225eccb63b3f4c04` |
| Prose | 3 | 58 | `b007c31da3cf5b4c0d2e1bdd4e037c773063de76cf88550cecbb7fe660f233fb` |
| Prose | 4 | 58 | `b84a1559a94b8f8334bb20cd28e0edc5c93b50d28c339f97cd3da95201e2454a` |
| Prose | 8 | 58 | `b56966f64c8b33c0d6c370315c59bd56d555f1e7a8b1198e4f8985aae536cff5` |
| Prose | 15 | 58 | `fe278634890c07abc84e7a62f1ad552b97d032b939444a15e529e64a79cfe3f8` |
| Tool | All | 256 | `77bdb8da6943a1c0a9241d72cd4ed54ea7f93ac6ad35e001b653fe8f8f0dbc42` |

## Reproduce the Vulkan runs

On 2026-12-19 the host's installed b9925 predated Muse Glimmer. The test
used the upstream Ubuntu Vulkan x64 archive for [commit 22089e2be](https://github.com/ggml-org/llama.cpp/tree/22089e2be17c78565b3a63f3d3a2285ff008f83e).
Its compressed SHA-256 was
`02f80114263ec5af6f4f63a2d981d592a878aba49e28a331ba198afcb650f2a2`.
On NixOS the test copy used the system's ELF interpreter and shared
libraries. The server listed `Vulkan0: AMD Radeon 8060S Graphics (RADV STRIX_HALO)`.
It reported `draft-dflash2` and device-buffer feature transfer on drafted
runs. During automatic memory fitting it warned that the draft model needed
the target context. Both models loaded and the server recorded proposal and
acceptance counts.

Generate `$WORK/ids.safetensors` with the first Python block of
[the BF16 instructions](BF16.md). Set `GGUF` to the directory holding the
two model files. Start a fresh server for each setting. Use the order
15, 0, 3, 8, 4 followed by 4, 8, 3, 0, 15. Use an unused loopback port
and keep the same port for the client. A maximum of zero omits the drafter.

```bash
MAX=3
PORT=18513
draft=()
if (( MAX > 0 )); then
  draft=(--model-draft "$GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
         --spec-type draft-dflash --spec-draft-n-max "$MAX" -ngld 999)
fi
llama-server -m "$GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  --host 127.0.0.1 --port "$PORT" -ngl 999 -fa on -c 8192 -np 1 \
  --no-warmup --no-webui "${draft[@]}"
```

Once the model is ready, run this client in a second shell. It submits raw
token IDs in the same order each time, disables prompt reuse and leaves
end-of-turn handling enabled.

```sh
export PORT=18513
python3 - <<'PY'
import hashlib
import json
import os
import struct
import urllib.request
from safetensors.numpy import load_file

inputs = load_file(os.environ["WORK"] + "/ids.safetensors")
url = "http://127.0.0.1:" + os.environ["PORT"] + "/completion"
for name in ("prose", "toolcall"):
    prompt = inputs["ids.a" + name].tolist()
    body = dict(prompt=prompt, n_predict=256, temperature=0, seed=1,
                cache_prompt=False, return_tokens=True)
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.load(r)
    ids = out["tokens"]
    assert out["timings"]["cache_n"] == 0
    assert out["timings"]["prompt_n"] == len(prompt)
    binary = struct.pack(f"<{len(ids)}i", *ids)
    print(name, len(ids), out["stop_type"], out["timings"])
    print(hashlib.sha256(binary).hexdigest())
PY
```
