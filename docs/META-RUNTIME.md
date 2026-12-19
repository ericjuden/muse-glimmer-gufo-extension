# Meta’s ROCm runtime on Strix Halo

## Native INT4 results

On 2026-12-19 the AMD wheel recognized the integrated Radeon 8060S as
`ROCm0`. The worker confirmed packed Q4_1 storage on 13 of 52 layers.
These are single runs. Every cell uses 256 generated tokens. The last column
gives the first different prose token, counting from one, compared with
ordinary greedy decoding in the same worker with the same cache format.

| Global KV | Draft maximum | Prose tok/s | Tool tok/s | Prose prefill (s) | Tool prefill (s) | First difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_1 | 0 | 13.45 | 13.28 | 0.644 | 2.238 | — |
| Q4_1 | 3 | 25.11 | 31.63 | 1.173 | 2.287 | 55 |
| Q4_1 | 4 | 32.03 | 32.74 | 0.652 | 2.252 | 143 |
| Q4_1 | 7 | 20.07 | 32.13 | 0.604 | 2.291 | 143 |
| Q4_1 | 8 | 22.44 | 41.80 | 0.650 | 2.261 | 118 |
| Q4_1 | 15 | 24.99 | 52.16 | 0.622 | 2.163 | 215 |
| FP16 | 0 | 12.70 | 13.81 | 0.523 | 2.133 | — |
| FP16 | 3 | 23.65 | 34.91 | 0.614 | 2.243 | 170 |
| FP16 | 4 | 27.98 | 36.36 | 0.624 | 2.258 | 59 |
| FP16 | 7 | 19.27 | 33.44 | 0.621 | 2.248 | 170 |
| FP16 | 8 | 24.70 | 51.23 | 0.631 | 2.158 | 180 |
| FP16 | 15 | 25.51 | 72.95 | 0.624 | 2.147 | 59 |

Within each cache format all five drafted tool responses matched the
undrafted token IDs. All five drafted prose responses differed from the
undrafted sequence. With Q4_1 at a maximum of four the worker accepted
189 of 264 proposals over 66 verification steps on prose. At 15 on the
tool prompt it accepted 222 of 525 over 35 steps with Q4_1 and 245 of
375 over 25 steps with FP16.

The two cache formats produced different undrafted sequences on both
prompts. Different continuations can change acceptance
rates, so a higher throughput here need not mean faster generation of the
same text. These two fixtures do not measure answer quality.

## What this comparison measures

The [ROCm release of muse-inference](https://github.com/meta-models/muse-inference/releases/tag/v0.1.0rc5)
uses an ExecuTorch native worker backed by GGML. The
[export record](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/blob/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/native-int4/provenance/provenance.json)
shows that Meta imported its INT4 Q4_K target with quantization disabled
during conversion. The `general.source.gguf.sha256` values inside all three
PTN archives match the target, DFlash-2 and projector digests in
[models.lock.json](../models.lock.json). This compares two runtimes that
start from the same GGUF files. The [native backend delegates activation
quantization to GGML](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/backends/native/runtime/engine/ggml/GgmlLowerLinear.cpp#L446-L503).
This test cannot establish equivalence to the per-token INT8 training recipe.

The measurements use a Ryzen AI Max+ 395 with Radeon 8060S (gfx1151),
Python 3.12.16 and Transformers 5.18.0. Both engines use an 8,192-token
context, one request at a time and the [same two prompts](../tools/reference/prompts_draft.json).
The bundled 1.5 tokenizer and template have the same hashes as the INT4
checkpoint. Rendering with the fixture date produced the same 186 and 944
input IDs as Gufo. Every request starts with an empty context, temperature
zero and a 256-token limit. The second prompt includes tool definitions.
No tools run.

Meta’s [worker timing](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/extension/llm/batching/metrics.h#L108-L122)
includes the first token in prefill. The [reported decode rate](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/llm_server/cpp/multiplexed_worker.cpp#L244-L254)
uses all completion tokens divided by seconds after the first token.
[Gufo’s benchmark](DFLASH2.md) starts its decode timer just before the first
token selection. Neither timer includes model loading or HTTP.

## Reproduce the worker run

Follow [Meta’s ROCm instructions](https://github.com/meta-models/muse-inference/blob/e6a55248f6ff21b2d4c425dc4edb0adcee8d05ae/docs/rocm.md)
with the `0.1.0rc5+rocm10.0` wheel and AMD’s 10.0.0 core, libraries and
`rocm-sdk-device-gfx1151` wheels. Download the
[native-int4 directory](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/native-int4)
and verify the PTN hashes against that snapshot. The text test loads only
`model.ptn` and, when drafting, `dflash2.ptn`. The
[ROCm preset](https://github.com/meta-models/muse-inference/blob/e6a55248f6ff21b2d4c425dc4edb0adcee8d05ae/models.yaml#L65-L76)
uses a draft maximum of seven and Q4_1 storage for the 13 global layers.
Local layers and the drafter use FP16 cache storage.

From the extension checkout, set `MODEL` to the local native-int4 directory
and `DRAFT` to the requested maximum, using zero to disable drafting.
For the FP16 cache control, set `KV` to `fp16`.
Run the wheel’s native worker directly using its JSONL protocol.

```python
import hashlib, json, os, subprocess
from pathlib import Path
import muse_inference
from muse_inference.glimmer import use_rocm_runtime
from transformers import AutoTokenizer

root = Path(muse_inference.__file__).parent
tokenizer_dir = root / "tokenizers/glimmer_1_5"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
fixture = json.loads(Path("tools/reference/prompts_draft.json").read_text())
model, draft = Path(os.environ["MODEL"]), int(os.environ["DRAFT"])
cmd = [root / "_native/muse_glimmer_batching_worker", "--backend=native",
       f"--pte={model}/model.ptn", f"--tokenizer={tokenizer_dir}/tokenizer.json",
       "--native_device=gpu", "--native_kv_dtype=fp16",
       "--max_session_tokens=8192", "--offgraph_initial_capacity=8192",
       "--max_sessions=1", "--max_decode_sequences=1",
       "--max_inflight_requests=1", "--prefix_cache_entries=0"]
if os.getenv("KV", "q4_1") == "q4_1":
    cmd.append("--kv_storage=q4_1")
if draft:
    cmd += ["--dflash=true", f"--dflash_draft={model}/dflash2.ptn",
            f"--dflash_n_draft={draft}", "--dflash_stats=true"]
with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                      text=True, env=use_rocm_runtime(None)) as worker:
    assert json.loads(worker.stdout.readline())["ready"]
    for i, case in enumerate(fixture["draft_prompts"], 1):
        prompt = tokenizer.apply_chat_template(
            case["messages"], tools=case.get("tools"), tokenize=False,
            current_date=fixture["current_date"], add_generation_prompt=True)
        req = dict(op="generate", request_id=i, prompt=prompt, temperature=0.0,
                   top_p=1.0, top_k=0, seed=0, stop=[], max_new_tokens=256)
        print(json.dumps(req), file=worker.stdin, flush=True)
        while True:
            msg = json.loads(worker.stdout.readline())
            if "error" in msg:
                raise RuntimeError(msg)
            if msg.get("done"):
                assert msg["reused_prompt_tokens"] == 0
                assert msg["prompt_tokens"] == len(tokenizer.encode(
                    prompt, add_special_tokens=False))
                ids = msg.pop("generated_token_ids")
                digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                print(case["name"], digest, msg)
                break
    worker.stdin.close()
    assert worker.wait() == 0
```
