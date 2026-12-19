# Using Meta’s packed INT4 checkpoints

If you already have [Meta’s GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), use it directly. The commands below are for people with [INT4 safetensors](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) and optionally the [INT4 DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928).

From the extension checkout, with Python 3 and NumPy installed, run the target command first. Add the other components as needed. Keep the 1.5 tokenizer files in the original INT4 directory.

```sh
python3 tools/convert_int4.py target /models/int4 --output /models/gguf
python3 tools/convert_int4.py vision /models/int4 --output /models/gguf
python3 tools/convert_int4.py draft /models/int4-assistant --output /models/gguf

gufo prompt --model /models/gguf --muse-tokenizer /models/int4 -p "Hello"
```

| Component | Input | Output size |
| --- | --- | ---: |
| Text target | INT4 shards 1–3 | 15.69 GB |
| Vision projector | INT4 shard 4 | 1.66 GB |
| DFlash-2 | INT4-assistant model.safetensors | 1.88 GB |

Each command gets only the corresponding GGUF header from Hugging Face using a bounded HTTP range. Together the three headers are 26.25 MB. They supply the original tokenizer metadata, template, tensor order and dimensions. For offline use, pass `--headers DIR` containing the corresponding official GGUF files or just their header prefixes under the same filenames. The script checks header hashes before interpreting the data. It writes a temporary file in the output directory and publishes the result only when its SHA-256 matches Meta’s full GGUF file. Existing files are never overwritten.

The conversion preserves the trained 4-bit codes and per-256 scales. It packs fractional offsets into the Q4_K minimum fields using Meta’s different target and assistant conventions. It also converts rotary row order where needed and folds the target’s normalization constants into FP32 vectors. The output follows the GGUF engine’s arithmetic. This route does not implement the [training recipe’s](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json) per-token INT8 activations or 4-bit global KV cache.

Run `python3 -I tools/test_convert_int4.py` for offline synthetic tests. Replace `--output /models/gguf` with `--verify-only` for a full conversion and SHA-256 check without storing a second copy.
