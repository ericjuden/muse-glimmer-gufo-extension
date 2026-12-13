# UD-Q6_K_XL: tensor types

Read from the header of `Muse-Glimmer-30B-UD-Q6_K_XL.gguf` by `tools/gguf_types.py`; no tensor data is read.

| Name pattern | Type | Count | Stored bytes |
| --- | --- | ---: | ---: |
| `output.weight` | Q8_0 | 1 | 1,428,883,456 |
| `output_norm.weight` | F32 | 1 | 26,624 |
| `token_embd.weight` | Q8_0 | 1 | 1,428,883,456 |
| `blk.N.attn_gate.weight` | Q8_0 | 52 | 1,506,279,424 |
| `blk.N.attn_k.weight` | Q8_0 | 52 | 94,142,464 |
| `blk.N.attn_k_norm.weight` | F32 | 52 | 26,624 |
| `blk.N.attn_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.attn_output.weight` | Q8_0 | 52 | 1,506,279,424 |
| `blk.N.attn_q.weight` | Q8_0 | 52 | 1,506,279,424 |
| `blk.N.attn_q_norm.weight` | F32 | 52 | 26,624 |
| `blk.N.attn_v.weight` | Q8_0 | 52 | 94,142,464 |
| `blk.N.ffn_down.weight` | Q8_0 | 52 | 7,343,112,192 |
| `blk.N.ffn_gate.weight` | Q6_K | 52 | 5,669,314,560 |
| `blk.N.ffn_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.ffn_up.weight` | Q6_K | 52 | 5,669,314,560 |
| `blk.N.post_attention_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.post_ffw_norm.weight` | F32 | 52 | 1,384,448 |

| Type | Tensors | Stored bytes |
| --- | ---: | ---: |
| F32 | 313 | 5,617,664 |
| Q6_K | 104 | 11,338,629,120 |
| Q8_0 | 314 | 14,908,002,304 |
| all | 731 | 26,252,249,088 |
