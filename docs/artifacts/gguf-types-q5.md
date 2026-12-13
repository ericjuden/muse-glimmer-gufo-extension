# UD-Q5_K_XL: tensor types

Read from the header of `Muse-Glimmer-30B-UD-Q5_K_XL.gguf` by `tools/gguf_types.py`; no tensor data is read.

| Name pattern | Type | Count | Stored bytes |
| --- | --- | ---: | ---: |
| `output.weight` | Q8_0 | 1 | 1,428,883,456 |
| `output_norm.weight` | F32 | 1 | 26,624 |
| `token_embd.weight` | Q6_K | 1 | 1,103,182,080 |
| `blk.N.attn_gate.weight` | Q8_0 | 52 | 1,506,279,424 |
| `blk.N.attn_k.weight` | Q8_0 | 52 | 94,142,464 |
| `blk.N.attn_k_norm.weight` | F32 | 52 | 26,624 |
| `blk.N.attn_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.attn_output.weight` | Q6_K | 45 | 1,006,387,200 |
| `blk.N.attn_q.weight` | Q6_K | 52 | 1,162,936,320 |
| `blk.N.attn_q_norm.weight` | F32 | 52 | 26,624 |
| `blk.N.attn_v.weight` | Q8_0 | 52 | 94,142,464 |
| `blk.N.ffn_down.weight` | Q6_K | 52 | 5,669,314,560 |
| `blk.N.ffn_gate.weight` | Q5_K | 52 | 4,751,425,536 |
| `blk.N.ffn_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.ffn_up.weight` | Q5_K | 52 | 4,751,425,536 |
| `blk.N.post_attention_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.post_ffw_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.attn_output.weight` | Q8_0 | 7 | 202,768,384 |

| Type | Tensors | Stored bytes |
| --- | ---: | ---: |
| F32 | 313 | 5,617,664 |
| Q5_K | 104 | 9,502,851,072 |
| Q6_K | 150 | 8,941,820,160 |
| Q8_0 | 164 | 3,326,216,192 |
| all | 731 | 21,776,505,088 |
