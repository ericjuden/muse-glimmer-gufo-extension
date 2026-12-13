# UD-Q4_K_XL: tensor types

Read from the header of `Muse-Glimmer-30B-UD-Q4_K_XL.gguf` by `tools/gguf_types.py`; no tensor data is read.

| Name pattern | Type | Count | Stored bytes |
| --- | --- | ---: | ---: |
| `output.weight` | Q5_K | 1 | 924,571,648 |
| `output_norm.weight` | F32 | 1 | 26,624 |
| `token_embd.weight` | Q4_K | 1 | 756,467,712 |
| `blk.N.attn_gate.weight` | Q4_K | 52 | 797,442,048 |
| `blk.N.attn_k.weight` | Q4_K | 52 | 49,840,128 |
| `blk.N.attn_k_norm.weight` | F32 | 52 | 26,624 |
| `blk.N.attn_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.attn_output.weight` | Q4_K | 45 | 690,094,080 |
| `blk.N.attn_q.weight` | Q4_K | 52 | 797,442,048 |
| `blk.N.attn_q_norm.weight` | F32 | 52 | 26,624 |
| `blk.N.attn_v.weight` | Q4_K | 52 | 49,840,128 |
| `blk.N.ffn_down.weight` | Q4_K | 52 | 3,887,529,984 |
| `blk.N.ffn_gate.weight` | Q4_K | 52 | 3,887,529,984 |
| `blk.N.ffn_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.ffn_up.weight` | Q4_K | 52 | 3,887,529,984 |
| `blk.N.post_attention_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.post_ffw_norm.weight` | F32 | 52 | 1,384,448 |
| `blk.N.attn_output.weight` | Q5_K | 7 | 131,203,072 |

| Type | Tensors | Stored bytes |
| --- | ---: | ---: |
| F32 | 313 | 5,617,664 |
| Q4_K | 410 | 14,803,716,096 |
| Q5_K | 8 | 1,055,774,720 |
| all | 731 | 15,865,108,480 |
