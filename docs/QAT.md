# Checking Muse Glimmer 1.5 INT4 weight fidelity

The [sampling script](../tools/reference/check_qat.py) compares the packed language weights that Meta released after quantization-aware training (QAT) with four GGUF files. It reads the INT4 target and assistant safetensors directly. No BF16 checkpoint or inference run is needed.

## Reproduce

Use the following revisions. Keep each GGUF target and its corresponding DFlash-2 assistant in the same directory.

| Input | Repository and revision |
| --- | --- |
| Native INT4 target | [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) |
| Native INT4 assistant | [Meta INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) |
| Target and DFlash-2 assistant | [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) |
| UD-Q4_K_XL target and Q4_K_M assistant | [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/1491ead86f7115fd71108463163dbe4382e749d1) |

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/reference/check_qat.py \
  /models/INT4 /models/INT4-assistant /models/Meta-GGUF /models/Unsloth
```

## Method

The script uses NumPy's default generator with seed 20261219 to draw 16 independent row and group pairs per matrix, with replacement. It visits all 418 target matrices in lexical name order, including embeddings, the language head and eight projections in each of 52 layers. The assistant sample covers its feature projection and seven projections in each of five layers. Each sampled group contains 256 weights. The test reuses the [converter](../tools/convert_int4.py) for tensor names and filenames only. It decodes both formats independently.

* Native INT4 stores the even column in the low nibble. Following Meta's packed quantization config, recover `(code + offset) * scale` in FP32, then round to BF16 with ties to even.
* For target Q and K, map native row `r` within a 128-channel head to GGUF row `2 * (r % 64) + r // 64`. The assistant keeps native row order. All other matrices use unchanged row numbers.
* In Q4_K, the high nibble is 32 columns after the low nibble. Decode all eight 6-bit scale factors and minimum multipliers. Check that the eight pairs agree within the 256-weight block. Compare the codes and effective scale `d * scale_factor` with the original codes and FP16 scale. Evaluate `code * (d * scale_factor) - dmin * minimum_factor` in FP32 and apply the same BF16 rounding.
* Compare the two FP32 reconstructions before rounding and the BF16 bits after rounding. Count how often the GGUF minimum is exactly `-offset * scale` in FP32. Hash the raw 144-byte GGUF blocks in sample order to detect differences between target exports independently of their headers and tensor ordering.
* Check every target normalization vector. The Q and K coefficients are constants 3.87 and 1, respectively. For the other block norms, add 1 to each native weight and round to BF16 with ties to even. For the final output norm use the original weight. Compare the resulting FP32 bits with the corresponding GGUF entries.

## Results on the pinned releases

The [CPU run on Strix Halo](evidence/device/glimmer15-qat.log) reproduced the results below. All 1,404,416 values in the 313 normalization tensors matched exactly in both targets.

| GGUF | Exact minimum products | Equal BF16 weights | FP32 max absolute error | FP32 relative L2 error |
| --- | ---: | ---: | ---: | ---: |
| Meta INT4-Q4_K | 635 / 6,688 | 1,651,880 / 1,712,128 (96.4811%) | 8.70228e-6 | 5.04134e-5 |
| Unsloth UD-Q4_K_XL | 635 / 6,688 | 1,710,286 / 1,712,128 (99.8924%) | 7.27177e-5 | 8.95264e-5 |
| Meta DFlash-2 INT4-Q4_K | 2 / 576 | 113,537 / 147,456 (76.9972%) | 1.01566e-4 | 6.23828e-4 |
| Unsloth DFlash-2 Q4_K_M | 55 / 576 | 147,384 / 147,456 (99.9512%) | 4.94719e-5 | 7.96002e-5 |

All sampled codes match, including 1,664 target and 160 assistant Q/K groups with the row mappings above. Both Meta files preserve every sampled scale. For Unsloth, 544 of 6,688 target blocks and 38 of 576 assistant blocks use a scale factor other than one. The effective scales match the native FP16 values in 6,144 target and 538 assistant blocks. Every sampled block of all four files has uniform factors.

Unsloth agrees more often after rounding to BF16 for both target and assistant. Before rounding, Meta has lower FP32 relative L2 error for the target, while Unsloth has lower error for the assistant.

| GGUF | SHA-256 of sampled Q4_K blocks |
| --- | --- |
| Meta INT4-Q4_K | `e88fd7613e77315b6f154e2ad43a0e5bd2d216ea70bf4872e81fab8464661dc1` |
| Unsloth UD-Q4_K_XL | `7bdbcde78e324e5746ad893c8a73b6838b086b6b568b30d1e7d5cf3cf954f75c` |
| Meta DFlash-2 INT4-Q4_K | `c8cb54fa088e080353d9de9b87dc5484be323d48dd89dbdada169b83512b3e49` |
| Unsloth DFlash-2 Q4_K_M | `eb0ae455088a45d05fbcd80f1096bf0e535761ddd68e4ddbddaf945760de1d8f` |

For the two Meta files, the minimum accounts for the observed differences. The Meta target uses a 6-bit multiplier chosen to minimize error when encoding the original fractional offset times the scale. The draft uses a multiplier of one, which leaves more rounding error. Rounding the reconstructed weights to BF16 can amplify a small difference near a rounding boundary.

[Reproducing Meta's GGUF bytes](INT4.md) therefore does not guarantee bitwise agreement with its native INT4 dequantization. These samples cover the language weights only. They cannot establish whole-file identity, token agreement, inference quality or speed. The [W4A8 option](W4A8.md) separately changes activation precision.
