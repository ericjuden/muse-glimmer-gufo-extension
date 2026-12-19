# Gufo extension survey for Muse Glimmer 1.5

The [catalogue](https://gufo.blog/extensions) groups capabilities, and
one extension can appear in several categories. For a count by ID on
19 December 2026, the [host lock](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/extensions.lock) has 13 built-ins and the
[registry](https://github.com/gufo-org/gufo-extension/blob/fb04d11c3cdb764a880cce86bbac235980f92c66/index.json) has 46 entries. They share `deepseek41flash`,
giving **58 distinct IDs**. An entry here does not guarantee a build
against every Gufo API. This inventory excludes pending registry PRs.
The review focused on implementation patterns in text generation and
their tests. We did not install or benchmark the other extensions.

## Where to look when building an extension

| Starting point | Useful pattern | Application to Muse |
| --- | --- | --- |
| [Qwen kernels](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/families/qwen/kernels/small_batch_gemm.hpp) | Separate kernel widths and preserve summation order | [Donor history](../third_party/gufo-qwen-kernels/README.md) records the source and local changes. Check narrow, full-width and single-row results against each other. |
| [Qwen verification](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/families/qwen/kernels/verify_gemm_27b.hip#L552-L630) | Time representative weight buffers with alternating controls and tune each shape separately. | Compare actual 4, 5, 8, 9 and 16 row workloads. Test the 33,280-column feature projection independently of the target layers. |
| [DeepSeek 4.1 Flash](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/deepseek41flash/kernels/rocm/ds41_gemv.hip.cpp#L445-L491) | Combine independent projections in a dispatch. | K and V share inputs. Gate and up share inputs too, though fusing activation math also requires checking the order of operations. |
| [Inkling 2](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/inkling2/draft_policy.hpp) | Estimate tokens emitted per verification cost. A longer draft can waste work even if it accepts more tokens. | Measure cost at each physical launch width. The 1.5 drafter supports up to 15 proposals. Borrowing Inkling's learned constants would assume the same model and costs. |
| [Gemma 4](https://github.com/franzmoca/gemma4-gufo-extension/blob/5a6a986e480a8bc79c46a46a7f641b2c66d7fc4f/tools/draft_replay.cpp) and [its policy tests](https://github.com/franzmoca/gemma4-gufo-extension/blob/5a6a986e480a8bc79c46a46a7f641b2c66d7fc4f/tests/draft_policy_test.cpp) | Replay draft decisions offline. Test calibration and selection independently of kernels. | Keep an undrafted control and record acceptance separately from elapsed time. Only a fresh generation measures the cost after a policy changes the next starting position. |
| [Nemotron](https://github.com/gufo-extensions/nemotron/blob/e7ab2dac7bd06a6b330485f40220ec712af6f2d8/speculative.cpp) and [Nemotron E4B](https://github.com/AE86takumi-ai/nemotron-e4b-gufo-extension/blob/d9566f76ab55bad16bc63b4249ebc6376210f11e/draft_policy.cpp) | Weight the chance of reaching later proposals against verification time. | Test on both repetitive and open-ended inputs. Thresholds, proposal distributions and hardware timings are model-specific. |
| [Flint](https://github.com/brunobarbosaux-ai/flint-gufo-extension/blob/dcccec1bec9941973c6e6e0e66273b8db1953c89/tools/drafter_sweep.py) | Compare proposed tokens across a range of offsets, separate from the final answer. | Report generated IDs, verified proposals and elapsed time independently. A higher acceptance fraction alone can hide a slower decoder. |
| [Strycast](https://github.com/slimsami/strycast-qwen35moe-gufo-extension/blob/c1b890dad636daf810460b46c6d5def98a8fb5ee/q35/model/hip/qwen_speculative_verifier.cpp) | Let the verifier keep sampling state on device and request hidden rows or logits as needed. | [Muse verification](DFLASH2.md) uses GPU reductions on eligible greedy requests. Keep the general sampler for requests that need scores or penalties. |
| [LFM3](https://github.com/gufo-org/lfm3-gufo-extension/blob/565c0e23d3dcbc21496b7fde6f6779de9b5acaf0/tests/continuation_layout_test.cpp) and [Nemotron restore tests](https://github.com/gufo-extensions/nemotron/blob/e7ab2dac7bd06a6b330485f40220ec712af6f2d8/tests/continuation_test.cpp) | Test cache shape, partial restores and restoring over a longer slot. | [Muse reuse](STRIX-HALO.md#reusing-an-agent-conversation) compares the response to a fresh server. Session prefix reuse alone does not demonstrate portable checkpoint restoration. |
| [LFM3 Q8 prefill](https://github.com/gufo-org/lfm3-gufo-extension/blob/565c0e23d3dcbc21496b7fde6f6779de9b5acaf0/hip/q8_prefill.hpp) | Scale rows by powers of two before lower-precision projection. | A possible separate prefill experiment. This changes rounding and requires an explicit arithmetic choice and fresh quality tests. |
| [Flash-Next IQ](https://github.com/storm1er/flash-next-iq-gufo-extension/blob/484f489d32f8090941ca1304506350afa8210fcf/src/kernels/rocm/mmq/VENDOR.md) and [EXL3](https://github.com/gufo-org/qwen38-flash-next-exl3-gufo-extension/blob/3b3675c7f2fcab549b9f7a26606bc54255da183f/README.md) | Record kernel origin, preserve the native format's layout contract and validate arithmetic while opening a file. | Keep file identity, device layout and numerical mode distinct. The two INT4 exports have the same GGML type and different scale factors. Check the actual factors before specializing. |

These links point to the revisions reviewed. Only the [upstream inventory](../UPSTREAM.md)
and vendored source notices identify code incorporated into this extension.

## Extension inventory

Each ID appears once, grouped by a primary use for this survey.
The catalogue offers finer-grained filters, including model families,
platforms and licenses.

### Text and multimodal generation

Built into Gufo

[`deepseek41flash`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/deepseek41flash), [`inkling2`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/inkling2), [`loom`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/loom), [`qwen`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/qwen), [`qwen38_flash_next`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/qwen38_flash_next), [`qwen4_35b_a3b`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/qwen4_35b_a3b).

Registry

[`diffusion_gemma`](https://github.com/gabrielperales/diffusiongemma-gufo-extension), [`flash_next_gyro`](https://github.com/smpurkis/gyro-gufo-extension), [`flash_next_iq`](https://github.com/storm1er/flash-next-iq-gufo-extension), [`flint`](https://github.com/brunobarbosaux-ai/flint-gufo-extension), [`gemma4`](https://github.com/franzmoca/gemma4-gufo-extension), [`granite`](https://github.com/mecattaf/granite-gufo-extension), [`hy4flash`](https://github.com/franzmoca/hy4-gufo-extension), [`kolibri1`](https://github.com/accemlcc/kolibri-gufo-extension), [`lfm3`](https://github.com/gufo-org/lfm3-gufo-extension), [`ling32air`](https://github.com/accemlcc/ling32-gufo-extension), [`medgemma`](https://github.com/mecattaf/medgemma-gufo-extension), [`mimo_v26`](https://github.com/felladrin/mimo-v26-gufo-extension), [`minimax_m31`](https://github.com/felladrin/minimax-m31-gufo-extension), [`muse_glimmer`](https://github.com/mecattaf/muse-glimmer-gufo-extension), [`nemotron`](https://github.com/gufo-extensions/nemotron), [`nemotron_e4b`](https://github.com/AE86takumi-ai/nemotron-e4b-gufo-extension), [`qwen38_flash_next_exl3`](https://github.com/gufo-org/qwen38-flash-next-exl3-gufo-extension), [`qwen38_flash_next_flavors`](https://github.com/codibre/qwen38-flash-next-flavors-gufo-extension), [`qwen4moe_flavors`](https://github.com/codibre/qwen4moe_flavors_gufo_extension), [`strycast_qwen35moe`](https://github.com/slimsami/strycast-qwen35moe-gufo-extension).

### Speech, audio and music

Built into Gufo

[`qwen3_asr`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/qwen3_asr), [`qwen3_tts`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/qwen3_tts), [`yue2`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/yue2).

Registry

[`ace_step`](https://github.com/D3rPapst/ace-step-gufo-extension), [`cohere_transcribe`](https://github.com/mminggmmingg/cohere-transcribe-gufo-extension), [`nemotron_asr`](https://github.com/gufo-extensions/nemotron_asr), [`omnivoice`](https://github.com/gufo-extensions/omnivoice), [`voxcpm`](https://github.com/gufo-extensions/voxcpm).

### Image, video, vector graphics and 3D

Built into Gufo

[`minimax_h3`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/minimax_h3), [`qwen_image_21`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/qwen_image_21).

Registry

[`flux_klein`](https://github.com/accemlcc/flux-klein-gufo-extension), [`gufo3d`](https://github.com/D3rPapst/3d-gufo-extension), [`krea2`](https://github.com/accemlcc/krea2-gufo-extension), [`unlimited_svg`](https://github.com/mecattaf/unlimited-svg-gufo-extension), [`upscale`](https://github.com/D3rPapst/upscale-gufo-extension).

### Retrieval and ranking

Built into Gufo

[`embedding_gemma2`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/embedding_gemma2), [`qwen3_reranker`](https://github.com/gufo-org/gufo/tree/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/models/qwen3_reranker).

Registry

[`qwen3_embedding`](https://github.com/twstagg/qwen3-embedding-gufo-extension), [`qwen3_embedding_4b`](https://github.com/mecattaf/qwen3-embedding-4b-gufo-extension), [`qwen3_embedding_8b`](https://github.com/mecattaf/qwen3-embedding-8b-gufo-extension), [`qwen3_reranker_4b`](https://github.com/alextaujenis-ai/qwen3-reranker-4b-gufo), [`qwen3_reranker_8b`](https://github.com/mecattaf/qwen3-reranker-8b-gufo-extension), [`qwen3_reranker_q8`](https://github.com/twstagg/qwen3-reranker-gufo-extension), [`qwen3_vl_retrieval`](https://github.com/mecattaf/qwen3-vl-retrieval-gufo-extension).

### Decisions, filtering and memory

Registry

[`clef2`](https://github.com/mecattaf/clef2-gufo-extension), [`hymemory`](https://github.com/mecattaf/hy-memory-gufo-extension), [`pplx_decider`](https://github.com/ConjunctionCreature/pplx-decider-gufo-extension), [`privacy_filter`](https://github.com/mecattaf/privacy-filter-gufo-extension), [`qwen3_guard`](https://github.com/mecattaf/qwen3-guard-gufo-extension), [`reax`](https://github.com/mecattaf/reax-gufo-extension).

### Model inspection

Registry

[`gemmascope`](https://github.com/mecattaf/gemmascope-gufo-extension), [`qwen38_jlens`](https://github.com/mecattaf/qwen38-jlens-gufo-extension).
