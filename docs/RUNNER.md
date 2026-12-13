# Text generation: use and limits

Provider `muse_glimmer` (capability `text_generation`, key
`safetensors:MuseGlimmerForConditionalGeneration`, model id
`muse-glimmer-30b`). GPU only (HIP, gfx1151); there is no CPU serving path.

## Use

    gufo model install muse-glimmer-30b
    gufo serve llm --model <model dir> --sessions 1 --cache-ram-bytes off [--muse-ctx 8192]
    gufo prompt --model <model dir> -p "Hello"
    gufo chat --model <model dir>

**`--cache-ram-bytes off` is recommended.** The runner keeps no restorable
cache state, so Gufo's RAM prompt cache would stay empty; turning it off loses
nothing, because the session already keeps the previous conversation's cache
on the device (below). With a zero claim, Gufo 0.41.0 refused the load
whenever its RAM cache was on ("1 session leaves 0 MiB for the RAM cache
above the 4096 MiB host reserve"; measured on the device, docs/STATUS.md), and
`gufo prompt` and `gufo chat` have no option to turn it off. The runner
therefore claims a fixed 16 MiB RAM cache, which nothing fills; Gufo commits
about 11 MB of host pages for it. Measured: `gufo serve llm` with the flag and
`gufo prompt` with Gufo's defaults; `gufo serve llm` without the flag and
`gufo chat` were not run.

`--muse-ctx` sets the context in tokens: default 8192, maximum 32768. The key
and value cache takes 52 KiB per token (0.43 GB at 8192). Without it the
context the host requests is used (`--context`), and a request above 32768 is
refused with a message naming `--muse-ctx`. One session is served at a time
(`--sessions 1`); more is refused.

Sampling defaults come from the model's `generation_config.json`: temperature
1.0, top_p 0.95, top_k 64, in every thinking mode. Generation stops on token
ids 200001 and 200008. A client can still override any of them per request.

Prefix reuse is the session's own: the engine keeps the key and value cache of
the previous conversation, and the next prompt keeps the longest shared prefix
(equal token ids and equal image rows) by truncation, recomputing at least the
last token. The host's checkpoint cache is not used (the runner declares no
prefix reuse and no restorable state; the host's reconcile after a cold start,
at position 0, is accepted, and any other position is refused).

## Limits

1. **Image input needs the vision package.** Image parts are routed to an
   image hook; without it a request with an image is refused with
   "Muse-Glimmer image input is not available in this build" and the model is
   not advertised as vision-capable.
2. **Tool calls are refused.** A request with `tools`, a tool message or an
   assistant tool call is refused with "Muse-Glimmer does not support tool
   calling in this release".
3. **Reasoning-channel text is returned unsplit.** The model's channel markup
   (its `<|start|>`/`<|message|>` protocol tokens) is decoded as ordinary
   text; Gufo's reasoning splitter looks for `<think>` and does not see it, so
   channel content appears in the reply.

Also: no speculative decoding, no YaRN, one session, whole-prompt prefill
(cancellation is checked between 1024-token chunks and between decode tokens).

## Receipts

`tools/serving_check.py` runs one non-stream request, one stream request, a
stop sequence, a context-limit error, a 1,925-token prompt and (with
`--image`) one image request against a loopback server and writes
`receipt.json` with Gufo's timings. It is a hardware-step tool. The measured
receipt is `docs/artifacts/serving-receipt.json`.
