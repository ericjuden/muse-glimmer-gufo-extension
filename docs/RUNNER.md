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

`--muse-ctx` sets the context in tokens: default 8192, maximum 1,048,576 for
the GGUF provider (32768 for BF16). Up to 32768 the key and value cache takes
52 KiB per token (0.43 GB at 8192). Without it the context the host requests
is used (`--context`), and a request above the maximum is refused with a
message naming `--muse-ctx`. One session is served at a time (`--sessions
1`); more is refused.

### Long context

Of the 52 layers, 39 use sliding-window attention (2048 keys) and 13 attend
to every position. Above 32768 positions only the 13 full layers keep a row
per position (13 KiB per token, 4 KiB with `--muse-q4-kv`); the sliding
layers and the drafter keep 32768 rows (`gguf/sliding_rows.hpp`). When an
append would run past the last row, the newest half moves to the front.
Rows stay in position order, so the attention kernels read the same keys in
the same order and give the same bits. A truncation over more than about
14,000 discarded positions cannot keep its prefix (the moved rows are gone);
that prompt is then read again from the start.

| Context | Target K/V | Drafter K/V | Device claim with the drafter (UD-Q4_K_XL) |
| ---: | ---: | ---: | ---: |
| 32,768 | 1.745 GB | 0.671 GB | 20.1 GB |
| 131,072 | 3.053 GB | 0.671 GB | 21.5 GB |
| 1,048,576 | 15.267 GB | 0.671 GB | 34.6 GB |

(Computed; the claim also holds RoPE tables of 512 bytes per position for
the target and the drafter.)

Measured on gfx1151 with UD-Q4_K_XL and DFlash-2 (greedy, low effort):

- Bits: the same 12,389-token prompt at context 16384 gave the same reply,
  reasoning, 158 tokens and draft acceptance (108 of 200) with the sliding
  rows capped at 4096 (`GUFO_MUSE_GLIMMER_SLIDING_ROWS=4096`, a diagnostic;
  the rows moved twice) as without; the next turn reused 12,390 of 12,419
  positions after the moves.
- A 52,941-token prompt at context 65536 found a code placed near its start;
  prompt reading averaged 75 tokens/s (702 s), decode 19 tokens/s. The next
  turn reused 52,942 positions and took 3.0 s, decoding at 22.6 tokens/s
  (about 29 at 12,000 positions).

Prompt reading costs grow with the position (the full layers' attention), so
a cold prompt of several hundred thousand tokens takes hours on this route;
a conversation that grows turn by turn reads only its new tokens.

Sampling defaults come from the model's `generation_config.json`: temperature
1.0, top_p 0.95, top_k 64, in every thinking mode. Generation stops on token
ids 200001 and 200008. A client can still override any of them per request.

Prefix reuse is the session's own: the engine keeps the key and value cache of
the previous conversation, and the next prompt keeps the longest shared prefix
(equal token ids and equal image rows) by truncation, recomputing at least the
last token. The host's checkpoint cache is not used (the runner declares no
prefix reuse and no restorable state; the host's reconcile after a cold start,
at position 0, is accepted, and any other position is refused).

## Prefix reuse

**What is reused.** `Session::Prefill` (src/muse_glimmer/session.cpp) keeps the
longest prefix the new prompt shares with the session's history, compared by
content: equal token ids and, for image rows, equal embedding rows (a hash of
the row). The engine is truncated to that prefix (`Engine::Truncate`) and only
the suffix is appended, in chunks of 1,024 rows. The last token is always
recomputed, so the logits exist. The history holds the prompt and every token
the engine computed for the answer, so the next turn of an agent (the same
system text, tool schemas and earlier turns, then the model's own answer, a tool
result and the next question) keeps all of it up to the first token that
differs. A turn 2 that replaces the model's answer by other text keeps the
prompt only. The key and value cache and, with the drafter, the drafter's
context rows stay on the device; nothing is copied.

**One session.** The cache is the engine's single history: one conversation
keeps its prefix, and a request from another conversation (a different prefix)
truncates it, so the first conversation pays a full prefill when it returns.
`--sessions 1` is therefore also what makes reuse work. The host does not know:
the runner declares `prefix_reuse = false`, reports every slot as empty
(position 0), accepts no snapshot and refuses all transfers, so the host's own
prompt cache never holds a Muse-Glimmer prefix. Several conversations sharing
prefixes would need the host to hold snapshots (see the issue text in the
muse-quant-2 reuse result).

**What the host sees.** The public runner interface has no field for rows
kept by the runner (`TextPrefillStep` holds `consumed_tokens`,
`decode_ready`, `checkpoint_ms`, `interrupted`; the usage block's
`cached_tokens` is filled from the host's own prompt cache). The runner
returns the whole prompt as consumed and logs one line per request on the
server's stderr:

    muse_glimmer: prefill prompt_tokens=6115 reused=5919 appended=196

`tools/agent_turn.py` reads these lines (from the server log it started, or
`--server-log`) and reports prompt tokens read, reused and appended next to
the host's `usage.prompt_tokens_details.cached_tokens` (0).

**Why exact mode gives identical results.** The exact route's arithmetic does
not depend on how rows are grouped: a row computed in a one-row decode append,
in a sixteen-row group or in a 64-row grouped launch has the same bits (gate
G-inv, `gpu.q4_tiny`; "GEMV bits same" and "grouped bits same",
`gpu.q4_kernels`), and the chunking of a prefill does not change them either.
Positions kept from an earlier turn, which were computed partly as decoded
single rows, are therefore bit-identical to the rows a fresh prefill of the
same prompt computes, and the first new token has the same logits. Tests of
the claim: `muse_glimmer.session_reuse` (CPU, tiny file, reference engine:
turn 2 after turn 1 against a fresh session, equal ids and bitwise equal
first-token logits, and equal ids with the reference drafter),
`muse_glimmer.gpu.q4_reuse` (device engine, tiny and real file, same
comparison; gate R-1) and `tools/agent_turn.py --fresh-compare` (served: a
restarted server given turn 2 directly must answer with the same text).

**Why the runner always uses exact prefill.** In 0.4.0 fast prefill failed
F-1 and was slower on the device ([QUALITY.md](QUALITY.md)). Large chunks
use BF16 products, so a kept prefix and a fresh prefill can use different
arithmetic for the same rows. The diagnostic probe still accepts
`--prefill fast`. The provider exposes only the exact route, and
`tools/agent_turn.py --fresh-compare` treats different answers as a failure.

## Limits

1. **Image input needs the vision package.** Image parts are routed to an
   image hook; without it a request with an image is refused with
   "Muse-Glimmer image input is not available in this build" and the model is
   not advertised as vision-capable.
2. **Tool calls need 1.5.** 1.5 serves them natively ([Tool calls](#tool-calls)).
   For 1.0 a request with `tools`, a tool message or an assistant tool call
   is refused.
3. **1.0 replies include channel markup.** The 1.5 provider supplies
   [separate delimiters](#template-and-reasoning-control) for chat requests.

Also (this provider): no speculative decoding, no YaRN, one session, whole-prompt prefill
(cancellation is checked between 1024-token chunks and between decode tokens).

## Receipts

`tools/serving_check.py` runs one non-stream request, one stream request, a
stop sequence, a context-limit error, a 1,925-token prompt and (with
`--image`) one image request against a loopback server and writes
`receipt.json` with Gufo's timings. It is a hardware-step tool. The measured
receipt is `docs/artifacts/serving-receipt.json`.

## Quantized models (`muse_glimmer_gguf`)

The HIP provider for `text_generation` (key `gguf:muse-glimmer`) serves
both 1.0 and 1.5. Choose a [model ID](../README.md#install) for your
release. For example, to install and serve Unsloth INT4 for 1.5, run

    gufo model install muse-glimmer-1.5-30b-ud-q4-k-xl
    gufo serve llm --model muse-glimmer-1.5-30b-ud-q4-k-xl --sessions 1

### Components and options

| Component | Option | Identification | Needed |
| --- | --- | --- | --- |
| Main GGUF | `--model` (installed ID, file or directory) | `general.architecture` is `muse-glimmer` | Yes |
| Drafter | `--muse-dflash <file>` | `general.architecture` is `dflash` for both DFlash (1.0) and DFlash-2 (1.5) | For drafting |
| Vision projector | `--muse-mmproj <file>` | `clip` with projector type `muse-glimmer` (1.0) or `muse-glimmer-1.5` (1.5) | For images |
| Tokenizer | `--muse-tokenizer <dir or tokenizer.json>` | `tokenizer.json` and `tokenizer_config.json` in the same directory | Yes |

Gufo resolves an installed ID to the main GGUF. For a local directory
with multiple targets, pass the target file to `--model`. An explicit
`--muse-tokenizer` overrides discovery. Otherwise the runner prefers a
complete pair beside the target, then checks the `tokenizer/` subdirectory
created by `gufo model install`.

Explicit companion paths take precedence. For [Unsloth 1.5](UNSLOTH.md#files)
the runner prefers the published companion names, checking `dflash/` first
for the Q8_0 drafter. Otherwise it checks GGUF headers beside the target.
If several files match a role, specify the file. The loader reads
`clip.vision.projector_type` or, if absent, `clip.projector_type`.
It checks the projector and loaded drafter against the model version.
Use the [lock file](../models.lock.json) to select the matching pair
within a version.

The GGUF training context is 131,072 positions for 1.0 and 1,048,576
for 1.5. Both default to 8,192 runtime positions and support up to
32,768. `--muse-ctx` overrides the host's `--context`.

Use `--muse-draft-max N` to set a limit from 0 to 15.

| Request | Draft length |
| --- | --- |
| `gufo serve llm --speculative off` | 0, even with a drafter and a positive draft limit |
| `--muse-draft-max N` | N (0 skips loading the drafter) |
| host `--speculative dflash2` (with or without `--dflash-model`) | the host's `max_draft_tokens` (the provider declares 4), clamped to 15 |
| nothing, drafter present | 4 |
| nothing, no drafter | drafting off, no error |
| N above 0 or the host's backend, no drafter | error naming `--muse-dflash` |

For both 1.0 and 1.5, use `--muse-draft-max 0` to disable drafting across
all commands. Gufo's server forwards an explicit `--speculative off` through
`TextSpeculativeConfig::off`. At [Gufo cf78175](https://github.com/gufo-org/gufo/blob/cf78175/src/cli/dispatch/src/draft.rs#L154-L161),
`prompt`, `chat` and `bench` collapse that flag to an empty backend, leaving
automatic drafting enabled when a drafter is present.
[Gufo #2191](https://github.com/gufo-org/gufo/pull/2191) forwards the
explicit choice. With drafting disabled the provider skips locating the
assistant, including any explicit path. It still validates draft limits,
the backend and the paths of the other components.

The runner rejects the host's `mtp` and `dspark` backends. For `dflash2`
it requires a minimum draft length of one. A block holds the anchor and
up to 15 proposals.

`--muse-draft-adaptive` is off by default. On 1.5 INT4, when both sets
of Q4_K groups pass the layout scan and narrow kernels are enabled, the
drafter uses [its confidence](DFLASH2.md#adaptive-verification) to choose
how much of each block the target should verify. On other paths, after a
round that accepted a proposals the next round drafts at most min(N, 2a + 3).
Both policies leave the target responsible for every published token.

### Host contract

Both releases use Gufo's `dflash2` backend name. The [manifest](../extension.json)
maps it to `--muse-dflash`. The [provider](../src/muse_glimmer/provider.cpp)
registers a default maximum of four proposals and a minimum of one.
With drafting enabled, the runner sets `multi_token_decode` so the scheduler
calls `DecodeStep`. The response reports proposals and acceptances in
`usage.draft_tokens` and `usage.draft_tokens_accepted`.

### Speculative step

`gguf/spec_decoder.*` (HIP-free, tested on a scripted engine). One token is
always pending: selected and published, its row not yet in the engine. A step
appends `[pending, d1..dn]` in one engine call (`Session::AppendBlock`, which
asks the engine for every row's logits through `Engine::AllLogits`), then draws
one sample per row with the host sampler: the sample is published, and it is
accepted draft `i+1` while it equals it. At the first mismatch the sample
becomes the new pending token and the engine is truncated to the rows through
the last accepted draft (`Session::TruncateTo`). Every published token is one
sampler draw on exactly the logits an undrafted loop would use, so with equal
logits the output, and the sampler's random stream, equal the undrafted
loop's (tested greedy and seeded, for an always-right, always-wrong, partly
right and random drafter, every step budget, stop ids inside a block and the
context limit). A step never drafts past the context or the budget
(`n + 1 <= max_tokens`). The sampler the host passes is not modified except
for its random stream (`CopyDrawStateFrom`).

The drafter's context follows the engine through a `RowObserver` on the
session: it receives the tap rows (layers 1, 13, 25, 37, 49) of every prefill
chunk and every block, and every truncation. Without a drafter nothing of this
is active and the released decode path is unchanged. Since package M4 the
observer is `gguf/drafter_source.*` (moved out of `runner_seams.cpp`): an
append of up to 16 rows is held until the next `Propose` and a truncation
trims it, so the drafter computes the K/V of kept positions only (0.3.0
computed every verify row and then dropped the rejected ones).

One drafted round is exactly one target pass: the verify block's append, whose
rows also give the logits after the last accepted draft; `LastLogits` is read
only after a prefill or `Consume`. The CPU test checks it per step (at most
one engine append per step, exactly one when a round drafted).
`SpecDecoder::SetProfile` opens and closes a `RoundProfile`
(`gguf/round_profile.hpp`) around every drafted round for the tests and the
bench; the provider never sets one.

### Seams to the device packages

`gguf/runner_seams.cpp` is the only file that touches the engine and drafter
packages. It calls `OpenGgufFiles(path)` and `CreateGgufEngine(files, context,
&error)` (`gguf/gguf_engine.hpp`), and `DflashFiles::Open(path, &error)`, a
check of the drafter's tap layers against 1, 13, 25, 37, 49, and
`CreateHipDrafter(files, context, &error)` (`draft/drafter.hpp`), and wraps the
drafter in `gguf::DrafterSource` (`gguf/drafter_source.hpp`). At
integration the `__has_include` stand-ins were removed: both blocks are
compiled in the HIP provider. The served loop relies on `Engine::AllLogits()`
returning every row of the last append (up to 64 rows), which `GgufEngine`
supports. Image input: `CreateGgufRunner` passes the discovered projector to
`CreateGgufImageHook(path, &error)` (`vision/gguf_hook.hpp`); without the file
(or with `MUSE_GLIMMER_GGUF_IMAGE_INPUT` OFF) the runner is text-only and the
refusal names the reason.

### Template and reasoning control

MiniJinja renders the chat template embedded in the main GGUF
(`tokenizer.chat_template`). The tokenizer component supplies the vocabulary.
The GGUF supplies the BOS and stop IDs (`bos_token_id`, `eos_token_id`,
`eot_token_id`). Both the BF16 and GGUF providers use this effort mapping.

| Request | 1.5 `reasoning_effort` | 1.0 `reasoning_strength` |
| --- | --- | --- |
| Default | xhigh | high |
| Thinking off, minimal or low | low | low |
| Medium | medium | medium |
| High | high | high |
| Xhigh or max | xhigh | high |

For 1.5, the [template fixtures](../tests/fixtures/chat_goldens_15.json)
render strengths 8, 32, 256 and 512 respectively for low through xhigh.
These are prompt values. They do not set a generation token limit.
The [1.0 GGUF template](MODEL-CONTRACTS.md#gguf-chat-template-release-030-written-by-package-q5)
is an older revision. It omits system-prompt effort normalization and
the `response_format` sentence. The other 20 chat fixtures match.

Gufo's unpatched [prompt and chat runner](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/src/cli/runner_cli.cpp#L159-L173)
forwards the thinking switch alone. `--think off` selects low effort,
which can still produce reasoning. A requested `--reasoning-effort`
leaves the template at its default. To choose another effort, send
`reasoning_effort` in a chat completion request or use a
[host with #2190](BUILD15.md). That patch also forwards
`--preserve-thinking`. Raw prompts bypass the template.

For 1.5 chat completions, the assistant initially addresses either itself
or the user. The [recipient parser](../src/muse_glimmer/recipient.hpp)
waits for that first header, including when it spans several tokens.
A direct answer starts after the user header. For a self-addressed message,
Gufo's streaming and buffered parsers split off the reasoning at the
self-to-user transition. The token sequence and sampling decisions stay
unchanged. A generation cut short during reasoning can have an empty
answer. Terminal output and raw prompts can include control text.

The two headers start with the same token, so the host cannot use that
token to enforce an isolated reasoning budget. A 1.5 request specifying
a reasoning token budget returns an error. Use `reasoning_effort` plus
a limit on the whole completion. For 1.0 the channel framing remains in
the reply.

### Limits of this provider

Still images require the matching projector and an image-enabled build.
See the [serving tests](STATUS.md#serving-regressions) for 1.5. The runner
serves one session. It keeps matching prompt rows and drops any pending
speculative token at the start of a new request. Native tool calls are
served ([Tool calls](#tool-calls)); the earlier speed tests put schemas in
ordinary prompt text.

### Tool calls

The 1.5 template declares OpenAI function tools in the system message and
writes each call as its own assistant message, addressed to the function:

    <|start|>assistant to=NAME<|message|><atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eot|>

A tool result is `<|start|>tool NAME<|message|><tool_output name="NAME">`.
The runner passes `tools`, assistant `tool_calls` (arguments as a mapping:
strings as text, other values as JSON) and tool messages (`tool_call_id` or
`name`) to the template unchanged.

The provider registers the tool dialect `muse-glimmer-atem`
([tool_dialect.cpp](../src/muse_glimmer/tool_dialect.cpp)). Its grammar is
the block above, from `<atem:function_calls>` on; parameters are tagged
without a type, so a declared string is raw text and other types are JSON.
The block's call header ends constrained reasoning. Its scanner
([atem.cpp](../src/muse_glimmer/atem.cpp)) reads the blocks back. Gufo
0.43's scanner contract has no schema, so the runner records which
declared parameters admit a string when it renders the request. An
undeclared parameter is JSON when its text is a JSON value other than a
string.

The recipient filter ([recipient.hpp](../src/muse_glimmer/recipient.hpp))
rewrites every message header of the turn for the host's parsers. A header
to a function is dropped, so reasoning ends at the call block and the
block starts the content. Commentary joins the reasoning. `to=user` still
closes it. The token sequence and sampling are unchanged.

Limits: a constrained turn makes one call. The grammar cannot spell the
recipient header between parallel calls, so after a call only the end of
the turn (or another invoke in the same block) is admitted. Clients that
loop over tool results are unaffected. Commentary before a call is returned
as reasoning, not content.

The [loopback benchmark](../tools/bench_decode.py) uses the completion
count and Gufo’s decode interval, and records the first streamed output
and first answer separately. The [Strix Halo report](STRIX-HALO.md)
includes the draft counters and measurement boundaries.
