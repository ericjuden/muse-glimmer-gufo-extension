# Gufo headers outside the promised API

The extension includes Gufo only through `<gufo/ext/...>`. The `api_version`
in `extension.json` is a floor; the promise is source compatibility within the
0.3 minor, so the module is rebuilt for each Gufo. The headers below are
outside that promise and may change without notice. `tools/dev/check.sh lint`
refuses any experimental include not listed in its allow-list. That list and
this table change together.

| Header | Used for | Sources | Since |
| --- | --- | --- | --- |
| `<gufo/ext/experimental/weight_upload.hpp>` | `gufo::hip::WeightUpload`: bounded 16 MiB `pread`s into pinned staging buffers, then asynchronous copies to the device. No shard is mapped. | `src/muse_glimmer/hip/device_model.hip` | P4 |
| `<gufo/ext/experimental/weight_upload.hpp>` | The same, for the GGUF engine: one descriptor-only region for the single `.gguf`, each tensor copied as stored at its absolute offset. | `src/muse_glimmer/gguf/hip/gguf_device_model.hip` | 0.3.0 (Q2) |
| `<gufo/ext/experimental/weight_upload.hpp>` | The same, for the DFlash drafter: the regions of the drafter file's `GgufReader`, each tensor copied as stored with `CopyMapped` (the pointer is resolved to an offset; the mapped pages are not read). The reader closes when the load returns. | `src/muse_glimmer/draft/hip/hip_drafter.hip` | 0.3.0 (Q7) |

No promised equivalent exists in Gufo 0.39.0-0.41.0. The same header and
class are used by mecattaf/hy-memory-gufo-extension (8f420cae,
`src/hymemory/text_internal.hpp`). If it disappears, replace it with a plain
`pread` loop into a pinned host buffer, followed by `hipMemcpyAsync`. Keep
the reads bounded, keep the shards unmapped, and keep allocating everything
before the first read.

Public headers used (all under `<gufo/ext/...>`): `text.hpp`, `sampling.hpp`,
`gguf_reader.hpp` (0.3.0: `GgufReader::OpenFile` and the metadata and tensor
lookups, for the probe and component discovery; headers only are read, no
tensor data),
`registry.hpp`, `host_budget.hpp`, `component_cache_resources.hpp`,
`crypto.hpp`, `json.hpp`, `safetensors.hpp`, `image.hpp` (image decoding),
`platform/mapped_file.hpp` (`OpenReadFile`, `FileSizeBytes`, `CloseFile`;
descriptors only, the file is not mapped) and the SDK-generated
`generated/muse_glimmer_constants.hpp`. Release 0.2.0 (the lens) adds
`decision.hpp` and `options.hpp`. Release 0.3.0 (the GGUF engine) adds
`gguf_reader.hpp` (`gufo::core::GgufReader`: the header, metadata and tensor
table of the `.gguf`; the reader is destroyed after validation, so no mapping
outlives the load). The Gufo kernels the GGUF engine runs are vendored
(`third_party/gufo-qwen-kernels/`), not included: the family headers are not
part of `<gufo/ext/...>`. Only `experimental/weight_upload.hpp` is
outside the promise; `tools/dev/check.sh lint` refuses any other.

Release 0.3.0 adds no header outside the promise: `experimental/weight_upload.hpp`
is used by the engine and the drafter as listed in the table above, and the
Gufo kernels are vendored. The integrated tree's header list was checked by
`tools/dev/check.sh lint` (its allow-list and this table agree).
