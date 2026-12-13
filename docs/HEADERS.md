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
`decision.hpp` and `options.hpp`. Only `experimental/weight_upload.hpp` is
outside the promise; `tools/dev/check.sh lint` refuses any other.
