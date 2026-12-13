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

Public headers used: `<gufo/ext/platform/mapped_file.hpp>` (`OpenReadFile`,
`FileSizeBytes`, `CloseFile`; descriptors only, the file is not mapped),
`<gufo/ext/safetensors.hpp>`, `<gufo/ext/json.hpp>`.
