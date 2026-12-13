# Gufo headers used

Only public `<gufo/ext/...>` headers. No experimental header (`gufo/ext/
experimental/`) is used by the runner, session or provider.

| Header | Used for |
| --- | --- |
| `gufo/ext/registry.hpp`, `text.hpp` | provider registration, `TextModelRunner` |
| `gufo/ext/sampling.hpp` | the host sampler (`SamplerState`, `CollectLogprobs`) |
| `gufo/ext/component_cache_resources.hpp` | cache backing (`CreateHipComponentCacheResources`) |
| `gufo/ext/host_budget.hpp` | `HostSnapshotCeilingBytes` for the cache hooks |
| `gufo/ext/json.hpp`, `crypto.hpp` | configuration and file identity (package P1) |

`state_capacity_bytes` of the resource claim is left unset: the only way to
query free device memory is the experimental `admission_query.hpp`, which this
extension does not use.
