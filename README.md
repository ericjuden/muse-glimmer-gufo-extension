# muse_glimmer

Gufo extension for Meta's Muse-Glimmer-30B (original BF16 safetensors, GPU
only, gfx1151). Work in progress: this revision holds the manifest, the
configuration and weight-map contract, the engine interface and the HIP text
engine (written and compiled; not yet run on a device). See
[docs/STATUS.md](docs/STATUS.md) and [docs/HARDWARE.md](docs/HARDWARE.md).

- No CPU provider is shipped; CPU code in this repository is for tests and
  references.
- Model files are read in place from the pinned revision
  (`models.lock.json`); no derived weight file is written.
- Licence: MIT for this code, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Development

    tools/dev/check.sh lint

The transformers reference capture, the tokenizer goldens and the parity
scoring script are described in [docs/REFERENCE.md](docs/REFERENCE.md).
