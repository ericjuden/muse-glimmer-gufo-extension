# Building Muse Glimmer 1.5 on Strix Halo

## Install a module for an existing Gufo

Extension 0.5.0 supports Linux Gufo APIs 0.3.111 through 0.3.117.
Use the [SDK for the exact host build](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/docs/extensions.md#what-a-module-build-needs),
matching C, C++ and HIP compilers, hipBLAS, hipBLASLt, CMake 3.27+,
Ninja, Rust 1.88+ and Cargo. Set `GUFO_SDK_DIR` if Gufo cannot find its SDK.
From the extension checkout, prepare the tokenizer crates first. Use the
same Cargo home for both commands.

```sh
cargo fetch --locked --manifest-path src/muse_glimmer/tokenizer-rs/Cargo.toml
gufo extension install .
```

The [install instructions](../README.md#install) cover downloading weights separately.
We tested this route on Gufo [d91c00a](https://github.com/gufo-org/gufo/tree/d91c00ae729c62c8a00d3efc0d1f4a5663368c9b).

Gufo [v0.43.0](https://github.com/gufo-org/gufo/releases/tag/v0.43.0) provides API 0.3.111.
For both CLI fixes and the benchmark improvement, build Gufo at
[`e9410e0c`](https://github.com/gufo-org/gufo/commit/e9410e0c75839786e7c9e194cc5f345b473b94ec).
In the commands below, replace the fetch, checkout and cherry-pick steps with
`git checkout --detach e9410e0c75839786e7c9e194cc5f345b473b94ec`.

## Reproduce the original benchmark build

The [Strix Halo runs](STRIX-HALO.md) used Gufo API 0.3.117 with two
changes in Gufo itself. [#2190](https://github.com/gufo-org/gufo/pull/2190)
forwards reasoning options in templated prompt and chat requests.
[#2191](https://github.com/gufo-org/gufo/pull/2191) preserves explicit
`--speculative off` in prompt, chat and bench. Installing an extension
alone leaves the host CLI unchanged. On unpatched hosts use
`--muse-draft-max 0` for the GGUF control.

Start in this extension checkout with Bash, Git and Nix with flakes enabled
on Linux. Gufo's [checked derivation](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/.devops/nix/package.nix)
supplies the [source build dependencies](https://github.com/gufo-org/gufo/blob/cf7817596813de7c2e56d99425ed2d23a176a3ed/docs/install/source.md),
including GCC 16.2, ROCm 10.1 and Rust for the host (1.89+).
The following uses a fresh checkout in place of the cached development
environment used for the runs. The reasoning patch includes three commits and the speculative decoding patch includes two.
The last commit below adds an optional [benchmark setup improvement](https://github.com/gufo-org/gufo/pull/2195).
It avoids unnecessary tokenization when constructing long synthetic
prompts for `gufo bench`. It has no effect on generation. Omit the
last commit if you only need the two CLI fixes.

```bash
set -e
export EXT="$PWD"
work=$(mktemp -d)
export B="$work/build"
git clone --filter=blob:none --no-checkout https://github.com/gufo-org/gufo.git "$work/gufo"
cd "$work/gufo"
git fetch origin refs/pull/2190/head refs/pull/2191/head refs/pull/2195/head
git checkout --detach cf7817596813de7c2e56d99425ed2d23a176a3ed
git cherry-pick --no-commit \
  3d0e8afcac6e45aacfcd3dd7963c5b0526cf7f34 \
  48352155c364cbdf79b15717eeb865777cda04b5 \
  e08e9f4a04e8aaa7988281a26fa1fd59919d59a3 \
  fe67b2e60f89461fca2464b04cb0ae0d55ee5aca \
  54cce91b189524eb00efadb4d8f9a3e2277e15be \
  00f087caeb7a4871f730c586869954ac418155c9
nix develop .#checked
```

In that shell, use the checked profile's space-separated CMake flags.
Fetch both Cargo lockfiles' dependencies before configuring. The tokenizer
build runs with `--frozen`.

```bash
set -e
export CARGO_HOME="$B/cargo-home"
cargo fetch --locked
cargo fetch --locked --manifest-path "$EXT/src/muse_glimmer/tokenizer-rs/Cargo.toml"
cmake -S . -B "$B" ${cmakeFlags:?} \
  "-DCMAKE_HIP_STANDARD_LIBRARIES=-lstdc++ -lm" \
  "-DGUFO_SDK_INSTALL_DIR=$B/outputs/sdk/lib/gufo/sdk" \
  "-DGUFO_EXTENSION_DIRS=$EXT" -DGUFO_EXTENSIONS_FROM_LOCK=OFF \
  -DBUILD_TESTING=ON -DGUFO_BUILD_TOOLS=OFF -DENGINE_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DMUSE_GLIMMER_GPU_VISION_ENGINE=ON \
  -DMUSE_GLIMMER_IMAGE_INPUT=ON -DMUSE_GLIMMER_GGUF_IMAGE_INPUT=ON
cmake --build "$B" --parallel 5 --target gufo \
  text_cli_dispatch_test bench_cli_test prompt_cli_test \
  muse_glimmer_gguf_session_test muse_glimmer_dflash_files_test \
  muse_glimmer_dflash_plan_test muse_glimmer_gpu_dflash_tiny_test \
  muse_glimmer_gpu_dflash_test muse_glimmer_mmproj_map_test \
  muse_glimmer_gpu_q4_kernels_test muse_glimmer_q4_probe
export GUFO_EXTENSIONS_DIR="$B/empty-extensions"
mkdir -p "$GUFO_EXTENSIONS_DIR"
ctest --test-dir "$B" --output-on-failure \
  -R '^(cli_parity_test|prompt_cli_test|bench_cli_test|text_cli_dispatch_(prompt|chat|bench)|muse_glimmer\.gguf_session)$'
export PATH="$B:$B/extensions/build/muse_glimmer/build:$PATH"
cd "$EXT"
```

The six CLI checks and the GGUF session test need no weights. Run them
after linking completes. This build already includes the extension.
Use `"$B/gufo"` for [model installation](../README.md#install) and the
[DFlash-2 instructions](DFLASH2.md) for the real-model benchmark.
