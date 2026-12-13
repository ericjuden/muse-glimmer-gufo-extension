# Fixture provenance

Source: `https://huggingface.co/meta-models/Muse-Glimmer-30B/resolve/1297fd7dfeac4598948a5d15886968435c81c2b7/<file>`
(`meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`),
fetched 2026-12-13, committed unmodified.

| Fixture | SHA-256 |
| --- | --- |
| `config.json` | `5a9df2d8a385b3d361ab6ae68d73586f4e775033933bd0cd863fb7f3820e6a14` |
| `generation_config.json` | `1fa51889b1f8d3659802dedaa27e005b81e5c58483f13ecf13f2d97306bc6e35` |
| `processor_config.json` | `97e2a486dd9866b81f40cf4b8bc0c9ced9a7cd8a5bc65aa4cc2f4de0712dae77` |
| `model.safetensors.index.json` | `7d817b4dccb1b123fc6c1939356c65cee3a0ad462a5b821ac88280990a27d1ba` |
| `shard-headers/model-00001-of-00002.header.json` | `87f22c9544db6c223f407654f13c96fc6bef0b399136be3c1ecdba03b682d375` |
| `shard-headers/model-00002-of-00002.header.json` | `669dfd5b997dc1d709f462347731a5fca53d946a1d2b76c2e826d00f339e9b9d` |

The `shard-headers/*.header.json` files are the raw safetensors JSON header
bytes of each shard (the bytes after the 8-byte little-endian length prefix),
read with HTTP range requests (`Range: bytes=8-<8+length-1>`, length from the
first 8 bytes): shard 1 header 170,160 bytes of a 49,950,112,952-byte file,
shard 2 header 11,720 bytes of a 9,603,322,320-byte file. The weight-map test
parses them against the real file sizes, so tiling and shapes are checked
without the weights.

The four JSON files equal the hashes pinned in `models.lock.json`.

## Vision goldens (`vision/`, package P6)

Generated, not downloaded: `tools/reference/make_image_goldens.py` (own work,
MIT) run on the compute host, CPU only, with the environment of
`tools/reference/env-vision.nix` (Python 3.13.16, torch 2.14.1, torchvision
0.29.1, Pillow 12.3.0, transformers 5.17.0, numpy 2.5.3; torch CPU capability
AVX512). Inputs are made by `tools/reference/vision_patterns.py` (integer
pattern and LCG noise; no downloaded image). For each case the script runs the
real `MuseGlimmerImageProcessor` (from `processor_config.json` above) and
asserts that its own decomposition (smart_resize, torch uint8 antialiased
Lanczos resize, rescale/normalise, patchify) reproduces the processor's
`pixel_values` exactly before writing anything.

- `image_goldens.json`: per case the target size, grid, image tokens, SHA-256
  of the resized RGB8 image and of `pixel_values` (FP32 little-endian), and
  how far Pillow's LANCZOS would be from the processor's resize.
- `*.png` (inputs) and `resized_*.png` (the processor's resized image, stored
  when under 400 KB) are lossless PNG written by Pillow.
- `pixel_values_gray_45x45.safetensors`: the full `pixel_values` of the
  smallest case.
- `smart_resize.txt`: `smart_resize(h, w, 28, 4096)` for every h, w in 1..64,
  2,500 random sizes and edge cases.
- `resize_sweep.txt`: SHA-256 of the torch uint8 Lanczos resize of LCG noise
  for 60 shapes (including 1-pixel sides and upscales).

| Fixture | SHA-256 |
| --- | --- |
| `vision/gray_45x45.png` | `860c07611488d46b6d1f030b334cdd152178e53a64a9861f775ca4e6f6cb9e73` |
| `vision/image_goldens.json` | `9b68a8eb481880f397723acf05a62b70427142f0598f7b55365475e259b0b7a3` |
| `vision/noise_37x50.png` | `9d1c2b05cc77ef6eb88052b1c6c57177ff6b6c7a78039a954d8125eced667f23` |
| `vision/odd_211x333.png` | `d437c370445833659ea1d7cd145a108649b03f32e07b518521274f5588bfab2d` |
| `vision/pixel_values_gray_45x45.safetensors` | `0120ebbfe6587f697874ae1f8c7c4b1f15839ed9d7a572adf54b6b7ae69df48f` |
| `vision/resized_gray_45x45.png` | `8a9a484bdcf30b674076b91a4a8dfd397127f11f1a97a6c9931981e9e21bb7d3` |
| `vision/resized_noise_37x50.png` | `1d202f674183da5eeddaec373141cc5cbc836ae39668c8d4fc3b9da6d068539f` |
| `vision/resized_odd_211x333.png` | `78a9c54ef3967243a0b75039facc4b4d1b2d042df80219356fff68064fca32a0` |
| `vision/resized_rgba_64x96.png` | `e07620568f90035b499779c99408db4d3e2b3f018b78ab8ad8f811f85f01a9e8` |
| `vision/resized_square_448.png` | `701dc0e26441bea71ea2533b37a65ac5d2c0aa124508c004e6fdf05345ea3ece` |
| `vision/resized_wide_90x700.png` | `4221ceee5faba143e76ef10a9bfc5b742d6eab6d648adee07df5a1a4e10dac60` |
| `vision/resize_sweep.txt` | `922c39e157f6f097a8e11292f4a0d0d9ca3222312848bd6895d6c288e730c056` |
| `vision/rgba_64x96.png` | `760bba18c6f250d4c91b58d44f8c74ab6c71aeacbac1694b9c6dc03ade64581b` |
| `vision/smart_resize.txt` | `b1d128f3430c909af92aec000783767a913e93da12afd28a43150fad8607c3bd` |
