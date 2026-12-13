#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The synthetic test image of the reference prompts: a deterministic pattern.

pattern_v1(size) returns an RGB uint8 array [size, size, 3]. No downloaded
image is involved. `--write PATH` saves it as PNG (tests/fixtures/reference/
synthetic-448.png is the committed copy) and prints the SHA-256 of the raw RGB
bytes, which capture.json also records.

Pattern: red rises left to right, green rises top to bottom, blue is a 32 pixel
checkerboard; a white disc of radius size/4 sits in the middle and a black
diagonal line (3 pixels wide) runs from the top left to the bottom right.
"""
import argparse
import hashlib

import numpy as np


def pattern_v1(size: int = 448) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    red = (xs * 255 // (size - 1)).astype(np.uint8)
    green = (ys * 255 // (size - 1)).astype(np.uint8)
    blue = np.where(((xs // 32) + (ys // 32)) % 2 == 0, 40, 215).astype(np.uint8)
    image = np.stack([red, green, blue], axis=-1)
    centre = (size - 1) / 2.0
    disc = (xs - centre) ** 2 + (ys - centre) ** 2 <= (size / 4.0) ** 2
    image[disc] = 255
    line = np.abs(xs - ys) <= 1
    image[line & ~disc] = 0
    return image


def rgb_sha256(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def write_png(path: str, image: np.ndarray) -> None:
    """Minimal RGB8 PNG writer (zlib + struct), so no imaging library is needed."""
    import struct
    import zlib
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    with open(path, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--write")
    args = parser.parse_args()
    image = pattern_v1(args.size)
    if args.write:
        write_png(args.write, image)
    print(rgb_sha256(image))


if __name__ == "__main__":
    main()
