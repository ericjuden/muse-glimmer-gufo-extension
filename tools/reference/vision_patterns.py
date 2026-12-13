# Deterministic test images shared by the golden generators and, in C++, by
# tests/vision/image_support.hpp (Pattern). Own work (MIT). Integer arithmetic
# only, so both languages produce the same bytes.
import numpy as np


def pattern(height: int, width: int, salt: int) -> np.ndarray:
    """uint8 [height][width][3] with edges, stripes, a lattice and gradients."""
    y = np.arange(height, dtype=np.int64)[:, None, None]
    x = np.arange(width, dtype=np.int64)[None, :, None]
    c = np.arange(3, dtype=np.int64)[None, None, :]
    v = (x * 3 + y * 5 + c * 85 + salt * 17
         + ((x // 7) ^ (y // 11)) * 29
         + ((x * x + 3 * y * y + 7 * c + salt) % 23) * 4) % 256
    flip = ((x // 64) + (y // 48) + salt) % 2 == 1
    v = np.where(flip, 255 - v, v)
    return v.astype(np.uint8)


def noise(height: int, width: int, seed: int) -> np.ndarray:
    """uint8 [height][width][3] from a 32-bit LCG (no numpy RNG dependency)."""
    count = height * width * 3
    out = np.empty(count, dtype=np.uint8)
    state = seed & 0xFFFFFFFF
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = state >> 24
    return out.reshape(height, width, 3)
