#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline synthetic contracts for convert_int4.py. Requires only NumPy."""
import hashlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_int4 as pack  # noqa: E402


class NativeInt4(unittest.TestCase):
    def test_fractional_offsets(self):
        # Independent scalar reference, including GGML's split six-bit fields.
        scale = np.array([0.02697754, 0.02160645, 0.02523804, 0.01], dtype="<f2")
        offset = np.array([-7.1328125, -7.80859375, -6.02734375, -7.0], dtype="<f2")
        packed = np.arange(512, dtype="i4").astype("u1")
        for draft in (False, True):
            rows = pack.q4_k(packed, scale, offset, draft)
            self.assertEqual(rows.shape, (4, 144))
            for i, block in enumerate(rows):
                d, dmin = struct.unpack("<ee", block[:4])
                self.assertEqual(d, scale[i])
                minimum = -float(offset[i]) * d

                def error(m):
                    candidate, = struct.unpack("<e", struct.pack("<e", minimum / m))
                    return abs(candidate * m - minimum)

                expected = 1 if draft else min(range(1, 64), key=error)
                self.assertEqual(abs(dmin * expected - minimum), error(expected))
                for j in range(4):
                    self.assertEqual(block[4+j], 1)
                    self.assertEqual(block[8+j] & 63, expected)
                    self.assertEqual(block[12+j] & 15, 1)
                    self.assertEqual((block[12+j] >> 4) + ((block[8+j] >> 6) << 4), expected)
                for col in range(256):
                    src = int(packed[128*i+col//2]) >> (4*(col % 2))
                    dest = int(block[16+32*(col//64)+col % 32]) >> (4*((col//32) % 2))
                    self.assertEqual(src & 15, dest & 15)

    def test_rotary_pairs(self):
        x = np.arange(16).reshape(8, 2)
        np.testing.assert_array_equal(pack.interleave(x, 4), x[[0, 2, 1, 3, 4, 6, 5, 7]])

    def test_bf16_ties(self):
        x = np.array([1/256, 3/256, -1.5], dtype="<f4")
        np.testing.assert_array_equal(pack.target_norm(x), [1, 1+2/128, -0.5])

    def test_only_block_norms_are_zero_centered(self):
        names = ["blk.0.attn_norm.weight", "output_norm.weight"]
        x = np.array([0xc015, 0x3f80], dtype="<u2")
        tensors = {pack.source("target", name): x for name in names}
        block, final = [next(pack.blocks(tensors, "target", name, (2,), 0)) for name in names]
        np.testing.assert_array_equal(block, [-1.328125, 2.0])
        np.testing.assert_array_equal(final, [-2.328125, 1.0])

    def test_vision_formats(self):
        tensors = {"w_scale": np.array([[0.125]], dtype="<f2"),
                   "w_min": np.array([[-0.5]], dtype="<f2"),
                   "w_packed": np.arange(16, dtype="u1"),
                   "w": np.arange(-16, 16, dtype="i1")}
        q4 = pack.vision_blocks(tensors, "w", 3, False)
        self.assertEqual(q4.tobytes(), struct.pack("<ee", 0.125, -0.5)
                         + bytes(v for j in range(8) for v in (j + 16*(j+8), 0)))
        q8 = pack.vision_blocks(tensors, "w", 8, False)
        self.assertEqual(q8.tobytes(), struct.pack("<e", 0.125) + tensors["w"].tobytes())

    def test_reject_untrusted_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / pack.FILES["draft"][0]).write_bytes(b"GGUF")
            with self.assertRaisesRegex(ValueError, "unexpected GGUF header"):
                pack.get_header("draft", Path(tmp))

    def test_publish_checks_full_digest(self):
        # Exercise the actual table parser, output stream and no-overwrite
        # publication, with one synthetic BF16 tensor and a test manifest.
        name = b"selector_hidden.weight"
        header = (struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
                  + struct.pack("<IQQIQ", 2, 2, 1, 30, 0))
        data = np.array([[0x3f80, 0x4000]], dtype="<u2")
        tensors = {"candidate_selector.hidden_projection.weight": data}
        expected = header + data.tobytes()
        entry = ("test.gguf", len(header), hashlib.sha256(header).hexdigest(),
                 hashlib.sha256(expected).hexdigest())
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.dict(pack.FILES, draft=entry),
              mock.patch.object(pack, "load", return_value=tensors),
              mock.patch.object(sys, "stdout", io.StringIO())):
            headers = Path(tmp) / "headers"
            headers.mkdir()
            (headers / entry[0]).write_bytes(header)
            args = ["convert_int4.py", "draft", ".", "--headers", str(headers), "--output", tmp]
            with mock.patch.object(sys, "argv", args):
                data[0, 0] = 0
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    pack.main()
                self.assertEqual(list(Path(tmp).iterdir()), [headers])
                data[0, 0] = 0x3f80
                pack.main()
                with mock.patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                    pack.main()
            self.assertEqual((Path(tmp) / entry[0]).read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
