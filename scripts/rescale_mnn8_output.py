#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Rescale the linear output layer tensors (d2w, d2b, d3w, psqt_skip) of an MNN8 .bin file."""
import argparse
import os
import struct
import numpy as np

PHASE_BUCKETS = 8
NUM_BUCKETS = 4


def rescale_mnn8(src_path: str, dst_path: str, factor: float) -> None:
    with open(src_path, "rb") as f:
        magic = f.read(4)
        if magic != b"MNN8":
            raise ValueError(f"Expected MNN8 magic, got {magic!r}")
        k, m = struct.unpack("II", f.read(8))
        f_bias = np.frombuffer(f.read(4 * k), dtype=np.float32).copy()
        f_weights = np.frombuffer(f.read(4 * NUM_BUCKETS * 768 * k), dtype=np.float32).copy()
        d1_w = np.frombuffer(f.read(4 * PHASE_BUCKETS * m * 2 * k), dtype=np.float32).copy()
        d1_b = np.frombuffer(f.read(4 * PHASE_BUCKETS * m), dtype=np.float32).copy()
        d2_w = np.frombuffer(f.read(4 * PHASE_BUCKETS * m), dtype=np.float32).copy() * factor
        d2_b = np.frombuffer(f.read(4 * PHASE_BUCKETS), dtype=np.float32).copy() * factor
        h2_w = np.frombuffer(f.read(4 * PHASE_BUCKETS * m * m), dtype=np.float32).copy()
        h2_b = np.frombuffer(f.read(4 * PHASE_BUCKETS * m), dtype=np.float32).copy()
        d3_w = np.frombuffer(f.read(4 * PHASE_BUCKETS * m), dtype=np.float32).copy() * factor
        psqt_w = np.frombuffer(f.read(4 * PHASE_BUCKETS * 2 * k), dtype=np.float32).copy() * factor
        rem = f.read()
        if rem:
            raise ValueError(f"Unexpected trailing bytes: {len(rem)}")

    with open(dst_path, "wb") as f:
        f.write(b"MNN8")
        f.write(struct.pack("II", k, m))
        f.write(f_bias.astype(np.float32).tobytes())
        f.write(f_weights.astype(np.float32).tobytes())
        f.write(d1_w.astype(np.float32).tobytes())
        f.write(d1_b.astype(np.float32).tobytes())
        f.write(d2_w.astype(np.float32).tobytes())
        f.write(d2_b.astype(np.float32).tobytes())
        f.write(h2_w.astype(np.float32).tobytes())
        f.write(h2_b.astype(np.float32).tobytes())
        f.write(d3_w.astype(np.float32).tobytes())
        f.write(psqt_w.astype(np.float32).tobytes())

    print(
        f"Rescaled {src_path} -> {dst_path} ({os.path.getsize(dst_path) / 1024:.1f} KB) by factor={factor:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="models/mahix_nnue_scratch_gen4.bin")
    parser.add_argument("--dst", default="models/mahix_nnue_scratch_gen4_scale062.bin")
    parser.add_argument("--factor", type=float, default=173.71779276 / 280.0)
    args = parser.parse_args()
    rescale_mnn8(args.src, args.dst, args.factor)


if __name__ == "__main__":
    main()
