#!/usr/bin/env python3
"""
Converter & synthetic benchmark model generator for the .p10a 16 KB-aligned format.
Usage:
  python3 tools/convert_gguf_to_p10a.py --dummy-3b --dtype q4_0 -o dummy_3b_q4.p10a
  python3 tools/convert_gguf_to_p10a.py --dummy-3b --dtype q2_lut -o dummy_3b_q2.p10a
"""

import argparse
import os
import struct
import sys

P10A_MAGIC = 0x41303150  # "P10A"
P10A_VERSION = 1
PAGE_ALIGN = 16384

DTYPE_MAP = {
    "fp32": 0,
    "fp16": 1,
    "q4_0": 2,
    "q2_lut": 3,
    "int8": 4,
}


def fnv1a_64(s: str) -> int:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def align_up(val: int, align: int = PAGE_ALIGN) -> int:
    return (val + align - 1) & ~(align - 1)


def tensor_nbytes(shape: tuple, dtype_id: int) -> int:
    elems = 1
    for d in shape:
        elems *= d
    if dtype_id == 0:  # FP32
        return elems * 4
    if dtype_id == 1:  # FP16
        return elems * 2
    if dtype_id == 2:  # Q4_0 (18 bytes per 32 weights)
        assert elems % 32 == 0
        return (elems // 32) * 18
    if dtype_id == 3:  # Q2_LUT (10 bytes per 32 weights)
        assert elems % 32 == 0
        return (elems // 32) * 10
    if dtype_id == 4:  # INT8
        return elems
    raise ValueError(f"Unsupported dtype: {dtype_id}")


def generate_dummy_model(out_path: str, dtype_name: str, layers: int = 28):
    """Generates a structurally valid 16 KB-aligned .p10a model (Llama-3.2-3B geometry)
    so the agent can benchmark full forward passes before downloading real weights."""
    w_dtype = DTYPE_MAP[dtype_name]
    cfg = {
        "vocab_size": 128256,
        "hidden_size": 3072,
        "intermediate_size": 8192,
        "num_layers": layers,
        "num_q_heads": 24,
        "num_kv_heads": 8,
        "head_dim": 128,
        "max_seq_len": 4096,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "weight_dtype": w_dtype,
    }

    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    q_dim = cfg["num_q_heads"] * cfg["head_dim"]
    kv_dim = cfg["num_kv_heads"] * cfg["head_dim"]

    specs = [
        ("token_embd.weight", (cfg["vocab_size"], H), DTYPE_MAP["fp16"]),
        ("output_norm.weight", (H,), DTYPE_MAP["fp32"]),
        ("output.weight", (cfg["vocab_size"], H), w_dtype),
    ]
    for l in range(layers):
        p = f"blk.{l}."
        specs.extend([
            (p + "attn_norm.weight", (H,), DTYPE_MAP["fp32"]),
            (p + "ffn_norm.weight", (H,), DTYPE_MAP["fp32"]),
            (p + "attn_q.weight", (q_dim, H), w_dtype),
            (p + "attn_k.weight", (kv_dim, H), w_dtype),
            (p + "attn_v.weight", (kv_dim, H), w_dtype),
            (p + "attn_output.weight", (H, q_dim), w_dtype),
            (p + "ffn_gate.weight", (I, H), w_dtype),
            (p + "ffn_up.weight", (I, H), w_dtype),
            (p + "ffn_down.weight", (H, I), w_dtype),
        ])

    tensor_table_offset = PAGE_ALIGN
    table_bytes = len(specs) * 48
    data_offset = align_up(tensor_table_offset + table_bytes, PAGE_ALIGN)

    cur_off = data_offset
    descs = []
    for name, shape, dt in specs:
        sz = tensor_nbytes(shape, dt)
        descs.append((name, shape, dt, cur_off, sz))
        cur_off = align_up(cur_off + sz, PAGE_ALIGN)

    total_mb = cur_off / (1024 * 1024)
    print(f"Writing {len(specs)} tensors ({dtype_name}, {layers} layers) -> {out_path} ({total_mb:.1f} MiB)")

    with open(out_path, "wb") as f:
        # 1. Header (96 bytes padded to 16 KB)
        hdr = struct.pack(
            "<IIIIQQIIIIIIIIffI5I",
            P10A_MAGIC,
            P10A_VERSION,
            len(specs),
            0,
            tensor_table_offset,
            data_offset,
            cfg["vocab_size"],
            cfg["hidden_size"],
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_q_heads"],
            cfg["num_kv_heads"],
            cfg["head_dim"],
            cfg["max_seq_len"],
            cfg["rms_norm_eps"],
            cfg["rope_theta"],
            cfg["weight_dtype"],
            0, 0, 0, 0, 0,
        )
        assert len(hdr) == 96
        f.write(hdr)
        f.write(b"\x00" * (PAGE_ALIGN - len(hdr)))

        # 2. Tensor table
        for name, shape, dt, off, sz in descs:
            s4 = list(shape) + [0] * (4 - len(shape))
            row = struct.pack("<QII4IQQ", fnv1a_64(name), dt, len(shape), *s4, off, sz)
            assert len(row) == 48
            f.write(row)
        f.write(b"\x00" * (data_offset - f.tell()))

        # 3. Allocate sparse/zero-filled 16 KB-aligned payloads
        chunk = b"\x3c" * (1024 * 1024)
        for _, _, _, off, sz in descs:
            assert f.tell() == off
            rem = sz
            while rem > 0:
                n = min(rem, len(chunk))
                f.write(chunk[:n])
                rem -= n
            pad = align_up(off + sz, PAGE_ALIGN) - (off + sz)
            if pad:
                f.write(b"\x00" * pad)

    print("Done.")


def main():
    ap = argparse.ArgumentParser(description="Convert GGUF or generate dummy .p10a model")
    ap.add_argument("--dummy-3b", action="store_true", help="Generate synthetic 3B model for benchmarking")
    ap.add_argument("--layers", type=int, default=4, help="Number of layers for dummy model (28 = full 3B)")
    ap.add_argument("--dtype", choices=["q4_0", "q2_lut"], default="q4_0")
    ap.add_argument("-o", "--output", required=True, help="Output .p10a path")
    args = ap.parse_args()

    if args.dummy_3b:
        generate_dummy_model(args.output, args.dtype, layers=args.layers)
    else:
        print("Real GGUF parsing is Stage 2: pass --dummy-3b for Stage 1 end-to-end validation.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
