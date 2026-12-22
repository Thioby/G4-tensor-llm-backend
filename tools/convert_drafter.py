#!/usr/bin/env python3
import argparse
import json
import struct

import numpy

F32, BF16, I32 = 0, 30, 26
UINT32, FLOAT32 = 4, 6
ALIGNMENT = 32
LAYER_NAMES = {
    "input_layernorm": "attn_norm",
    "layer_scalar": "layer_output_scale.weight",
    "mlp.down_proj": "ffn_down",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "post_attention_layernorm": "post_attention_norm",
    "post_feedforward_layernorm": "post_ffw_norm",
    "pre_feedforward_layernorm": "ffn_norm",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.q_proj": "attn_q",
}
OTHER_NAMES = {
    "masked_embedding.centroids.weight": "cluster_centers.weight",
    "model.norm.weight": "output_norm.weight",
    "pre_projection.weight": "pre_projection.weight",
    "post_projection.weight": "post_projection.weight",
}


def read_safetensors(path):
    with open(path, "rb") as file:
        header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
        payload = file.read()
    header.pop("__metadata__", None)
    kinds = {"BF16": numpy.uint16, "I64": numpy.int64}
    return {
        name: numpy.frombuffer(payload[slice(*entry["data_offsets"])], kinds[entry["dtype"]]).reshape(entry["shape"])
        for name, entry in header.items()
    }


def output_name(name):
    if name in OTHER_NAMES:
        return OTHER_NAMES[name]
    _, _, layer, part = name.split(".", 3)
    renamed = LAYER_NAMES[part.removesuffix(".weight")]
    return f"blk.{layer}.{renamed}" + ("" if renamed.endswith(".weight") else ".weight")


def text(value):
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("safetensors")
    parser.add_argument("output")
    arguments = parser.parse_args()

    source = read_safetensors(arguments.safetensors)
    token_of_row = source.pop("masked_embedding.token_ordering").astype(numpy.int32)
    embedding = source.pop("model.embed_tokens.weight")
    tensors = [("token_of_row", I32, token_of_row), ("clustered_embedding.weight", BF16, embedding[token_of_row])]
    for name, values in source.items():
        if values.ndim == 1:
            tensors.append((output_name(name), F32, (values.astype(numpy.uint32) << 16).view(numpy.float32)))
        else:
            tensors.append((output_name(name), BF16, values))

    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 2)
    layer_count = sum(name.endswith("attn_q.weight") for name, _, _ in tensors)
    head += text("drafter.block_count") + struct.pack("<II", UINT32, layer_count)
    head += text("drafter.epsilon") + struct.pack("<If", FLOAT32, 1e-6)
    offset = 0
    for name, kind, values in tensors:
        head += text(name) + struct.pack("<I", values.ndim)
        head += b"".join(struct.pack("<Q", size) for size in reversed(values.shape))
        head += struct.pack("<IQ", kind, offset)
        offset += (values.nbytes + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    with open(arguments.output, "wb") as file:
        file.write(head.ljust((len(head) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT, b"\0"))
        for _, _, values in tensors:
            data = values.tobytes()
            file.write(data.ljust((len(data) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT, b"\0"))


if __name__ == "__main__":
    main()
