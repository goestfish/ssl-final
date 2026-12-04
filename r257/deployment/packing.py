"""Blockwise signed 19-bit storage for the challenge's 20 MiB file limit.

Ordinary ONNX operators reconstruct FP32 filters. A per-output correction
preserves the mean response of each learned filter after rounding.
"""

import numpy as np
from onnx import TensorProto, helper, numpy_helper

BLOCK = 256


def encode(weight):
    if not np.isfinite(weight).all():
        raise ValueError("non-finite weight in submission encoder")
    flat = weight.reshape(-1)
    rows = np.pad(flat, (0, -flat.size % BLOCK)).reshape(-1, BLOCK)
    limit = 2**18 - 1
    scales = np.abs(rows).max(axis=1, keepdims=True) / np.float32(limit)
    scales[scales == 0] = 1
    codes = np.rint(rows.astype(np.float64) / scales).clip(-limit, limit).astype(np.int32)
    lows = (codes.reshape(-1, 8) & 7).astype(np.uint32)
    words = np.bitwise_or.reduce(lows << (3 * np.arange(8, dtype=np.uint32)), axis=1)
    low_bytes = ((words[:, None] >> (8 * np.arange(3, dtype=np.uint32))) & 255).astype(np.uint8)
    reconstructed = (
        (codes.astype(np.float32) * scales).reshape(-1)[: flat.size].reshape(weight.shape)
    )
    return (codes >> 3).astype(np.int16), low_bytes, scales, reconstructed


def pack_weights(graph):
    """Replace folded Conv/Linear initializer data with compact constant decoders."""
    consumers = {n.input[1]: n for n in graph.node if n.op_type in {"Conv", "Gemm", "MatMul"}}
    nodes = []
    constants = []

    def constant(name, value, dtype=None):
        array = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        constants.append(numpy_helper.from_array(array, name))
        return name

    def op(kind, inputs, output, **attrs):
        nodes.append(helper.make_node(kind, inputs, [output], **attrs))
        return output

    shifts = constant("packed_shifts", 8 ** np.arange(8), np.int32)
    radix = constant("packed_radix", [8], np.int32)
    places = constant("packed_places", [1, 256, 65536], np.int32)
    axis = constant("packed_axis", [1], np.int64)
    group = constant("packed_block", [-1, BLOCK], np.int64)
    zero = constant("packed_zero", [0], np.int64)
    flat = constant("packed_flat", [-1], np.int64)
    count = 0
    for i, tensor in enumerate(graph.initializer):
        name = tensor.name
        if (
            name not in consumers
            or tensor.data_type != TensorProto.FLOAT
            or len(tensor.dims) not in (2, 4)
        ):
            continue
        weight = numpy_helper.to_array(tensor)
        if weight.size < BLOCK:
            continue
        prefix = f"packed_{i}_"
        consumer = consumers[name]
        out_axis = 0
        if consumer.op_type == "MatMul":
            out_axis = weight.ndim - 1
        elif consumer.op_type == "Gemm":
            attrs = {a.name: helper.get_attribute_value(a) for a in consumer.attribute}
            out_axis = 0 if attrs.get("transB", 0) else 1
        high, low, scales, approximation = encode(weight)
        axes = tuple(j for j in range(weight.ndim) if j != out_axis)
        dc = (
            (weight.astype(np.float64) - approximation)
            .mean(axis=axes, keepdims=True)
            .astype(np.float32)
        )
        # Keep the output name, since the same decoded tensor may have multiple consumers.
        tensor.CopyFrom(numpy_helper.from_array(high, prefix + "hi"))
        low = constant(prefix + "lo", low)
        scale = constant(prefix + "scale", scales)
        correction = constant(prefix + "dc", dc)
        value = op("Cast", [low], prefix + "bytes", to=TensorProto.INT32)
        value = op("Mul", [value, places], prefix + "placed")
        value = op("ReduceSum", [value, axis], prefix + "word", keepdims=1)
        value = op("Div", [value, shifts], prefix + "shifted")
        value = op("Mod", [value, radix], prefix + "lowbits")
        value = op("Reshape", [value, group], prefix + "lowrows")
        upper = op("Cast", [prefix + "hi"], prefix + "upper", to=TensorProto.INT32)
        upper = op("Mul", [upper, radix], prefix + "highrows")
        value = op("Add", [upper, value], prefix + "codes")
        value = op("Cast", [value], prefix + "float", to=TensorProto.FLOAT)
        value = op("Mul", [value, scale], prefix + "approx")
        if weight.size != high.size:
            value = op("Reshape", [value, flat], prefix + "flat")
            value = op(
                "Slice",
                [value, zero, constant(prefix + "size", [weight.size], np.int64)],
                prefix + "cut",
            )
        value = op(
            "Reshape",
            [value, constant(prefix + "shape", weight.shape, np.int64)],
            prefix + "restore",
        )
        op("Add", [value, correction], name)
        count += 1
    if not count:
        raise ValueError("No folded linear or convolutional weights in the export")
    original_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes + original_nodes)
    graph.initializer.extend(constants)
    return count
