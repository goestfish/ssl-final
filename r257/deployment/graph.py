"""Bound CPU inference memory and shorten private ONNX identifiers."""

import numpy as np
from onnx import AttributeProto, TensorProto, helper, numpy_helper


def batch_limited(model, chunk_size):
    """Bound activation memory for arbitrary input batches using an ONNX Loop."""
    old = model.graph
    src, dst = old.input[0].name, old.output[0].name
    inner_nodes = list(old.node)
    for node in inner_nodes:
        for index, name in enumerate(node.input):
            if name == src:
                node.input[index] = "block_images"

    def vi(name, dtype, shape):
        return helper.make_tensor_value_info(name, dtype, shape)

    def integer(name, values):
        return numpy_helper.from_array(np.array(values, dtype=np.int64), name=name)

    def node(op, inputs, output, **attrs):
        return helper.make_node(op, inputs, [output], **attrs)

    body_inputs = [
        vi("block_index", TensorProto.INT64, []),
        vi("block_condition", TensorProto.BOOL, []),
        vi("previous_rows", TensorProto.FLOAT, ["previous_count", 1024]),
    ]
    body_outputs = [
        vi("continue_blocks", TensorProto.BOOL, []),
        vi("accumulated_rows", TensorProto.FLOAT, ["accumulated_count", 1024]),
    ]
    body = helper.make_graph(
        [
            node("Mul", ["block_index", "batch_cap"], "first_row"),
            node("Add", ["first_row", "batch_cap"], "past_last_row"),
            node("Unsqueeze", ["first_row", "batch_axis"], "slice_first"),
            node("Unsqueeze", ["past_last_row", "batch_axis"], "slice_last"),
            node("Slice", ["image", "slice_first", "slice_last", "batch_axis"], "block_images"),
            *inner_nodes,
            node("Concat", ["previous_rows", dst], "accumulated_rows", axis=0),
            node("Identity", ["block_condition"], "continue_blocks"),
        ],
        "encoder_chunk",
        body_inputs,
        body_outputs,
    )
    # Rename the native output inside the nested graph to avoid shadowing the external result.
    for n in body.node:
        for names in (n.input, n.output):
            for i, value in enumerate(names):
                if value == dst:
                    names[i] = "block_embeddings"
    nodes = [
        node("Shape", ["image"], "input_shape"),
        node("Gather", ["input_shape", "index_zero"], "row_count", axis=0),
        node("Add", ["row_count", "cap_minus_one"], "rounded_count"),
        node("Div", ["rounded_count", "batch_cap"], "number_of_blocks"),
        node(
            "Loop",
            ["number_of_blocks", "initial_condition", "initial_rows"],
            "embedding",
            body=body,
        ),
    ]
    init = list(old.initializer) + [
        integer("batch_cap", chunk_size),
        integer("cap_minus_one", chunk_size - 1),
        integer("index_zero", 0),
        integer("batch_axis", [0]),
        numpy_helper.from_array(np.array(True), name="initial_condition"),
        numpy_helper.from_array(np.empty((0, 1024), np.float32), name="initial_rows"),
    ]
    model.graph.CopyFrom(
        helper.make_graph(
            nodes,
            "r257",
            [vi("image", TensorProto.FLOAT, ["batch", 3, 96, 96])],
            [vi("embedding", TensorProto.FLOAT, ["batch", 1024])],
            initializer=init,
        )
    )
    return model


def compact(model):
    total = 0
    fixed = {x.name for x in list(model.graph.input) + list(model.graph.output)}

    def visit(graph, inherited):
        nonlocal total
        renames = dict(inherited)

        def declare(n):
            nonlocal total
            if n and n not in fixed:
                total += 1
                renames[n] = f"w{total:x}"

        for v in list(graph.input) + list(graph.initializer):
            declare(v.name)
        for node in graph.node:
            for x in node.output:
                declare(x)

        def update(n):
            return renames.get(n, n)

        for x in (
            list(graph.input)
            + list(graph.output)
            + list(graph.value_info)
            + list(graph.initializer)
        ):
            x.name = update(x.name)
            x.doc_string = ""
        for node in graph.node:
            node.name = ""
            node.doc_string = ""
            for ids in (node.input, node.output):
                for i, val in enumerate(ids):
                    ids[i] = update(val)
            for a in node.attribute:
                if a.type == AttributeProto.GRAPH:
                    visit(a.g, renames)
                if a.type == AttributeProto.GRAPHS:
                    for sub in a.graphs:
                        visit(sub, renames)
        graph.doc_string = ""

    visit(model.graph, {})
    return model
