"""Merge Community-1's device stages around the host-side AHC boundary."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, helper, numpy_helper


METADATA_KEY = "pyannote.community1"
MODEL_ID = "pyannote/speaker-diarization-community-1"
SEGMENTATION_EMBEDDING_MODEL_NAME = "segmentation_embedding.onnx"
AHC_INITIAL_CLUSTERING_MODEL_NAME = "ahc_initial_clustering.onnx"
VBX_CLUSTERING_DIARIZATION_MODEL_NAME = "vbx_clustering_diarization.onnx"
SPLIT_MODEL_NAMES = {
    "segmentation": "segmentation.onnx",
    "embedding": "embedding.onnx",
    "vbx": "vbx.onnx",
    "clustering": "clustering.onnx",
    "reconstruction": "reconstruction.onnx",
}
OPTIONAL_SPLIT_MODEL_NAMES = {
    "ahc": "ahc.onnx",
}
ALL_SPLIT_MODEL_NAMES = {
    **SPLIT_MODEL_NAMES,
    **OPTIONAL_SPLIT_MODEL_NAMES,
}
EXACT_CSE_OPERATOR_TYPES = frozenset({
    "Add",
    "And",
    "BitwiseAnd",
    "Cast",
    "Clip",
    "Constant",
    "Equal",
    "Gather",
    "Greater",
    "GreaterOrEqual",
    "Less",
    "LessOrEqual",
    "Min",
    "Mul",
    "Not",
    "Or",
    "Range",
    "Reshape",
    "Shape",
    "Slice",
    "Squeeze",
    "Sub",
    "Unsqueeze",
    "Where",
})


def _iter_subgraphs(node: NodeProto):
    for attribute in node.attribute:
        if attribute.type == AttributeProto.GRAPH:
            yield attribute.g
        elif attribute.type == AttributeProto.GRAPHS:
            yield from attribute.graphs


def _iter_all_graphs(graph: GraphProto):
    yield graph
    for node in graph.node:
        for child in _iter_subgraphs(node):
            yield from _iter_all_graphs(child)


def _load_component(model_dir: Path, component: str) -> ModelProto:
    path = model_dir / ALL_SPLIT_MODEL_NAMES[component]
    if not path.is_file():
        raise FileNotFoundError(path)
    model = onnx.load(path, load_external_data=True)
    raw_metadata = {
        entry.key: entry.value for entry in model.metadata_props
    }.get(METADATA_KEY)
    if raw_metadata is None:
        raise ValueError(f"{path.name} has no {METADATA_KEY!r} metadata.")
    metadata = json.loads(raw_metadata)
    if metadata.get("component") != component:
        raise ValueError(
            f"Expected {component!r} metadata in {path.name}, got "
            f"{metadata.get('component')!r}."
        )
    if metadata.get("model_id") != MODEL_ID:
        raise ValueError(
            f"Unexpected model_id in {path.name}: {metadata.get('model_id')!r}."
        )
    return model


def _component_metadata(model: ModelProto) -> dict[str, Any]:
    raw = {entry.key: entry.value for entry in model.metadata_props}[METADATA_KEY]
    return json.loads(raw)


def _prefixed(model: ModelProto, prefix: str) -> ModelProto:
    """Prefix all tensor, initializer, value_info, and node names recursively across subgraphs."""
    cloned = copy.deepcopy(model)
    for graph in _iter_all_graphs(cloned.graph):
        for collection in (
            graph.input,
            graph.output,
            graph.initializer,
            graph.value_info,
        ):
            for item in collection:
                if item.name:
                    item.name = prefix + item.name
        for node in graph.node:
            if node.name:
                node.name = prefix + node.name
            for idx, name in enumerate(node.input):
                if name:
                    node.input[idx] = prefix + name
            for idx, name in enumerate(node.output):
                if name:
                    node.output[idx] = prefix + name
    return cloned


def _replace_inputs_in_graph(graph: GraphProto, mapping: dict[str, str]) -> int:
    count = 0
    local_defs = (
        {v.name for v in graph.input}
        | {v.name for v in graph.initializer}
        | {o for n in graph.node for o in n.output if o}
    )
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name in mapping:
                node.input[index] = mapping[name]
                count += 1
        for child in _iter_subgraphs(node):
            child_local = {v.name for v in child.input} | {v.name for v in child.initializer}
            sub_map = {k: v for k, v in mapping.items() if k not in child_local}
            if sub_map:
                count += _replace_inputs_in_graph(child, sub_map)
    return count


def _merge_models_no_check(
    first: ModelProto,
    second: ModelProto,
    io_map: list[tuple[str, str]],
) -> ModelProto:
    """Merge prefixed models without mutating either source model."""
    source_by_target = {target: source for source, target in io_map}
    mapped_sources = set(source_by_target.values())
    mapped_targets = set(source_by_target)

    merged = ModelProto()
    merged.ir_version = max(first.ir_version, second.ir_version)
    merged.producer_name = "Merge_Pyannote_Community1.py"
    merged.graph.name = f"{first.graph.name}_{second.graph.name}_merged"

    opsets: dict[str, int] = {}
    for model in (first, second):
        for opset in model.opset_import:
            opsets[opset.domain] = max(
                opsets.get(opset.domain, 0), opset.version
            )
    for domain, version in sorted(opsets.items()):
        merged.opset_import.add(domain=domain, version=version)

    seen_inputs: set[str] = set()
    inputs = list(first.graph.input) + [
        value
        for value in second.graph.input
        if value.name not in mapped_targets
    ]
    for value in inputs:
        if value.name not in seen_inputs:
            merged.graph.input.append(copy.deepcopy(value))
            seen_inputs.add(value.name)

    initializers: dict[str, TensorProto] = {}
    for initializer in list(first.graph.initializer) + list(
        second.graph.initializer
    ):
        existing = initializers.get(initializer.name)
        if existing is None:
            initializers[initializer.name] = copy.deepcopy(initializer)
        elif existing.SerializeToString() != initializer.SerializeToString():
            raise RuntimeError(
                f"Initializer collision with different data: {initializer.name}"
            )
    merged.graph.initializer.extend(initializers.values())

    first_nodes = [copy.deepcopy(n) for n in first.graph.node]
    second_nodes = [copy.deepcopy(n) for n in second.graph.node]
    if source_by_target:
        temp_graph = GraphProto()
        temp_graph.node.extend(second_nodes)
        _replace_inputs_in_graph(temp_graph, source_by_target)
        second_nodes = list(temp_graph.node)

    merged.graph.node.extend(first_nodes)
    merged.graph.node.extend(second_nodes)

    seen_value_info = set(seen_inputs) | set(initializers)
    value_infos = list(first.graph.value_info) + list(second.graph.value_info)
    for value in value_infos:
        if value.name not in seen_value_info:
            vi = copy.deepcopy(value)
            if vi.name in source_by_target:
                continue
            merged.graph.value_info.append(vi)
            seen_value_info.add(vi.name)

    seen_outputs: set[str] = set()
    outputs = [
        value
        for value in first.graph.output
        if value.name not in mapped_sources
    ] + list(second.graph.output)
    for value in outputs:
        if value.name not in seen_outputs:
            merged.graph.output.append(copy.deepcopy(value))
            seen_outputs.add(value.name)
    return merged


def _value_info_by_name(
    model: ModelProto,
) -> dict[str, onnx.ValueInfoProto]:
    values = (
        list(model.graph.input)
        + list(model.graph.output)
        + list(model.graph.value_info)
    )
    return {value.name: value for value in values}


def _set_graph_outputs(
    model: ModelProto, output_names: list[str]
) -> None:
    by_name = _value_info_by_name(model)
    missing = [name for name in output_names if name not in by_name]
    if missing:
        raise RuntimeError(f"Merged graph has no value_info for: {missing}")
    del model.graph.output[:]
    model.graph.output.extend(copy.deepcopy(by_name[name]) for name in output_names)


def _rename_value_in_graph(graph: GraphProto, old: str, new: str) -> None:
    for collection in (
        graph.input,
        graph.output,
        graph.value_info,
        graph.initializer,
    ):
        for value in collection:
            if value.name == old:
                value.name = new
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == old:
                node.input[index] = new
        for index, name in enumerate(node.output):
            if name == old:
                node.output[index] = new
        for child in _iter_subgraphs(node):
            child_shadows = {v.name for v in child.input} | {v.name for v in child.initializer}
            if old not in child_shadows:
                _rename_value_in_graph(child, old, new)


def _rename_value(model: ModelProto, old: str, new: str) -> None:
    if old == new:
        return
    _rename_value_in_graph(model.graph, old, new)


def _replace_node_input(
    model: ModelProto, old: str, new: str
) -> None:
    count = _replace_inputs_in_graph(model.graph, {old: new})
    if count == 0:
        raise RuntimeError(f"No node consumes merged value {old!r}.")


def _remove_graph_input(model: ModelProto, name: str) -> None:
    remaining = [value for value in model.graph.input if value.name != name]
    if len(remaining) == len(model.graph.input):
        raise RuntimeError(f"Merged graph has no input named {name!r}.")
    del model.graph.input[:]
    model.graph.input.extend(remaining)


def _order_graph_inputs(
    model: ModelProto, input_names: list[str]
) -> None:
    by_name = {value.name: value for value in model.graph.input}
    if set(by_name) != set(input_names):
        raise RuntimeError(
            f"Unexpected merged inputs: {sorted(by_name)} != {sorted(input_names)}"
        )
    del model.graph.input[:]
    model.graph.input.extend(by_name[name] for name in input_names)


def _collect_subgraph_free_vars(graph: GraphProto) -> set[str]:
    local_defs = (
        {v.name for v in graph.input}
        | {v.name for v in graph.initializer}
        | {o for n in graph.node for o in n.output if o}
    )
    used: set[str] = set()
    for node in graph.node:
        for name in node.input:
            if name and name not in local_defs:
                used.add(name)
        for child in _iter_subgraphs(node):
            for sub_name in _collect_subgraph_free_vars(child):
                if sub_name not in local_defs:
                    used.add(sub_name)
    for out in graph.output:
        if out.name and out.name not in local_defs:
            used.add(out.name)
    return used


def _prune_graph_recursive(graph: GraphProto, is_top_level: bool = False) -> None:
    required_values = {value.name for value in graph.output if value.name}
    retained_nodes: list[NodeProto] = []
    for node in reversed(graph.node):
        if any(output in required_values for output in node.output):
            for child in _iter_subgraphs(node):
                _prune_graph_recursive(child, is_top_level=False)
                required_values.update(_collect_subgraph_free_vars(child))
            retained_nodes.append(node)
            required_values.update(name for name in node.input if name)
    retained_nodes.reverse()
    del graph.node[:]
    graph.node.extend(retained_nodes)

    graph_inputs = {value.name for value in graph.input}
    retained_initializers = [
        value
        for value in graph.initializer
        if value.name in required_values or (is_top_level and value.name in graph_inputs)
    ]
    del graph.initializer[:]
    graph.initializer.extend(retained_initializers)

    available_values = (
        graph_inputs
        | {value.name for value in graph.output}
        | {value.name for value in graph.initializer}
        | {
            output
            for node in graph.node
            for output in node.output
            if output
        }
    )
    retained_value_info = [
        value
        for value in graph.value_info
        if value.name in available_values
    ]
    del graph.value_info[:]
    graph.value_info.extend(retained_value_info)


def _count_ops_recursive(graph: GraphProto) -> Counter[str]:
    counts: Counter[str] = Counter()
    for g in _iter_all_graphs(graph):
        counts.update(n.op_type for n in g.node)
    return counts


def _prune_unreachable_nodes(model: ModelProto) -> dict[str, int]:
    before = _count_ops_recursive(model.graph)
    _prune_graph_recursive(model.graph, is_top_level=True)
    after = _count_ops_recursive(model.graph)
    return dict(sorted((before - after).items()))


def _deduplicate_exact_nodes_in_graph(graph: GraphProto, removed: Counter[str]) -> None:
    public_outputs = {value.name for value in graph.output}
    canonical_outputs: dict[tuple, str] = {}
    replacements: dict[str, str] = {}
    retained_nodes: list[NodeProto] = []

    def resolve(name: str) -> str:
        while name in replacements:
            name = replacements[name]
        return name

    for node in graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = resolve(name)
        for child in _iter_subgraphs(node):
            if replacements:
                _replace_inputs_in_graph(child, replacements)
            _deduplicate_exact_nodes_in_graph(child, removed)

        if (
            node.op_type not in EXACT_CSE_OPERATOR_TYPES
            or len(node.output) != 1
            or not node.output[0]
            or node.output[0] in public_outputs
            or any(attr.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS) for attr in node.attribute)
        ):
            retained_nodes.append(node)
            continue

        signature = (
            node.domain,
            node.op_type,
            tuple(node.input),
            tuple(
                sorted(
                    (attribute.name, attribute.SerializeToString())
                    for attribute in node.attribute
                )
            ),
        )
        canonical_output = canonical_outputs.get(signature)
        if canonical_output is None:
            canonical_outputs[signature] = node.output[0]
            retained_nodes.append(node)
            continue

        replacements[node.output[0]] = canonical_output
        removed[node.op_type] += 1

    del graph.node[:]
    graph.node.extend(retained_nodes)
    for node in graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = resolve(name)
        for child in _iter_subgraphs(node):
            if replacements:
                _replace_inputs_in_graph(child, replacements)

    retained_value_info = [
        value
        for value in graph.value_info
        if value.name not in replacements
    ]
    del graph.value_info[:]
    graph.value_info.extend(retained_value_info)


def _deduplicate_exact_nodes(model: ModelProto) -> dict[str, int]:
    """Share exact, single-output metadata and conversion expressions."""
    removed: Counter[str] = Counter()
    _deduplicate_exact_nodes_in_graph(model.graph, removed)
    return dict(sorted(removed.items()))


def _is_float32_zero_tensor(tensor: TensorProto) -> bool:
    return (
        tensor.data_type == TensorProto.FLOAT
        and bool((numpy_helper.to_array(tensor) == 0.0).all())
    )


def _use_implicit_lstm_zero_states(
    model: ModelProto, expected_count: int | None = None
) -> dict[str, Any]:
    initializers: dict[str, TensorProto] = {}
    producers: dict[str, NodeProto] = {}
    lstm_nodes: list[NodeProto] = []
    for g in _iter_all_graphs(model.graph):
        for init in g.initializer:
            initializers[init.name] = init
        for node in g.node:
            for output in node.output:
                if output:
                    producers[output] = node
            if node.op_type == "LSTM":
                lstm_nodes.append(node)

    if not lstm_nodes or (expected_count is not None and len(lstm_nodes) != expected_count):
        raise RuntimeError(
            f"Unexpected segmentation LSTM count: {len(lstm_nodes)}; expected {expected_count}."
        )

    def verify_zero_source(name: str, seen: set[str]) -> None:
        if name in seen:
            raise RuntimeError(f"Cycle while checking LSTM state {name!r}.")
        seen = seen | {name}
        if name in initializers:
            if not _is_float32_zero_tensor(initializers[name]):
                raise RuntimeError(
                    f"LSTM state initializer {name!r} is not float32 zero."
                )
            return
        producer = producers.get(name)
        if producer is None:
            raise RuntimeError(f"LSTM state {name!r} has no producer.")
        if producer.op_type == "Constant":
            values = [
                attr for attr in producer.attribute if attr.name == "value"
            ]
            if len(values) != 1 or not _is_float32_zero_tensor(
                helper.get_attribute_value(values[0])
            ):
                raise RuntimeError(
                    f"LSTM Constant {name!r} is not float32 zero."
                )
            return
        if producer.op_type == "ConstantOfShape":
            values = [
                attr for attr in producer.attribute if attr.name == "value"
            ]
            if values and not _is_float32_zero_tensor(
                helper.get_attribute_value(values[0])
            ):
                raise RuntimeError(
                    f"LSTM ConstantOfShape {name!r} is not float32 zero."
                )
            return
        if producer.op_type in {
            "Expand",
            "Identity",
            "Reshape",
            "Slice",
            "Squeeze",
            "Unsqueeze",
        }:
            if not producer.input or not producer.input[0]:
                raise RuntimeError(
                    f"LSTM {producer.op_type} node for {name!r} has no data input."
                )
            verify_zero_source(producer.input[0], seen)
            return
        raise RuntimeError(
            f"Unsupported LSTM zero-state producer {producer.op_type!r} for {name!r}."
        )

    for node in lstm_nodes:
        if len(node.input) < 7 or not node.input[5] or not node.input[6]:
            raise RuntimeError(
                f"LSTM {node.name!r} has no explicit initial zero states."
            )
        verify_zero_source(node.input[5], set())
        verify_zero_source(node.input[6], set())

    for node in lstm_nodes:
        node.input[5] = ""
        node.input[6] = ""
    return {
        "lstm_count": len(lstm_nodes),
        "removed_nodes": _prune_unreachable_nodes(model),
    }


def _resolve_int64_vector(model: ModelProto, name: str) -> list[int] | None:
    for init in model.graph.initializer:
        if init.name == name:
            return [int(x) for x in numpy_helper.to_array(init).reshape(-1)]
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.output) == 1 and node.output[0] == name:
            for attr in node.attribute:
                if attr.name == "value":
                    return [int(x) for x in numpy_helper.to_array(helper.get_attribute_value(attr)).reshape(-1)]
    return None


def _flatten_state_split_concat(model: ModelProto) -> dict[str, int]:
    """Fuse two-level Split->Split on state_in and Concat->Concat into state_out."""
    consumers: Counter[str] = Counter()
    for g in _iter_all_graphs(model.graph):
        for n in g.node:
            for inp in n.input:
                if inp:
                    consumers[inp] += 1
    for out in model.graph.output:
        if out.name:
            consumers[out.name] += 1

    node_by_out = {o: n for n in model.graph.node for o in n.output if o}
    fused = {"split_fused": 0, "concat_fused": 0}

    # 1. Fuse outer split_frontend_state with inner Split(axis=1) consumers
    outer_splits = [n for n in model.graph.node if n.name == "split_frontend_state" and n.op_type == "Split"]
    if len(outer_splits) == 1:
        outer = outer_splits[0]
        outer_lengths = _resolve_int64_vector(model, outer.input[1]) if len(outer.input) > 1 else None
        if outer_lengths is not None and len(outer_lengths) == len(outer.output):
            flat_outputs: list[str] = []
            flat_lengths: list[int] = []
            inner_to_remove: set[int] = set()
            can_fuse = True
            for out_name, expected_len in zip(outer.output, outer_lengths):
                if consumers[out_name] != 1:
                    can_fuse = False
                    break
                inner_candidates = [
                    (idx, n)
                    for idx, n in enumerate(model.graph.node)
                    if n.op_type == "Split" and len(n.input) >= 2 and n.input[0] == out_name
                ]
                if len(inner_candidates) != 1:
                    can_fuse = False
                    break
                idx, inner = inner_candidates[0]
                axis_attrs = [a for a in inner.attribute if a.name == "axis"]
                axis = helper.get_attribute_value(axis_attrs[0]) if axis_attrs else 0
                inner_lengths = _resolve_int64_vector(model, inner.input[1])
                if axis != 1 or inner_lengths is None or sum(inner_lengths) != expected_len:
                    can_fuse = False
                    break
                flat_outputs.extend(inner.output)
                flat_lengths.extend(inner_lengths)
                inner_to_remove.add(idx)

            if can_fuse and flat_outputs:
                split_tensor_name = "frontend_flat_state_split_lengths"
                model.graph.initializer.append(
                    helper.make_tensor(
                        split_tensor_name,
                        TensorProto.INT64,
                        [len(flat_lengths)],
                        flat_lengths,
                    )
                )
                outer.input[1] = split_tensor_name
                del outer.output[:]
                outer.output.extend(flat_outputs)
                retained = [
                    n for idx, n in enumerate(model.graph.node) if idx not in inner_to_remove
                ]
                del model.graph.node[:]
                model.graph.node.extend(retained)
                fused["split_fused"] = len(inner_to_remove)

    # 2. Fuse inner Concat(axis=1) producers into outer concat_frontend_state
    outer_concats = [n for n in model.graph.node if n.name == "concat_frontend_state" and n.op_type == "Concat"]
    if len(outer_concats) == 1:
        outer_c = outer_concats[0]
        new_inputs: list[str] = []
        concats_fused = 0
        for inp_name in outer_c.input:
            prod = node_by_out.get(inp_name)
            if prod is not None and prod.op_type == "Concat" and consumers[inp_name] == 1:
                axis_attrs = [a for a in prod.attribute if a.name == "axis"]
                axis = helper.get_attribute_value(axis_attrs[0]) if axis_attrs else 0
                if axis == 1:
                    new_inputs.extend(prod.input)
                    concats_fused += 1
                    continue
            new_inputs.append(inp_name)
        if concats_fused > 0:
            del outer_c.input[:]
            outer_c.input.extend(new_inputs)
            fused["concat_fused"] = concats_fused

    if fused["split_fused"] or fused["concat_fused"]:
        _prune_unreachable_nodes(model)
    return fused


def _graph_statistics(model: ModelProto) -> dict[str, Any]:
    operators = _count_ops_recursive(model.graph)
    return {
        "node_count": sum(operators.values()),
        "top_level_node_count": len(model.graph.node),
        "initializer_count": len(model.graph.initializer),
        "operator_histogram": dict(sorted(operators.items())),
    }


def _stamp_and_save(
    model: ModelProto,
    path: Path,
    metadata: dict[str, Any],
) -> None:
    model.producer_name = "Merge_Pyannote_Community1.py"
    model.doc_string = (
        "Merged device stage of pyannote/speaker-diarization-community-1. "
        "SciPy AHC and optional KMeans remain on the host."
    )
    metadata["graph"] = _graph_statistics(model)
    del model.metadata_props[:]
    entry = model.metadata_props.add()
    entry.key = METADATA_KEY
    entry.value = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    path.with_name(path.name + ".data").unlink(missing_ok=True)
    onnx.save(model, path)
    onnx.checker.check_model(onnx.load(path, load_external_data=False))


def _build_frontend(
    segmentation: ModelProto,
    embedding: ModelProto,
) -> tuple[ModelProto, dict[str, Any]]:
    segmentation_metadata = _component_metadata(segmentation)
    embedding_metadata = _component_metadata(embedding)
    seg_state_size = int(segmentation_metadata["state_size"])
    emb_state_size = int(embedding_metadata["state_size"])
    total_state_size = seg_state_size + emb_state_size

    merged = _merge_models_no_check(
        _prefixed(segmentation, "segmentation_"),
        _prefixed(embedding, "embedding_"),
        [
            (
                "segmentation_waveform_with_tail",
                "embedding_waveform_with_tail",
            ),
            ("segmentation_step_index", "embedding_step_index"),
            (
                "segmentation_embedding_masks",
                "embedding_embedding_masks",
            ),
            (
                "segmentation_active_speakers",
                "embedding_active_speakers",
            ),
        ],
    )
    _replace_node_input(
        merged, "embedding_valid_samples", "segmentation_valid_samples"
    )
    _remove_graph_input(merged, "embedding_valid_samples")

    by_name = _value_info_by_name(merged)
    for internal_state_name in (
        "segmentation_seg_state_in",
        "embedding_emb_state_in",
        "segmentation_seg_state_out",
        "embedding_emb_state_out",
    ):
        if internal_state_name in by_name and not any(
            vi.name == internal_state_name for vi in merged.graph.value_info
        ):
            merged.graph.value_info.append(copy.deepcopy(by_name[internal_state_name]))
    _remove_graph_input(merged, "segmentation_seg_state_in")
    _remove_graph_input(merged, "embedding_emb_state_in")

    merged.graph.input.append(
        helper.make_tensor_value_info(
            "state_in", TensorProto.FLOAT, [1, total_state_size]
        )
    )
    state_out_info = helper.make_tensor_value_info(
        "state_out", TensorProto.FLOAT, [1, total_state_size]
    )
    merged.graph.value_info.append(state_out_info)
    merged.graph.initializer.append(
        helper.make_tensor(
            "frontend_state_split_lengths",
            TensorProto.INT64,
            [2],
            [seg_state_size, emb_state_size],
        )
    )
    split_state_node = helper.make_node(
        "Split",
        ["state_in", "frontend_state_split_lengths"],
        ["segmentation_seg_state_in", "embedding_emb_state_in"],
        name="split_frontend_state",
        axis=1,
    )
    concat_state_node = helper.make_node(
        "Concat",
        ["segmentation_seg_state_out", "embedding_emb_state_out"],
        ["state_out"],
        name="concat_frontend_state",
        axis=1,
    )
    nodes = [split_state_node, *merged.graph.node, concat_state_node]
    del merged.graph.node[:]
    merged.graph.node.extend(nodes)

    _set_graph_outputs(
        merged,
        [
            "segmentation_window_valid",
            "segmentation_window_index",
            "segmentation_segmentations",
            "segmentation_inactive_speakers",
            "embedding_embeddings",
            "embedding_train_embeddings",
            "embedding_train_features",
            "embedding_normalized_train_embeddings",
            "state_out",
        ],
    )
    renames = {
        "segmentation_waveform_hop": "waveform_hop",
        "segmentation_valid_samples": "valid_samples",
        "segmentation_window_valid": "window_valid",
        "segmentation_window_index": "window_index",
        "segmentation_segmentations": "segmentations",
        "segmentation_inactive_speakers": "inactive_speakers",
        "embedding_embeddings": "embeddings",
        "embedding_train_embeddings": "train_embeddings",
        "embedding_train_features": "train_features",
        "embedding_normalized_train_embeddings": (
            "normalized_train_embeddings"
        ),
    }
    for old, new in renames.items():
        _rename_value(merged, old, new)
    _order_graph_inputs(merged, ["waveform_hop", "valid_samples", "state_in"])
    state_fusion = _flatten_state_split_concat(merged)
    implicit_lstm_zero_state = _use_implicit_lstm_zero_states(
        merged, segmentation_metadata.get("lstm_num_layers")
    )
    exact_cse_removed = _deduplicate_exact_nodes(merged)
    _prune_unreachable_nodes(merged)
    merged.graph.name = "community1_frontend"
    onnx.checker.check_model(onnx.shape_inference.infer_shapes(merged))

    metadata = {
        "component": "frontend",
        "pipeline_stage": 1,
        "format_version": 5,
        "model_id": MODEL_ID,
        "streaming": True,
        "merged_components": ["segmentation", "embedding"],
        "host_boundary_after": "normalized_train_embeddings_to_ahc",
        "output_names": [value.name for value in merged.graph.output],
        "sample_rate": int(segmentation_metadata["sample_rate"]),
        "input_dtype": segmentation_metadata["input_dtype"],
        "logical_integer_dtype": "int32",
        "chunk_duration": float(segmentation_metadata["chunk_duration"]),
        "chunk_step": float(segmentation_metadata["chunk_step"]),
        "hop_duration": float(segmentation_metadata["hop_duration"]),
        "hop_samples": int(segmentation_metadata["hop_samples"]),
        "window_hops": int(segmentation_metadata["window_hops"]),
        "warmup_hops": int(segmentation_metadata["warmup_hops"]),
        "max_stream_steps": int(segmentation_metadata["max_stream_steps"]),
        "counter_exhausted_window_index": int(segmentation_metadata["counter_exhausted_window_index"]),
        "flush_hops": int(embedding_metadata["flush_hops"]),
        "audio_tail_samples": int(embedding_metadata["audio_tail_samples"]),
        "num_local_speakers": int(segmentation_metadata["num_local_speakers"]),
        "state_size": total_state_size,
        "seg_state_size": seg_state_size,
        "emb_state_size": emb_state_size,
        "num_samples": int(segmentation_metadata["num_samples"]),
        "num_frames": int(segmentation_metadata["num_frames"]),
        "mask_num_frames": int(embedding_metadata["mask_num_frames"]),
        "embedding_dimension": int(
            embedding_metadata["embedding_dimension"]
        ),
        "plda_dimension": int(embedding_metadata["plda_dimension"]),
        "state_fusion": state_fusion,
        "implicit_lstm_zero_state": implicit_lstm_zero_state,
        "exact_cse_removed": exact_cse_removed,
    }
    return merged, metadata


def _make_vbx_conditional_selector(vbx_model: ModelProto) -> tuple[NodeProto, list[TensorProto], list[onnx.ValueInfoProto]]:
    """Build If(use_override) that bypasses VBx completely when override_centroid_weights is active."""
    prefixed_vbx = _prefixed(vbx_model, "vbx_")
    _rename_value(prefixed_vbx, "vbx_train_features", "train_features")
    _rename_value(prefixed_vbx, "vbx_initial_clusters", "initial_clusters")
    _rename_value(prefixed_vbx, "vbx_initial_cluster_ids", "initial_cluster_ids")
    _set_graph_outputs(prefixed_vbx, ["vbx_centroid_weights"])
    _prune_unreachable_nodes(prefixed_vbx)

    outer_initializers = [copy.deepcopy(init) for init in prefixed_vbx.graph.initializer]
    outer_inputs = [copy.deepcopy(inp) for inp in prefixed_vbx.graph.input]

    then_graph = helper.make_graph(
        nodes=[
            helper.make_node(
                "Identity",
                ["override_centroid_weights"],
                ["override_selected_weights"],
                name="select_override_centroid_weights",
            )
        ],
        name="vbx_override_then",
        inputs=[],
        outputs=[
            helper.make_tensor_value_info(
                "override_selected_weights", TensorProto.FLOAT, [None, None]
            )
        ],
    )
    else_graph = helper.make_graph(
        nodes=[copy.deepcopy(n) for n in prefixed_vbx.graph.node],
        name="vbx_compute_else",
        inputs=[],
        outputs=[
            helper.make_tensor_value_info(
                "vbx_centroid_weights", TensorProto.FLOAT, [None, None]
            )
        ],
        value_info=[copy.deepcopy(vi) for vi in prefixed_vbx.graph.value_info],
    )
    if_node = helper.make_node(
        "If",
        ["use_override"],
        ["selected_centroid_weights"],
        name="select_or_run_vbx",
        then_branch=then_graph,
        else_branch=else_graph,
    )
    return if_node, outer_initializers, outer_inputs


def _build_backend(
    vbx: ModelProto,
    clustering: ModelProto,
    reconstruction: ModelProto,
) -> tuple[ModelProto, dict[str, Any]]:
    vbx_metadata = _component_metadata(vbx)
    clustering_metadata = _component_metadata(clustering)
    reconstruction_metadata = _component_metadata(reconstruction)
    merged = _merge_models_no_check(
        _prefixed(clustering, "clustering_"),
        _prefixed(reconstruction, "reconstruction_"),
        [
            (
                "clustering_assignments",
                "reconstruction_assignments",
            )
        ],
    )
    _set_graph_outputs(
        merged,
        [
            "clustering_centroids",
            "reconstruction_regular_diarization",
            "reconstruction_exclusive_diarization",
        ],
    )
    _replace_node_input(
        merged,
        "clustering_centroid_weights",
        "selected_centroid_weights",
    )
    _remove_graph_input(merged, "clustering_centroid_weights")
    _replace_node_input(
        merged,
        "reconstruction_centroid_weights",
        "selected_centroid_weights",
    )
    _remove_graph_input(merged, "reconstruction_centroid_weights")

    renames = {
        "clustering_embeddings": "embeddings",
        "clustering_train_embeddings": "train_embeddings",
        "clustering_inactive_speakers": "inactive_speakers",
        "clustering_constrained": "constrained",
        "reconstruction_segmentations": "segmentations",
        "clustering_centroids": "centroids",
        "reconstruction_regular_diarization": "regular_diarization",
        "reconstruction_exclusive_diarization": "exclusive_diarization",
    }
    for old, new in renames.items():
        _rename_value(merged, old, new)

    vbx_if_node, vbx_initializers, vbx_inputs = _make_vbx_conditional_selector(vbx)
    existing_init_names = {init.name for init in merged.graph.initializer}
    for init in vbx_initializers:
        if init.name not in existing_init_names:
            merged.graph.initializer.append(init)
            existing_init_names.add(init.name)

    existing_inputs = {value.name for value in merged.graph.input}
    extra_inputs = [
        *vbx_inputs,
        helper.make_tensor_value_info(
            "override_centroid_weights", TensorProto.FLOAT, [None, None]
        ),
        helper.make_tensor_value_info("use_override", TensorProto.BOOL, []),
    ]
    for value in extra_inputs:
        if value.name not in existing_inputs:
            merged.graph.input.append(value)
            existing_inputs.add(value.name)

    existing_value_info = {
        value.name for value in merged.graph.value_info
    }
    if "selected_centroid_weights" not in existing_value_info:
        merged.graph.value_info.append(
            helper.make_tensor_value_info(
                "selected_centroid_weights",
                TensorProto.FLOAT,
                [None, None],
            )
        )
    nodes = [vbx_if_node, *merged.graph.node]
    del merged.graph.node[:]
    merged.graph.node.extend(nodes)
    _order_graph_inputs(
        merged,
        [
            "embeddings",
            "train_embeddings",
            "train_features",
            "inactive_speakers",
            "segmentations",
            "initial_clusters",
            "initial_cluster_ids",
            "override_centroid_weights",
            "use_override",
            "constrained",
        ],
    )
    exact_cse_removed = _deduplicate_exact_nodes(merged)
    _prune_unreachable_nodes(merged)
    merged.graph.name = "community1_backend"
    onnx.checker.check_model(onnx.shape_inference.infer_shapes(merged))

    metadata = {
        "component": "backend",
        "pipeline_stage": 2,
        "format_version": 5,
        "model_id": MODEL_ID,
        "merged_components": ["vbx", "clustering", "reconstruction"],
        "host_boundary_before": "ahc_initial_clusters_and_cluster_ids",
        "supports_centroid_weight_override": True,
        "logical_integer_dtype": "int32",
        "output_names": [value.name for value in merged.graph.output],
        "embedding_dimension": int(
            clustering_metadata["embedding_dimension"]
        ),
        "plda_dimension": int(vbx_metadata["plda_dimension"]),
        "fa": float(vbx_metadata["fa"]),
        "fb": float(vbx_metadata["fb"]),
        "ahc_threshold": float(vbx_metadata["ahc_threshold"]),
        "chunk_duration": float(reconstruction_metadata["chunk_duration"]),
        "chunk_step": float(reconstruction_metadata["chunk_step"]),
        "num_frames": int(reconstruction_metadata["num_frames"]),
        "num_local_speakers": int(
            reconstruction_metadata["num_local_speakers"]
        ),
        "receptive_field": reconstruction_metadata["receptive_field"],
        "exact_cse_removed": exact_cse_removed,
    }
    return merged, metadata


def _build_ahc(ahc: ModelProto) -> tuple[ModelProto, dict[str, Any]]:
    ahc_metadata = _component_metadata(ahc)
    prepared = copy.deepcopy(ahc)
    exact_cse_removed = _deduplicate_exact_nodes(prepared)
    _prune_unreachable_nodes(prepared)
    prepared.graph.name = "community1_ahc"
    onnx.checker.check_model(onnx.shape_inference.infer_shapes(prepared))

    metadata = {
        **ahc_metadata,
        "component": "ahc",
        "pipeline_stage": 2,
        "format_version": 5,
        "model_id": MODEL_ID,
        "merged_components": ["ahc"],
        "output_names": [value.name for value in prepared.graph.output],
        "exact_cse_removed": exact_cse_removed,
    }
    return prepared, metadata


def build_merged_models(model_dir: Path) -> dict[str, dict[str, Any]]:
    """Build runtime graphs from the exported split constituents."""
    model_dir = Path(model_dir)
    components = {
        component: _load_component(model_dir, component)
        for component in SPLIT_MODEL_NAMES
    }
    frontend, frontend_metadata = _build_frontend(
        components["segmentation"], components["embedding"]
    )
    backend, backend_metadata = _build_backend(
        components["vbx"],
        components["clustering"],
        components["reconstruction"],
    )

    outputs: dict[str, dict[str, Any]] = {
        "frontend": {
            "path": model_dir / SEGMENTATION_EMBEDDING_MODEL_NAME,
            "metadata": frontend_metadata,
        },
    }
    _stamp_and_save(frontend, outputs["frontend"]["path"], frontend_metadata)

    ahc_split_path = model_dir / OPTIONAL_SPLIT_MODEL_NAMES["ahc"]
    if ahc_split_path.is_file():
        ahc_model, ahc_metadata = _build_ahc(_load_component(model_dir, "ahc"))
        backend_metadata["pipeline_stage"] = 3
        outputs["ahc"] = {
            "path": model_dir / AHC_INITIAL_CLUSTERING_MODEL_NAME,
            "metadata": ahc_metadata,
        }
        _stamp_and_save(ahc_model, outputs["ahc"]["path"], ahc_metadata)

    outputs["backend"] = {
        "path": model_dir / VBX_CLUSTERING_DIARIZATION_MODEL_NAME,
        "metadata": backend_metadata,
    }
    _stamp_and_save(backend, outputs["backend"]["path"], backend_metadata)
    return outputs


def remove_split_models(model_dir: Path) -> list[str]:
    """Remove constituent graphs and their private external-data files."""
    model_dir = Path(model_dir)
    removed: list[str] = []
    for filename in ALL_SPLIT_MODEL_NAMES.values():
        path = model_dir / filename
        if not path.is_file():
            continue
        model = onnx.load(path, load_external_data=False)
        external_locations = {
            entry.value
            for initializer in model.graph.initializer
            if initializer.data_location == TensorProto.EXTERNAL
            for entry in initializer.external_data
            if entry.key == "location"
        }
        path.unlink()
        removed.append(path.name)
        for location in sorted(external_locations):
            external_path = model_dir / location
            if external_path.is_file():
                external_path.unlink()
                removed.append(external_path.name)
        conventional_data_path = path.with_name(path.name + ".data")
        if conventional_data_path.is_file():
            conventional_data_path.unlink()
            removed.append(conventional_data_path.name)
    return removed


if __name__ == "__main__":
    build_merged_models(Path(__file__).resolve().parent / "Pyannote_Community1_ONNX")
