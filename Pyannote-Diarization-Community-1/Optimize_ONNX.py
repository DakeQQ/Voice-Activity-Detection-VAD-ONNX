import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from AHC_Initial_Clustering import deduplicate_subgraph_initializer_names
from Merge_Pyannote_Community1 import remove_split_models
from Optimize_ONNX_Common import (
    atomic_model_path,
    convert_graph_to_fp16,
    preserve_model_properties,
    simplify_onnx,
)
from vad_onnx_metadata import (
    community1_metadata_path,
    export_community1_metadata_carrier,
    parse_community1_metadata,
    read_onnx_metadata,
)


DEFAULT_SOURCE_DIR = SCRIPT_DIR / "Pyannote_Community1_ONNX"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "Pyannote_Community1_Optimized"
MODEL_NAMES = (
    "segmentation_embedding.onnx",
    "vbx_clustering_diarization.onnx",
)
OPTIONAL_MODEL_NAMES = (
    "ahc_initial_clustering.onnx",
)
SOURCE_DIR = DEFAULT_SOURCE_DIR
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
MODELS = MODEL_NAMES
NO_SHAPE_INFER = False
ENABLE_FP16 = True      # Convert internal float compute to FP16.
KEEP_IO_TYPES = False   # FP16 quant: keep FP32 public inputs/outputs (False converts them to FP16).
RTOL = 1e-5
ATOL = 1e-5
FP16_RTOL = 1e-2
FP16_ATOL = 1e-2
FP16_PLDA_ATOL = 7e-2
FP16_OP_BLOCK_LIST = [
    "Range",
    "ScatterElements",
    "ScatterND",
    "Loop",
]  # Ops lacking CPU FP16 kernels or wrapping iterative log-likelihood loops.
FRONTEND_FP32_OVERFLOW_NODES = frozenset({
    # 1) fbank DFT + power spectrum (real^2+imag^2 > 65504 overflow) + 1.19e-7 floor + Log (-inf underflow guard)
    "embedding_/fbank/MatMul",
    "embedding_/fbank/Mul",
    "embedding_/fbank/Reshape_1",
    "embedding_/fbank/ReduceSum",
    "embedding_/fbank/MatMul_1",
    "embedding_/fbank/Clip",
    "embedding_/fbank/Log",
    # 2) SincNet 48,000-sample waveform InstanceNorm (48k-sum overflow + 1e-5 eps) -> shape views -> 251-tap Sinc Conv
    "segmentation_/valid_gate/branch/sincnet/wav_norm1d/InstanceNormalization",
    "segmentation_/valid_gate/branch/sincnet/Slice",
    "segmentation_/valid_gate/branch/sincnet/Reshape",
    "segmentation_/valid_gate/branch/sincnet/Transpose",
    "segmentation_/valid_gate/branch/sincnet/Unsqueeze_4",
    "segmentation_/valid_gate/branch/sincnet/Conv",
    # 3) Zero-weight StatsPool mean/variance reduction (+1e-8 0/0=NaN guard & >65504 sum-of-squares overflow guard; 5.24MB Gemm runs in f16)
    "embedding_ReduceSum_1444",
    "embedding_Slice_1457",
    "embedding_Slice_1478",
    "embedding_Slice_1499",
    "embedding_Mul_1513",
    "embedding_MatMul_1447",
    "embedding_Add_1446",
    "embedding_ReduceSum_1514",
    "embedding_Div_1515",
    "embedding_Div_1448",
    "embedding_Sub_1516",
    "embedding_Slice_1466",
    "embedding_Slice_1487",
    "embedding_Slice_1508",
    "embedding_Greater_1518",
    "embedding_Sub_1467",
    "embedding_Sub_1488",
    "embedding_Sub_1509",
    "embedding_Where_1519",
    "embedding_Mul_1468",
    "embedding_Mul_1489",
    "embedding_Mul_1510",
    "embedding_MatMul_1469",
    "embedding_MatMul_1490",
    "embedding_MatMul_1511",
    "embedding_Concat_1512",
    "embedding_Div_1520",
    "embedding_Sqrt_1521",
    "embedding_Concat_1522",
    # 4) Ill-conditioned PLDA L2-whitening + ~25x singular-value projection (0.09 MiB; +0 net Casts on keep_io=True)
    "embedding_Sub_1548",
    "embedding_ReduceL2_1550",
    "embedding_Greater_1552",
    "embedding_Where_1553",
    "embedding_Div_1554",
    "embedding_Gemm_1555",
    "embedding_ReduceL2_1557",
    "embedding_Greater_1559",
    "embedding_Where_1560",
    "embedding_Div_1561",
    "embedding_Gemm_1562",
})
CPU_FP16_DISABLED_OPTIMIZERS = [  # Mixed FP16/FP32 LSTM graphs crash without these; pure FP32 uses full ORT optimization.
    "MatMulAddFusion",
    "NchwcTransformer",
    "ConvAddActivationFusion",
    "MatmulTransposeFusion",
]
METADATA_KEY = "pyannote.community1"
_ORT_AUDIO_DTYPES = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(int16)": np.int16,
}
_ORT_TENSOR_DTYPES = {
    **_ORT_AUDIO_DTYPES,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_,
}


def _iter_all_graphs(graph: onnx.GraphProto):
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from _iter_all_graphs(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    yield from _iter_all_graphs(child)


def model_has_internal_float16(path: Path) -> bool:
    fp16_type = onnx.TensorProto.FLOAT16
    model = onnx.load(path, load_external_data=False)
    for g in _iter_all_graphs(model.graph):
        for init in g.initializer:
            if init.data_type == fp16_type:
                return True
        for collection in (g.input, g.output, g.value_info):
            for vi in collection:
                if vi.type.tensor_type.elem_type == fp16_type:
                    return True
        for node in g.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == fp16_type:
                    return True
                if attr.type == onnx.AttributeProto.TENSORS and any(
                    tensor.data_type == fp16_type for tensor in attr.tensors
                ):
                    return True
    return False


def read_component_metadata(path: Path) -> dict:
    model = onnx.load(path, load_external_data=False)
    metadata = {item.key: item.value for item in model.metadata_props}
    raw = metadata.get(METADATA_KEY)
    if raw is None:
        raise ValueError(
            f"{path} has no {METADATA_KEY!r} metadata. Re-export the model first."
        )
    return json.loads(raw)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_statistics(path: Path) -> dict:
    model = onnx.load(path, load_external_data=False)
    operators: Counter[str] = Counter()
    for g in _iter_all_graphs(model.graph):
        operators.update(node.op_type for node in g.node)
    return {
        "node_count": sum(operators.values()),
        "top_level_node_count": len(model.graph.node),
        "initializer_count": len(model.graph.initializer),
        "operator_histogram": dict(sorted(operators.items())),
    }


def publish_metadata_carrier(source_dir: Path, output_dir: Path) -> Path:
    source_metadata_path = community1_metadata_path(source_dir)
    if not source_metadata_path.is_file():
        raise FileNotFoundError(
            f"Required Community-1 metadata model not found: {source_metadata_path}"
        )
    manifest = parse_community1_metadata(
        read_onnx_metadata(source_metadata_path)
    )
    for details in manifest["models"].values():
        model_path = output_dir / details["file"]
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Optimized Community-1 model not found: {model_path}"
            )
        details["sha256"] = sha256(model_path)
        details["graph"] = graph_statistics(model_path)
        component_metadata = read_component_metadata(model_path)
        if component_metadata["component"] == "frontend":
            manifest["input_dtype"] = component_metadata["input_dtype"]

    metadata_path = community1_metadata_path(output_dir)
    export_community1_metadata_carrier(
        metadata_path,
        manifest,
        producer="Optimize_ONNX.py",
    )
    (output_dir / "community1_onnx.json").unlink(missing_ok=True)
    return metadata_path


def _subgraph_free_vars(graph: onnx.GraphProto) -> set[str]:
    local_defs = (
        {v.name for v in graph.input}
        | {v.name for v in graph.initializer}
        | {o for n in graph.node for o in n.output if o}
    )
    used: set[str] = set()
    for node in graph.node:
        for inp in node.input:
            if inp and inp not in local_defs:
                used.add(inp)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                used.update(_subgraph_free_vars(attr.g) - local_defs)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    used.update(_subgraph_free_vars(child) - local_defs)
    for out in graph.output:
        if out.name and out.name not in local_defs:
            used.add(out.name)
    return used


def _prepare_frontend_counter(
    model: onnx.ModelProto, keep_io_types: bool
) -> set[str]:
    input_names = {item.name for item in model.graph.input}
    if "state_in" not in input_names:
        return set()

    if not keep_io_types:
        fp16_horizon = int(2 / np.finfo(np.float16).eps)
        for init in model.graph.initializer:
            if init.name == "segmentation_/Constant_26_output_0":
                arr = onnx.numpy_helper.to_array(init)
                init.CopyFrom(
                    onnx.numpy_helper.from_array(
                        np.asarray(fp16_horizon, dtype=arr.dtype), init.name
                    )
                )
            elif init.name == "segmentation_/Constant_31_output_0":
                arr = onnx.numpy_helper.to_array(init)
                init.CopyFrom(
                    onnx.numpy_helper.from_array(
                        np.asarray(float(fp16_horizon), dtype=arr.dtype),
                        init.name,
                    )
                )
        return set()

    # keep_io_types=True: keep slots 0..1 (step counter + raw waveform ring) and zero-weight waveform views in FP32
    # so FP32 waveform_hop feeds fbank/MatMul and wav_norm1d directly without an f32->f16->f32 Cast round-trip,
    # while all remaining state elements (CMN + 36 ResNet delay lines) run in FP16 with 0 per-slice Casts.
    split_node = next(
        node for node in model.graph.node if node.name == "split_frontend_state"
    )
    concat_node = next(
        node for node in model.graph.node if node.name == "concat_frontend_state"
    )
    lengths_init = next(
        init
        for init in model.graph.initializer
        if init.name == split_node.input[1]
    )
    lengths = onnx.numpy_helper.to_array(lengths_init).copy()
    fp32_split_count = 2
    fp32_concat_count = 3
    prefix_len = int(lengths[:fp32_split_count].sum())
    total_len = int(lengths.sum())

    c_zero = "__st_c0_i64"
    c_one = "__st_c1_i64"
    c_mid = "__st_cmid_i64"
    c_end = "__st_cend_i64"
    len_fp32_name = "frontend_fp32_state_split_lengths"
    len_fp16_name = "frontend_fp16_state_split_lengths"
    model.graph.initializer.extend([
        onnx.numpy_helper.from_array(np.asarray([0], dtype=np.int64), c_zero),
        onnx.numpy_helper.from_array(np.asarray([1], dtype=np.int64), c_one),
        onnx.numpy_helper.from_array(
            np.asarray([prefix_len], dtype=np.int64), c_mid
        ),
        onnx.numpy_helper.from_array(
            np.asarray([total_len], dtype=np.int64), c_end
        ),
        onnx.numpy_helper.from_array(
            lengths[:fp32_split_count].astype(np.int64), len_fp32_name
        ),
        onnx.numpy_helper.from_array(
            lengths[fp32_split_count:].astype(np.int64), len_fp16_name
        ),
    ])
    model.graph.initializer.remove(lengths_init)

    slice_prefix = onnx.helper.make_node(
        "Slice",
        ["state_in", c_zero, c_mid, c_one, c_one],
        ["__state_in_fp32"],
        name="segmentation_/Slice_state_fp32",
    )
    slice_rest = onnx.helper.make_node(
        "Slice",
        ["state_in", c_mid, c_end, c_one, c_one],
        ["__state_rest_in"],
        name="Slice_rest_state_in",
    )
    split_fp32 = onnx.helper.make_node(
        "Split",
        ["__state_in_fp32", len_fp32_name],
        list(split_node.output[:fp32_split_count]),
        name="segmentation_/split_state_fp32",
        axis=1,
    )
    split_fp16 = onnx.helper.make_node(
        "Split",
        ["__state_rest_in", len_fp16_name],
        list(split_node.output[fp32_split_count:]),
        name="split_frontend_state",
        axis=1,
    )

    concat_fp32 = onnx.helper.make_node(
        "Concat",
        list(concat_node.input[:fp32_concat_count]),
        ["__state_out_fp32"],
        name="segmentation_/concat_state_fp32",
        axis=1,
    )
    concat_fp16 = onnx.helper.make_node(
        "Concat",
        list(concat_node.input[fp32_concat_count:]),
        ["__state_rest_out"],
        name="concat_frontend_state",
        axis=1,
    )
    concat_out = onnx.helper.make_node(
        "Concat",
        ["__state_out_fp32", "__state_rest_out"],
        ["state_out"],
        name="segmentation_/Concat_state_out",
        axis=1,
    )

    rewritten_nodes: list[onnx.NodeProto] = []
    for node in model.graph.node:
        if node.name == "split_frontend_state":
            rewritten_nodes.extend(
                [slice_prefix, slice_rest, split_fp32, split_fp16]
            )
        elif node.name == "concat_frontend_state":
            rewritten_nodes.extend([concat_fp32, concat_fp16, concat_out])
        else:
            rewritten_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)

    key_views = {
        "segmentation_waveform_with_tail",
        "embedding_/fbank/Slice",
        "embedding_/fbank/Slice_1",
        "embedding_/fbank/Slice_2_output_0",
        "embedding_/fbank/Concat",
    }
    for node in model.graph.node:
        if node.name.startswith("segmentation_/") and node.op_type != "If":
            key_views.add(node.name)
    return key_views


_NP_DTYPE_FOR_ONNX_ELEM = {
    onnx.TensorProto.FLOAT: np.float32,
    onnx.TensorProto.FLOAT16: np.float16,
    onnx.TensorProto.DOUBLE: np.float64,
    onnx.TensorProto.INT32: np.int32,
    onnx.TensorProto.INT64: np.int64,
    onnx.TensorProto.INT16: np.int16,
    onnx.TensorProto.INT8: np.int8,
    onnx.TensorProto.UINT8: np.uint8,
    onnx.TensorProto.BOOL: np.bool_,
}
_SYMBOLIC_REDUCE_STANDIN_OPS = frozenset({
    "ReduceMax",
    "ReduceMin",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
})


def _make_typed_dummy_branch(
    branch_name: str,
    prefix: str,
    out_vis: list[onnx.ValueInfoProto],
) -> onnx.GraphProto:
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    outputs: list[onnx.ValueInfoProto] = []
    sym_dim_tensors: dict[str, str] = {}
    anon_counter = 0

    for out_idx, vi in enumerate(out_vis):
        tt = vi.type.tensor_type
        np_dtype = _NP_DTYPE_FOR_ONNX_ELEM[tt.elem_type]
        out_name = f"{prefix}_out_{out_idx}"
        out_vi = onnx.ValueInfoProto()
        out_vi.CopyFrom(vi)
        out_vi.name = out_name
        outputs.append(out_vi)

        val_name = f"{prefix}_val_{out_idx}"
        inits.append(
            onnx.numpy_helper.from_array(np.zeros((1,), dtype=np_dtype), val_name)
        )
        dims = list(tt.shape.dim)
        has_dynamic = any(not d.HasField("dim_value") for d in dims)
        if not dims:
            rs_sh = f"{prefix}_scalar_sh_{out_idx}"
            inits.append(
                onnx.numpy_helper.from_array(np.asarray([], dtype=np.int64), rs_sh)
            )
            nodes.append(
                onnx.helper.make_node(
                    "Reshape", [val_name, rs_sh], [out_name], name=f"{prefix}_rs_{out_idx}"
                )
            )
        elif not has_dynamic:
            shape = tuple(int(d.dim_value) for d in dims)
            sh_name = f"{prefix}_sh_{out_idx}"
            inits.append(
                onnx.numpy_helper.from_array(np.asarray(shape, dtype=np.int64), sh_name)
            )
            nodes.append(
                onnx.helper.make_node(
                    "Expand", [val_name, sh_name], [out_name], name=f"{prefix}_exp_{out_idx}"
                )
            )
        else:
            dim_parts: list[str] = []
            for d_i, d in enumerate(dims):
                if d.HasField("dim_value"):
                    part_name = f"{prefix}_d_{out_idx}_{d_i}"
                    inits.append(
                        onnx.numpy_helper.from_array(
                            np.asarray([int(d.dim_value)], dtype=np.int64), part_name
                        )
                    )
                    dim_parts.append(part_name)
                else:
                    has_param = d.HasField("dim_param") and bool(d.dim_param)
                    key = d.dim_param if has_param else f"__anon_{anon_counter}"
                    if not has_param:
                        anon_counter += 1
                    if key not in sym_dim_tensors:
                        sym_id = len(sym_dim_tensors)
                        seed_name = f"{prefix}_nz_seed_{sym_id}"
                        nz_out = f"{prefix}_nz_{sym_id}"
                        sh_out = f"{prefix}_nz_sh_{sym_id}"
                        idx_name = f"{prefix}_nz_idx_{sym_id}"
                        sym_1d = f"{prefix}_sym1d_{sym_id}"
                        inits.append(
                            onnx.numpy_helper.from_array(
                                np.asarray([1], dtype=np.int32), seed_name
                            )
                        )
                        inits.append(
                            onnx.numpy_helper.from_array(
                                np.asarray([1], dtype=np.int64), idx_name
                            )
                        )
                        nodes.append(
                            onnx.helper.make_node(
                                "NonZero",
                                [seed_name],
                                [nz_out],
                                name=f"{prefix}_nznode_{sym_id}",
                            )
                        )
                        nodes.append(
                            onnx.helper.make_node(
                                "Shape",
                                [nz_out],
                                [sh_out],
                                name=f"{prefix}_shnode_{sym_id}",
                            )
                        )
                        nodes.append(
                            onnx.helper.make_node(
                                "Gather",
                                [sh_out, idx_name],
                                [sym_1d],
                                name=f"{prefix}_gnode_{sym_id}",
                                axis=0,
                            )
                        )
                        sym_dim_tensors[key] = sym_1d
                    dim_parts.append(sym_dim_tensors[key])
            if len(dim_parts) == 1:
                shape_1d = dim_parts[0]
            else:
                shape_1d = f"{prefix}_catsh_{out_idx}"
                nodes.append(
                    onnx.helper.make_node(
                        "Concat",
                        dim_parts,
                        [shape_1d],
                        name=f"{prefix}_cat_{out_idx}",
                        axis=0,
                    )
                )
            nodes.append(
                onnx.helper.make_node(
                    "Expand",
                    [val_name, shape_1d],
                    [out_name],
                    name=f"{prefix}_exp_{out_idx}",
                )
            )
    return onnx.helper.make_graph(
        nodes, branch_name, [], outputs, initializer=inits
    )


def _cleanup_post_restore_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    inferred = onnx.shape_inference.infer_shapes(
        model, strict_mode=True, check_type=True
    )

    def _clean_graph_casts(
        graph: onnx.GraphProto, inherited_types: dict[str, int]
    ) -> None:
        local_types = dict(inherited_types)
        for collection in (graph.input, graph.output, graph.value_info):
            for item in collection:
                local_types[item.name] = item.type.tensor_type.elem_type
        for init in graph.initializer:
            local_types[init.name] = init.data_type

        local_outputs = {item.name for item in graph.output}
        seen_casts: dict[tuple[str, int | None], str] = {}
        for node in list(graph.node):
            if (
                node.op_type == "Cast"
                and len(node.input) == 1
                and len(node.output) == 1
            ):
                to_types = [
                    onnx.helper.get_attribute_value(attr)
                    for attr in node.attribute
                    if attr.name == "to"
                ]
                target_type = to_types[0] if to_types else None
                cast_key = (node.input[0], target_type)
                if cast_key in seen_casts and node.output[0] not in local_outputs:
                    canonical = seen_casts[cast_key]
                    for g in _iter_all_graphs(graph):
                        for consumer in g.node:
                            for idx, inp in enumerate(consumer.input):
                                if inp == node.output[0]:
                                    consumer.input[idx] = canonical
                    graph.node.remove(node)
                else:
                    seen_casts[cast_key] = node.output[0]

        changed = True
        while changed:
            changed = False
            used_in_scope = set(local_outputs)
            for g in _iter_all_graphs(graph):
                for n in g.node:
                    used_in_scope.update(inp for inp in n.input if inp)
                used_in_scope.update(out.name for out in g.output if out.name)

            for node in list(graph.node):
                if node.op_type != "Cast" or not node.input or not node.output:
                    continue
                src_name, dst_name = node.input[0], node.output[0]
                if dst_name not in used_in_scope:
                    graph.node.remove(node)
                    changed = True
                    continue
                to_types = [
                    onnx.helper.get_attribute_value(attr)
                    for attr in node.attribute
                    if attr.name == "to"
                ]
                target_type = to_types[0] if to_types else None
                src_type = local_types.get(src_name)
                if (
                    src_type is not None
                    and src_type != onnx.TensorProto.UNDEFINED
                    and src_type == target_type
                    and dst_name not in local_outputs
                ):
                    for g in _iter_all_graphs(graph):
                        for consumer in g.node:
                            for idx, inp in enumerate(consumer.input):
                                if inp == dst_name:
                                    consumer.input[idx] = src_name
                    graph.node.remove(node)
                    changed = True

        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    _clean_graph_casts(attr.g, local_types)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for child in attr.graphs:
                        _clean_graph_casts(child, local_types)

    _clean_graph_casts(inferred.graph, {})
    for g in _iter_all_graphs(inferred.graph):
        del g.value_info[:]
    inferred = onnx.shape_inference.infer_shapes(
        inferred, strict_mode=True, check_type=True
    )
    for g in _iter_all_graphs(inferred.graph):
        local_live = (
            {item.name for item in g.input}
            | {item.name for item in g.output}
            | {item.name for item in g.initializer}
            | {out for n in g.node for out in n.output if out}
            | {inp for n in g.node for inp in n.input if inp}
        )
        kept_vi = [vi for vi in g.value_info if vi.name in local_live]
        del g.value_info[:]
        g.value_info.extend(kept_vi)
    onnx.checker.check_model(inferred, full_check=True)
    return inferred


def _convert_subgraph_branch_to_fp16(
    branch_graph: onnx.GraphProto,
    if_outputs: list[str],
    opset_imports,
    ir_version: int,
    outer_vi_map: dict[str, onnx.ValueInfoProto],
    op_block_list: list[str],
    node_block_set: set[str],
) -> onnx.GraphProto:
    from Optimize_ONNX_Common import deduplicate_node_names
    from onnxruntime.transformers.onnx_model import OnnxModel

    free_vars = sorted(_subgraph_free_vars(branch_graph))
    orig_input_names = {item.name for item in branch_graph.input}
    temp_graph = onnx.GraphProto()
    temp_graph.CopyFrom(branch_graph)

    keep_fp32_io: list[str] = [
        b_out.name
        for if_out, b_out in zip(if_outputs, branch_graph.output)
        if if_out in outer_vi_map
        and outer_vi_map[if_out].type.tensor_type.elem_type
        == onnx.TensorProto.FLOAT
    ]
    for fv in free_vars:
        vi = onnx.ValueInfoProto()
        vi.CopyFrom(outer_vi_map[fv])
        if vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
            keep_fp32_io.append(fv)
        elif vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        vi.name = fv
        temp_graph.input.append(vi)

    sub_model = onnx.helper.make_model(
        temp_graph, opset_imports=list(opset_imports)
    )
    sub_model.ir_version = ir_version
    sub_model = onnx.shape_inference.infer_shapes(
        sub_model, strict_mode=True, check_type=True
    )

    local_blocks = [
        n.name for n in sub_model.graph.node if n.name in node_block_set
    ]
    op_block_set = set(op_block_list)
    blocked_init_names = {
        inp
        for n in sub_model.graph.node
        if n.name in node_block_set or n.op_type in op_block_set
        for inp in n.input
    }
    blocked_inits: dict[str, onnx.TensorProto] = {}
    for init in sub_model.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT and init.name in blocked_init_names:
            clone = onnx.TensorProto()
            clone.CopyFrom(init)
            blocked_inits[init.name] = clone

    saved_reduce: dict[str, str] = {}
    for node in sub_model.graph.node:
        if node.op_type in _SYMBOLIC_REDUCE_STANDIN_OPS:
            saved_reduce[node.name] = node.op_type
            node.op_type = "ReduceMean"

    wrapped = OnnxModel(sub_model)
    wrapped.convert_float_to_float16(
        keep_io_types=keep_fp32_io if keep_fp32_io else False,
        force_fp16_initializers=True,
        use_symbolic_shape_infer=False,
        max_finite_val=32767.0,
        min_positive_val=1e-7,
        op_block_list=op_block_list,
        node_block_list=local_blocks,
    )
    deduplicate_node_names(wrapped.model.graph)
    wrapped.topological_sort()
    conv = wrapped.model

    for node in conv.graph.node:
        orig_op = saved_reduce.get(node.name)
        if orig_op is not None:
            node.op_type = orig_op

    local_block_set = set(local_blocks)
    init_map = {init.name: init for init in conv.graph.initializer}
    for init in list(conv.graph.initializer):
        orig = blocked_inits.get(init.name)
        if orig is None:
            continue
        consumers = [
            (n, idx)
            for n in conv.graph.node
            for idx, nm in enumerate(n.input)
            if nm == init.name
        ]
        safe = [
            (n, idx)
            for n, idx in consumers
            if n.name in local_block_set
            or n.op_type in op_block_set
            or (
                n.op_type == "Cast"
                and any(
                    a.name == "to"
                    and onnx.helper.get_attribute_value(a) == onnx.TensorProto.FLOAT
                    for a in n.attribute
                )
            )
        ]
        if len(safe) == len(consumers):
            init.CopyFrom(orig)
            continue
        alias = f"{init.name}_fp32_blocked"
        suffix = 1
        while alias in init_map:
            alias = f"{init.name}_fp32_blocked_{suffix}"
            suffix += 1
        clone = onnx.TensorProto()
        clone.CopyFrom(orig)
        clone.name = alias
        conv.graph.initializer.append(clone)
        init_map[alias] = clone
        for n, idx in safe:
            n.input[idx] = alias

    fp16_down = {
        n.output[0]: n.input[0]
        for n in conv.graph.node
        if n.op_type == "Cast"
        and n.input
        and n.output
        and any(
            a.name == "to"
            and onnx.helper.get_attribute_value(a) == onnx.TensorProto.FLOAT16
            for a in n.attribute
        )
    }
    for n in conv.graph.node:
        if (
            n.op_type == "Cast"
            and n.name in local_block_set
            and n.input
            and n.input[0] in fp16_down
        ):
            n.input[0] = fp16_down[n.input[0]]

    conv = _cleanup_post_restore_graph(conv)
    kept_inputs = [v for v in conv.graph.input if v.name in orig_input_names]
    del conv.graph.input[:]
    conv.graph.input.extend(kept_inputs)
    return conv.graph


def convert_model_to_fp16(path: Path) -> None:
    model = onnx.load(path, load_external_data=True)
    deduplicate_subgraph_initializer_names(model)
    input_names = {item.name for item in model.graph.input}
    is_frontend = "state_in" in input_names

    fp32_key_nodes = _prepare_frontend_counter(
        model, keep_io_types=KEEP_IO_TYPES
    )
    model = onnx.shape_inference.infer_shapes(
        model, strict_mode=True, check_type=True
    )
    vi_by_name: dict[str, onnx.ValueInfoProto] = {}
    for collection in (model.graph.input, model.graph.value_info, model.graph.output):
        for vi in collection:
            vi_by_name[vi.name] = vi
    for init in model.graph.initializer:
        vi_by_name[init.name] = onnx.helper.make_tensor_value_info(
            init.name, init.data_type, list(init.dims)
        )

    fp32_scopes: tuple[str, ...] = ()
    if is_frontend:
        fp32_key_nodes.update(FRONTEND_FP32_OVERFLOW_NODES)
    elif "use_override" in input_names:
        fp32_key_nodes.update({
            "reconstruction_/Cast",
            "reconstruction_/Sub",
            "reconstruction_/Mul_1",
            "reconstruction_/Add_1",
            "reconstruction_/Round_1",
            "reconstruction_/Cast_6",
            "reconstruction_/Mul",
            "reconstruction_/Round",
            "reconstruction_/Cast_5",
            "reconstruction_/ConstantOfShape_1",
            "reconstruction_/ConstantOfShape_3",
            "reconstruction_/Cast_10",
            "reconstruction_/Add_3",
            "reconstruction_/Mul_2",
            "reconstruction_/Sub_1",
            "reconstruction_/TopK",
        })
    elif "threshold" in input_names:
        fp32_key_nodes.add("/Equal")
    fp32_frontend_nodes = fp32_key_nodes

    inf_initializers: dict[str, np.ndarray] = {}
    for init in model.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT:
            arr = onnx.numpy_helper.to_array(init)
            if np.isinf(arr).any():
                inf_initializers[init.name] = arr.copy()

    subgraph_refs: set[str] = set()
    saved_control_nodes: dict[str, tuple[onnx.NodeProto, list[str], str]] = {}
    saved_frontend_ifs: dict[str, tuple[str, dict[str, onnx.GraphProto]]] = {}
    saved_reduce_ops: dict[str, str] = {}
    init_names = {init.name for init in model.graph.initializer}
    new_top_nodes: list[onnx.NodeProto] = []
    temp_init_names: set[str] = set()
    shared_zero = ""
    shared_true = ""

    for ctrl_idx, node in enumerate(model.graph.node):
        if node.op_type in _SYMBOLIC_REDUCE_STANDIN_OPS:
            saved_reduce_ops[node.name] = node.op_type
            node.op_type = "ReduceMean"
        node_refs: set[str] = set()
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                node_refs.update(_subgraph_free_vars(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    node_refs.update(_subgraph_free_vars(child))
        if not node_refs:
            new_top_nodes.append(node)
            continue

        if is_frontend and node.op_type == "If":
            # Convert both top-level free-vars and If branches to FP16 (only overflow-guard ops inside branches use FP32).
            branches: dict[str, onnx.GraphProto] = {}
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    g_copy = onnx.GraphProto()
                    g_copy.CopyFrom(attr.g)
                    branches[attr.name] = g_copy
            extra_deps = sorted(node_refs - init_names - set(node.input))
            cond_name = node.input[0]
            pfx = f"__if_ord_{ctrl_idx}"
            if extra_deps:
                if "__if_ord_neg1_i64" not in temp_init_names:
                    model.graph.initializer.append(
                        onnx.numpy_helper.from_array(
                            np.asarray(-1, dtype=np.int64), "__if_ord_neg1_i64"
                        )
                    )
                    temp_init_names.add("__if_ord_neg1_i64")
                for dep_idx, dep in enumerate(extra_deps):
                    sh_out = f"{pfx}_sh_{dep_idx}"
                    sz_out = f"{pfx}_sz_{dep_idx}"
                    gt_out = f"{pfx}_gt_{dep_idx}"
                    and_out = f"{pfx}_and_{dep_idx}"
                    new_top_nodes.extend([
                        onnx.helper.make_node(
                            "Shape", [dep], [sh_out], name=f"{pfx}_shn_{dep_idx}"
                        ),
                        onnx.helper.make_node(
                            "Size", [sh_out], [sz_out], name=f"{pfx}_szn_{dep_idx}"
                        ),
                        onnx.helper.make_node(
                            "Greater",
                            [sz_out, "__if_ord_neg1_i64"],
                            [gt_out],
                            name=f"{pfx}_gtn_{dep_idx}",
                        ),
                        onnx.helper.make_node(
                            "And",
                            [cond_name, gt_out],
                            [and_out],
                            name=f"{pfx}_andn_{dep_idx}",
                        ),
                    ])
                    cond_name = and_out
            out_vis = [vi_by_name[o] for o in node.output]
            then_dummy = _make_typed_dummy_branch(f"{pfx}_then", f"{pfx}_t", out_vis)
            else_dummy = _make_typed_dummy_branch(f"{pfx}_else", f"{pfx}_e", out_vis)
            new_top_nodes.append(
                onnx.helper.make_node(
                    "If",
                    [cond_name],
                    list(node.output),
                    name=node.name,
                    then_branch=then_dummy,
                    else_branch=else_dummy,
                )
            )
            saved_frontend_ifs[node.name] = (node.input[0], branches)
            continue

        subgraph_refs.update(node_refs)
        clone_ctrl = onnx.NodeProto()
        clone_ctrl.CopyFrom(node)
        orig_inputs = [inp for inp in node.input if inp]
        extra_deps = sorted(node_refs - init_names - set(orig_inputs))
        pfx = f"__ctrl_anchor_{ctrl_idx}"
        if "__ctrl_anchor_zero_i64" not in temp_init_names:
            shared_zero = "__ctrl_anchor_zero_i64"
            shared_true = "__ctrl_anchor_true_bool"
            model.graph.initializer.append(
                onnx.numpy_helper.from_array(np.asarray(0, dtype=np.int64), shared_zero)
            )
            model.graph.initializer.append(
                onnx.numpy_helper.from_array(np.asarray(True, dtype=np.bool_), shared_true)
            )
            temp_init_names.update({shared_zero, shared_true})

        carried_inputs = [shared_true, *orig_inputs, *extra_deps]
        body_inputs = [
            onnx.helper.make_tensor_value_info(f"{pfx}_iter", onnx.TensorProto.INT64, []),
            onnx.helper.make_tensor_value_info(f"{pfx}_cond_in", onnx.TensorProto.BOOL, []),
        ]
        body_outputs = [
            onnx.helper.make_tensor_value_info(f"{pfx}_cond_out", onnx.TensorProto.BOOL, []),
        ]
        body_nodes = [
            onnx.helper.make_node(
                "Identity", [f"{pfx}_cond_in"], [f"{pfx}_cond_out"], name=f"{pfx}_id_cond"
            ),
        ]
        loop_outputs = []
        for k, cin in enumerate(carried_inputs):
            b_in_name = f"{pfx}_bin_{k}"
            b_out_name = f"{pfx}_bout_{k}"
            l_out_name = f"{pfx}_lout_{k}"
            if k == 0:
                c_vi = onnx.helper.make_tensor_value_info(
                    b_in_name, onnx.TensorProto.BOOL, []
                )
            else:
                c_vi = onnx.ValueInfoProto()
                c_vi.CopyFrom(vi_by_name[cin])
                c_vi.name = b_in_name
            c_out_vi = onnx.ValueInfoProto()
            c_out_vi.CopyFrom(c_vi)
            c_out_vi.name = b_out_name
            body_inputs.append(c_vi)
            body_outputs.append(c_out_vi)
            body_nodes.append(
                onnx.helper.make_node("Identity", [b_in_name], [b_out_name], name=f"{pfx}_id_{k}")
            )
            loop_outputs.append(l_out_name)

        loop_name = f"{pfx}_dep_loop"
        loop_body = onnx.helper.make_graph(
            body_nodes, f"{pfx}_loop_body", body_inputs, body_outputs
        )
        anchor_loop = onnx.helper.make_node(
            "Loop",
            [shared_zero, shared_true, *carried_inputs],
            loop_outputs,
            name=loop_name,
            body=loop_body,
        )
        out_vis = [vi_by_name[o] for o in node.output]
        then_g = _make_typed_dummy_branch(f"{pfx}_then", f"{pfx}_t", out_vis)
        else_g = _make_typed_dummy_branch(f"{pfx}_else", f"{pfx}_e", out_vis)
        anchor_if = onnx.helper.make_node(
            "If",
            [loop_outputs[0]],
            list(node.output),
            name=node.name,
            then_branch=then_g,
            else_branch=else_g,
        )
        saved_control_nodes[node.name] = (clone_ctrl, extra_deps, loop_name)
        new_top_nodes.extend([anchor_loop, anchor_if])

    del model.graph.node[:]
    model.graph.node.extend(new_top_nodes)

    effective_op_blocks = (
        list(FP16_OP_BLOCK_LIST)
        if is_frontend
        else [*FP16_OP_BLOCK_LIST, "If"]
    )
    anchor_loop_names = {entry[2] for entry in saved_control_nodes.values()}
    node_block_list = [
        node.name
        for node in model.graph.node
        if node.name in fp32_frontend_nodes
        or node.name in saved_control_nodes
        or node.name in anchor_loop_names
        or any(scope in node.name for scope in fp32_scopes)
        or any(out in subgraph_refs for out in node.output)
    ]
    blocked_initializer_names = (
        {
            input_name
            for node in model.graph.node
            if node.name in node_block_list or node.op_type in effective_op_blocks
            for input_name in node.input
        }
        | subgraph_refs
    )
    blocked_initializers = {}
    for initializer in model.graph.initializer:
        if (
            initializer.data_type != onnx.TensorProto.FLOAT
            or initializer.name not in blocked_initializer_names
        ):
            continue
        clone = onnx.TensorProto()
        clone.CopyFrom(initializer)
        blocked_initializers[initializer.name] = clone
    blocked_constants = {}
    for node in model.graph.node:
        if node.op_type != "Constant" or node.name not in node_block_list:
            continue
        attributes = []
        for attribute in node.attribute:
            clone = onnx.AttributeProto()
            clone.CopyFrom(attribute)
            attributes.append(clone)
        blocked_constants[node.name] = attributes
    model, _ = convert_graph_to_fp16(
        model,
        force_fp16_initializers=True,
        op_block_list=effective_op_blocks,
        node_block_list=node_block_list,
        keep_io_types=KEEP_IO_TYPES,
    )
    loop_by_name = {
        node.name: node
        for node in model.graph.node
        if node.name in anchor_loop_names
    }
    restored_nodes: list[onnx.NodeProto] = []
    for node in model.graph.node:
        if node.name in anchor_loop_names or node.name.startswith("__if_ord_"):
            continue
        saved = saved_control_nodes.get(node.name)
        if saved is not None:
            orig_ctrl, extra_deps, loop_name = saved
            loop_node = loop_by_name[loop_name]
            nonempty_positions = [
                idx for idx, val in enumerate(orig_ctrl.input) if val
            ]
            base_nonempty = len(nonempty_positions)
            new_orig_nonempty = list(loop_node.input[3 : 3 + base_nonempty])
            new_extra_deps = list(loop_node.input[3 + base_nonempty :])
            for pos, updated_inp in zip(nonempty_positions, new_orig_nonempty):
                orig_ctrl.input[pos] = updated_inp
            for out_i in range(len(orig_ctrl.output)):
                orig_ctrl.output[out_i] = node.output[out_i]
            remap = {
                old: new
                for old, new in zip(extra_deps, new_extra_deps)
                if old != new
            }
            if remap:
                for attr in orig_ctrl.attribute:
                    sub_graphs = (
                        [attr.g]
                        if attr.type == onnx.AttributeProto.GRAPH
                        else list(attr.graphs)
                        if attr.type == onnx.AttributeProto.GRAPHS
                        else []
                    )
                    for sg in sub_graphs:
                        for g in _iter_all_graphs(sg):
                            for sn in g.node:
                                for ii, nm in enumerate(sn.input):
                                    if nm in remap:
                                        sn.input[ii] = remap[nm]
            restored_nodes.append(orig_ctrl)
        else:
            orig_op = saved_reduce_ops.get(node.name)
            if orig_op is not None:
                node.op_type = orig_op
            restored_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(restored_nodes)
    if temp_init_names:
        kept_inits = [
            init for init in model.graph.initializer if init.name not in temp_init_names
        ]
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept_inits)

    blocked_node_names = set(node_block_list)
    initializer_by_name = {
        initializer.name: initializer for initializer in model.graph.initializer
    }
    for initializer in list(model.graph.initializer):
        original = blocked_initializers.get(initializer.name)
        if original is None:
            orig_inf = inf_initializers.get(initializer.name)
            if orig_inf is not None and initializer.data_type == onnx.TensorProto.FLOAT16:
                arr16 = onnx.numpy_helper.to_array(initializer).copy()
                inf_mask = np.isinf(orig_inf)
                arr16[inf_mask] = orig_inf[inf_mask].astype(np.float16)
                initializer.CopyFrom(
                    onnx.numpy_helper.from_array(arr16, initializer.name)
                )
            continue
        consumers = [
            (node, index)
            for node in model.graph.node
            for index, input_name in enumerate(node.input)
            if input_name == initializer.name
        ]
        safe_consumers = [
            (node, index)
            for node, index in consumers
            if node.name in blocked_node_names
            or (
                node.op_type == "Cast"
                and any(
                    attribute.name == "to"
                    and onnx.helper.get_attribute_value(attribute)
                    == onnx.TensorProto.FLOAT
                    for attribute in node.attribute
                )
            )
        ]
        if len(safe_consumers) == len(consumers):
            initializer.CopyFrom(original)
            continue
        orig_inf = inf_initializers.get(initializer.name)
        if orig_inf is not None and initializer.data_type == onnx.TensorProto.FLOAT16:
            arr16 = onnx.numpy_helper.to_array(initializer).copy()
            inf_mask = np.isinf(orig_inf)
            arr16[inf_mask] = orig_inf[inf_mask].astype(np.float16)
            initializer.CopyFrom(
                onnx.numpy_helper.from_array(arr16, initializer.name)
            )
        alias = f"{initializer.name}_fp32_blocked"
        suffix = 1
        while alias in initializer_by_name:
            alias = f"{initializer.name}_fp32_blocked_{suffix}"
            suffix += 1
        clone = onnx.TensorProto()
        clone.CopyFrom(original)
        clone.name = alias
        model.graph.initializer.append(clone)
        initializer_by_name[alias] = clone
        for node, index in safe_consumers:
            node.input[index] = alias
    for node in model.graph.node:
        attributes = blocked_constants.get(node.name)
        if attributes is not None:
            del node.attribute[:]
            node.attribute.extend(attributes)
    fp16_downcast_sources = {
        node.output[0]: node.input[0]
        for node in model.graph.node
        if node.op_type == "Cast"
        and node.input
        and node.output
        and any(
            attr.name == "to"
            and onnx.helper.get_attribute_value(attr) == onnx.TensorProto.FLOAT16
            for attr in node.attribute
        )
    }
    for node in model.graph.node:
        if (
            node.op_type == "Cast"
            and node.name in blocked_node_names
            and node.input
            and node.input[0] in fp16_downcast_sources
        ):
            node.input[0] = fp16_downcast_sources[node.input[0]]

    if saved_frontend_ifs:
        outer_vi_map: dict[str, onnx.ValueInfoProto] = {}
        for collection in (
            model.graph.input,
            model.graph.value_info,
            model.graph.output,
        ):
            for vi in collection:
                outer_vi_map[vi.name] = vi
        for init in model.graph.initializer:
            outer_vi_map[init.name] = onnx.helper.make_tensor_value_info(
                init.name, init.data_type, list(init.dims)
            )
        for node in model.graph.node:
            saved_if = saved_frontend_ifs.get(node.name)
            if saved_if is not None:
                orig_cond, branches = saved_if
                node.input[0] = orig_cond
                del node.attribute[:]
                for branch_name in ("then_branch", "else_branch"):
                    converted_branch = _convert_subgraph_branch_to_fp16(
                        branches[branch_name],
                        list(node.output),
                        model.opset_import,
                        model.ir_version,
                        outer_vi_map,
                        effective_op_blocks,
                        fp32_frontend_nodes,
                    )
                    node.attribute.append(
                        onnx.helper.make_attribute(branch_name, converted_branch)
                    )

    model = _cleanup_post_restore_graph(model)
    onnx.save(model, path, save_as_external_data=False)


def create_session(path: Path, force_fp16_exclusions: bool = False) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.set_denormal_as_zero", "1")
    disabled = (
        CPU_FP16_DISABLED_OPTIMIZERS
        if force_fp16_exclusions or model_has_internal_float16(path)
        else None
    )
    return ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
        disabled_optimizers=disabled,
    )


def _random_audio(
    generator: np.random.Generator,
    shape: tuple[int, ...],
    input_type: str,
) -> np.ndarray:
    if input_type not in _ORT_AUDIO_DTYPES:
        raise ValueError(
            f"Unsupported ONNX waveform input type: {input_type!r}."
        )
    input_dtype = _ORT_AUDIO_DTYPES[input_type]
    if input_dtype == np.int16:
        return generator.integers(-32768, 32768, size=shape, dtype=np.int16)
    return (0.1 * generator.standard_normal(shape, dtype=np.float32)).astype(
        input_dtype, copy=False
    )


def random_inputs(
    component: str,
    metadata: dict,
    case_size: int,
    input_types: dict[str, str],
) -> dict:
    generator = np.random.default_rng(20250721 + case_size)
    if component == "frontend":
        hop_samples = int(metadata["hop_samples"])
        warmup_hops = int(metadata["warmup_hops"])
        state_size = int(metadata["state_size"])
        seg_state_size = int(metadata["seg_state_size"])
        waveform_hop = _random_audio(
            generator, (1, 1, hop_samples), input_types["waveform_hop"]
        )
        valid_count = (
            hop_samples if case_size == 1 else max(1, hop_samples // 2)
        )
        state_in = np.zeros((1, state_size), dtype=np.float32)
        state_in[0, 0] = float(warmup_hops + case_size - 1)
        state_in[0, 1:seg_state_size] = 0.1 * generator.standard_normal(
            seg_state_size - 1, dtype=np.float32
        )
        state_in[0, seg_state_size] = float(metadata["audio_tail_samples"])
        state_in[0, seg_state_size + 1 :] = 0.05 * generator.random(
            state_size - seg_state_size - 1, dtype=np.float32
        )
        return {
            "waveform_hop": waveform_hop,
            "valid_samples": np.asarray([valid_count], dtype=np.int32),
            "state_in": state_in,
        }
    if component == "segmentation":
        hop_samples = int(metadata["hop_samples"])
        warmup_hops = int(metadata["warmup_hops"])
        state_size = int(metadata["state_size"])
        waveform_hop = _random_audio(
            generator, (1, 1, hop_samples), input_types["waveform_hop"]
        )
        valid_count = (
            hop_samples if case_size == 1 else max(1, hop_samples // 2)
        )
        seg_state = np.zeros((1, state_size), dtype=np.float32)
        seg_state[0, 0] = float(warmup_hops + case_size - 1)
        seg_state[0, 1:] = 0.1 * generator.standard_normal(
            state_size - 1, dtype=np.float32
        )
        return {
            "waveform_hop": waveform_hop,
            "valid_samples": np.asarray([valid_count], dtype=np.int32),
            "seg_state_in": seg_state,
        }
    if component == "embedding":
        hop_samples = int(metadata["hop_samples"])
        tail_samples = int(metadata["audio_tail_samples"])
        warmup_hops = int(metadata["warmup_hops"])
        state_size = int(metadata["state_size"])
        waveform_with_tail = 0.1 * generator.standard_normal(
            (1, 1, tail_samples + hop_samples), dtype=np.float32
        )
        valid_count = (
            hop_samples if case_size == 1 else max(1, hop_samples // 2)
        )
        mask_frames = int(metadata["mask_num_frames"])
        num_speakers = int(metadata["num_local_speakers"])
        weights = (
            generator.random((1, num_speakers, mask_frames), dtype=np.float32)
            > 0.35
        ).astype(np.float32)
        active = generator.integers(
            0, 2, size=(1, num_speakers), dtype=np.int8
        ).astype(bool)
        active[0, 0] = True
        emb_state = 0.05 * generator.random((1, state_size), dtype=np.float32)
        emb_state[0, 0] = float(tail_samples)
        return {
            "waveform_with_tail": waveform_with_tail,
            "valid_samples": np.asarray([valid_count], dtype=np.int32),
            "step_index": np.asarray(
                [warmup_hops + case_size - 1], dtype=np.int32
            ),
            "embedding_masks": weights,
            "active_speakers": active,
            "emb_state_in": emb_state,
        }
    if component == "vbx":
        observations = 4 * case_size + 3
        num_clusters = case_size + 1
        features = generator.standard_normal(
            (observations, int(metadata["plda_dimension"])), dtype=np.float32
        )
        initial_clusters = (
            np.arange(observations, dtype=np.int32) % num_clusters
        )
        initial_cluster_ids = np.arange(num_clusters, dtype=np.int32)
        return {
            "train_features": features,
            "initial_clusters": initial_clusters,
            "initial_cluster_ids": initial_cluster_ids,
        }
    if component == "ahc":
        observations = 4 * case_size + 3
        dimension = int(metadata["embedding_dimension"])
        raw = generator.standard_normal(
            (observations, dimension), dtype=np.float32
        )
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        normalized = (raw / np.maximum(norms, 1e-8)).astype(
            np.float32, copy=False
        )
        threshold = np.asarray(
            [float(metadata["ahc_threshold"])], dtype=np.float32
        )
        return {
            "normalized_train_embeddings": normalized,
            "threshold": threshold,
        }
    if component == "clustering":
        observations = 4 * case_size + 3
        num_clusters = case_size + 1
        dimension = int(metadata["embedding_dimension"])
        num_speakers = int(metadata["num_local_speakers"])
        embeddings = generator.standard_normal(
            (case_size, num_speakers, dimension), dtype=np.float32
        )
        train_embeddings = generator.standard_normal(
            (observations, dimension), dtype=np.float32
        )
        inactive = generator.integers(
            0, 2, size=(case_size, num_speakers), dtype=np.int8
        ).astype(bool)
        centroid_weights = (
            generator.random((observations, num_clusters), dtype=np.float32)
            + 0.01
        )
        return {
            "embeddings": embeddings,
            "train_embeddings": train_embeddings,
            "inactive_speakers": inactive,
            "centroid_weights": centroid_weights,
            "constrained": np.asarray([case_size == 1], dtype=np.bool_),
        }
    if component == "reconstruction":
        num_frames = int(metadata["num_frames"])
        num_speakers = int(metadata["num_local_speakers"])
        num_clusters = case_size + 1
        observations = 4 * case_size + 3
        segmentations = generator.integers(
            0,
            2,
            size=(case_size, num_frames, num_speakers),
            dtype=np.int32,
        ).astype(np.float32)
        assignments = np.tile(
            np.arange(num_speakers, dtype=np.int32) % num_clusters,
            (case_size, 1),
        )
        assignments[::2, -1] = -2
        centroid_weights = (
            generator.random((observations, num_clusters), dtype=np.float32)
            + 0.01
        )
        return {
            "segmentations": segmentations,
            "assignments": assignments,
            "centroid_weights": centroid_weights,
        }
    if component == "backend":
        observations = 4 * case_size + 8
        num_clusters = case_size + 2
        num_chunks = case_size + 2
        embedding_dimension = int(metadata["embedding_dimension"])
        plda_dimension = int(metadata["plda_dimension"])
        num_speakers = int(metadata["num_local_speakers"])
        num_frames = int(metadata["num_frames"])
        true_labels = np.arange(observations, dtype=np.int32) % num_clusters
        plda_centers = 3.0 * generator.standard_normal(
            (num_clusters, plda_dimension), dtype=np.float32
        )
        emb_centers = 2.5 * generator.standard_normal(
            (num_clusters, embedding_dimension), dtype=np.float32
        )
        train_features = plda_centers[true_labels] + 0.15 * generator.standard_normal(
            (observations, plda_dimension), dtype=np.float32
        )
        train_embeddings = emb_centers[true_labels] + 0.15 * generator.standard_normal(
            (observations, embedding_dimension), dtype=np.float32
        )
        initial_clusters = true_labels.copy()
        initial_clusters[0] = (initial_clusters[0] + 1) % num_clusters
        initial_clusters[1] = (initial_clusters[1] + 1) % num_clusters
        initial_cluster_ids = np.arange(num_clusters, dtype=np.int32)
        chunk_speaker_clusters = (
            np.arange(num_chunks * num_speakers, dtype=np.int32).reshape(
                num_chunks, num_speakers
            )
            % num_clusters
        )
        embeddings = emb_centers[chunk_speaker_clusters] + 0.1 * generator.standard_normal(
            (num_chunks, num_speakers, embedding_dimension),
            dtype=np.float32,
        )
        inactive = np.zeros((num_chunks, num_speakers), dtype=bool)
        inactive[-1, -1] = True
        override_weights = (
            generator.random((observations, num_clusters), dtype=np.float32)
            + 0.05
        )
        segmentations = generator.integers(
            0,
            2,
            size=(num_chunks, num_frames, num_speakers),
            dtype=np.int32,
        ).astype(np.float32)
        return {
            "embeddings": embeddings,
            "train_embeddings": train_embeddings,
            "train_features": train_features,
            "inactive_speakers": inactive,
            "segmentations": segmentations,
            "initial_clusters": initial_clusters,
            "initial_cluster_ids": initial_cluster_ids,
            "override_centroid_weights": override_weights,
            "use_override": np.asarray(case_size == 3, dtype=np.bool_),
            "constrained": np.asarray([case_size != 2], dtype=np.bool_),
        }
    raise ValueError(f"Unsupported component: {component!r}")


def _load_speech_fixture_pcm16(min_samples: int) -> np.ndarray:
    import wave

    candidates = (
        REPO_ROOT / "Test_Examples/near_and_far_end_audio/farend_speech.wav",
        REPO_ROOT / "Test_Examples/en/test_sample_multitalker_overlap.wav",
    )
    for wav_path in candidates:
        if not wav_path.is_file():
            continue
        with wave.open(str(wav_path), "rb") as wf:
            if (
                wf.getframerate() == 16000
                and wf.getnchannels() == 1
                and wf.getsampwidth() == 2
            ):
                pcm = np.frombuffer(
                    wf.readframes(wf.getnframes()), dtype="<i2"
                ).copy()
                if pcm.size >= min_samples:
                    return pcm
    t = np.arange(min_samples, dtype=np.float32) / 16000.0
    voiced = (
        0.35 * np.sin(2.0 * np.pi * 185.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 555.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1110.0 * t)
    )
    envelope = ((np.sin(2.0 * np.pi * 1.5 * t) > -0.2).astype(np.float32))
    return np.clip(voiced * envelope * 16000.0, -32768.0, 32767.0).astype(np.int16)


def _prepare_waveform_feed(
    pcm16_chunk: np.ndarray, hop_samples: int, input_type: str
) -> tuple[np.ndarray, int]:
    input_dtype = _ORT_AUDIO_DTYPES[input_type]
    valid = int(min(hop_samples, pcm16_chunk.size))
    if input_dtype == np.int16:
        buf = np.zeros((1, 1, hop_samples), dtype=np.int16)
        if valid > 0:
            buf[0, 0, :valid] = pcm16_chunk[:valid]
        return buf, valid
    buf = np.zeros((1, 1, hop_samples), dtype=input_dtype)
    if valid > 0:
        np.multiply(
            pcm16_chunk[:valid],
            np.float32(1.0 / 32768.0),
            out=buf.reshape(-1)[:valid],
            casting="unsafe",
        )
    return buf, valid


def _check_outputs_parity(
    case_label: str,
    target_name: str,
    source_outputs: list,
    target_outputs: list,
    raw_source_values: list[np.ndarray],
    raw_target_values: list[np.ndarray],
    rtol: float,
    atol: float,
    plda_atol: float | None,
    maxima: dict[str, float],
    mean_errors: list[float],
) -> None:
    for output, target_output, source_raw, target_raw in zip(
        source_outputs, target_outputs, raw_source_values, raw_target_values
    ):
        expected_target_dtype = np.dtype(_ORT_TENSOR_DTYPES[target_output.type])
        if target_raw.dtype != expected_target_dtype:
            raise RuntimeError(
                f"Optimized {target_name} output {output.name!r} has dtype "
                f"{target_raw.dtype}, expected {expected_target_dtype} ({case_label})."
            )
        if source_raw.shape != target_raw.shape:
            raise RuntimeError(
                f"Optimized {target_name} changed {output.name!r} shape "
                f"for {case_label}: {source_raw.shape} != {target_raw.shape}."
            )
        if source_raw.dtype.kind in "biu":
            if not np.array_equal(source_raw, target_raw):
                raise RuntimeError(
                    f"Optimized {target_name} changed discrete output "
                    f"{output.name!r} for {case_label}."
                )
            continue
        source_value = source_raw.astype(np.float32, copy=False)
        target_value = target_raw.astype(np.float32, copy=False)
        if not np.array_equal(np.isfinite(source_value), np.isfinite(target_value)):
            raise RuntimeError(
                f"Optimized {target_name} changed finiteness of {output.name!r} "
                f"for {case_label}."
            )
        if source_value.size == 0:
            continue
        finite_mask = np.isfinite(source_value)
        if not finite_mask.any():
            continue
        absolute = np.abs(source_value[finite_mask] - target_value[finite_mask])
        relative = absolute / np.maximum(np.abs(source_value[finite_mask]), 1e-7)
        maxima["max_abs"] = max(maxima["max_abs"], float(absolute.max()))
        mean_errors.append(float(absolute.mean()))
        maxima["max_rel"] = max(maxima["max_rel"], float(relative.max()))
        output_atol = (
            plda_atol
            if output.name == "train_features" and plda_atol is not None
            else atol
        )
        if not np.allclose(
            source_value[finite_mask],
            target_value[finite_mask],
            rtol=rtol,
            atol=output_atol,
            equal_nan=False,
        ):
            raise RuntimeError(
                f"Optimized {target_name} failed parity on {output.name!r} "
                f"for {case_label}: max_abs={absolute.max():.6g}, "
                f"max_rel={relative.max():.6g}."
            )


def _ahc_extra_cases(
    metadata: dict, fp16_io: bool
) -> list[tuple[str, dict[str, np.ndarray]]]:
    dim = int(metadata["embedding_dimension"])
    orig_thr = np.float32(str(metadata["ahc_threshold"]))
    fp16_thr = np.float32(np.float16(orig_thr))

    # Exact equidistant tie case triggering binary min-heap tie resolution
    tie_emb = np.zeros((4, dim), dtype=np.float32)
    tie_emb[0, 0] = 1.0
    tie_emb[1, 0] = np.float32(np.float16(0.92))
    tie_emb[1, 1] = np.float32(np.sqrt(max(0.0, 1.0 - float(tie_emb[1, 0]) ** 2)))
    tie_emb[2, 2] = 1.0
    tie_emb[3, 2] = tie_emb[1, 0]
    tie_emb[3, 3] = tie_emb[1, 1]
    tie_emb = tie_emb.astype(np.float16).astype(np.float32)

    cases = [
        (
            "ahc_tie",
            {
                "normalized_train_embeddings": tie_emb,
                "threshold": np.asarray([orig_thr], dtype=np.float32),
            },
        ),
    ]
    if not fp16_io:
        bnd16 = np.zeros((2, dim), dtype=np.float16)
        bnd16[0, 0] = np.float16(1.0)
        target_d2 = ((float(orig_thr) + float(fp16_thr)) * 0.5) ** 2
        for a16 in np.linspace(0.818, 0.822, 65).astype(np.float16):
            rem2 = target_d2 - (1.0 - float(a16)) ** 2
            if rem2 <= 0:
                continue
            b16 = np.float16(np.sqrt(rem2 * 0.99))
            c2 = target_d2 - (1.0 - float(a16)) ** 2 - float(b16) ** 2
            if c2 <= 0:
                continue
            c16 = np.float16(np.sqrt(c2))
            dist = np.sqrt((1.0 - float(a16)) ** 2 + float(b16) ** 2 + float(c16) ** 2)
            if float(orig_thr) < dist < float(fp16_thr):
                bnd16[1, 0] = a16
                bnd16[1, 1] = b16
                bnd16[1, 2] = c16
                break
        cases.append((
            "ahc_threshold_boundary",
            {
                "normalized_train_embeddings": bnd16.astype(np.float32),
                "threshold": np.asarray([orig_thr], dtype=np.float32),
            },
        ))
    return cases


def compare_sessions(
    source: Path,
    target: Path,
    metadata: dict,
    rtol: float,
    atol: float,
    plda_atol: float | None = None,
    fp16_io: bool = False,
) -> dict[str, float]:
    source_session = create_session(source)
    target_session = create_session(target)
    source_inputs = source_session.get_inputs()
    target_inputs = target_session.get_inputs()
    source_outputs = source_session.get_outputs()
    target_outputs = target_session.get_outputs()

    component = metadata["component"]

    def signature(values: list, fp32_to_fp16: bool = False) -> list[tuple[str, str, tuple]]:
        return [
            (
                value.name,
                "tensor(float16)"
                if fp32_to_fp16 and value.type == "tensor(float)"
                else value.type,
                tuple(
                    dimension if isinstance(dimension, int) else None
                    for dimension in value.shape
                ),
            )
            for value in values
        ]

    source_signature = signature(source_inputs, fp16_io)
    target_signature = signature(target_inputs)
    if source_signature != target_signature:
        raise RuntimeError(
            f"Input signature changed for {target.name}: "
            f"{source_signature} != {target_signature}"
        )
    source_output_signature = signature(source_outputs, fp16_io)
    target_output_signature = signature(target_outputs)
    if source_output_signature != target_output_signature:
        raise RuntimeError(
            f"Output signature changed for {target.name}: "
            f"{source_output_signature} != {target_output_signature}"
        )

    maxima = {"max_abs": 0.0, "mean_abs": 0.0, "max_rel": 0.0}
    mean_errors: list[float] = []
    source_input_dtypes = {
        value.name: _ORT_TENSOR_DTYPES[value.type] for value in source_inputs
    }
    target_input_types = {value.name: value.type for value in target_inputs}
    target_input_dtypes = {
        value.name: _ORT_TENSOR_DTYPES[value.type] for value in target_inputs
    }

    case_sizes = (1, 2, 3) if component == "backend" else (1, 2)
    named_cases = [
        (
            f"random_{case_size}",
            random_inputs(component, metadata, case_size, target_input_types),
        )
        for case_size in case_sizes
    ]
    if component == "ahc":
        named_cases.extend(_ahc_extra_cases(metadata, fp16_io=fp16_io))

    for case_label, feeds in named_cases:
        target_feeds = {
            name: np.asarray(value, dtype=target_input_dtypes[name])
            for name, value in feeds.items()
        }
        source_feeds = {
            name: np.asarray(target_feeds[name], dtype=source_input_dtypes[name])
            for name in feeds
        }
        raw_source_values = source_session.run(None, source_feeds)
        raw_target_values = target_session.run(None, target_feeds)
        _check_outputs_parity(
            case_label,
            target.name,
            source_outputs,
            target_outputs,
            raw_source_values,
            raw_target_values,
            rtol,
            atol,
            plda_atol,
            maxima,
            mean_errors,
        )

    if component == "frontend":
        hop_samples = int(metadata["hop_samples"])
        warmup_hops = int(metadata["warmup_hops"])
        flush_hops = int(metadata["flush_hops"])
        state_size = int(metadata["state_size"])
        state_np_dtype = target_input_dtypes["state_in"]
        max_steps = min(
            int(metadata["max_stream_steps"]),
            int(2 / np.finfo(state_np_dtype).eps),
        )
        exhausted_idx = int(metadata.get("counter_exhausted_window_index", -1))
        out_names = [o.name for o in source_outputs]

        # 1) Multi-hop real speech streaming sequence (warmup -> active speech PLDA -> partial EOF -> flush)
        pcm16 = _load_speech_fixture_pcm16(9 * hop_samples + 15999)
        total_seq_hops = 10 + flush_hops
        st_src = np.zeros((1, state_size), dtype=source_input_dtypes["state_in"])
        st_tgt = np.zeros((1, state_size), dtype=state_np_dtype)
        total_training_rows = 0
        for hop in range(total_seq_hops):
            chunk = pcm16[hop * hop_samples : (hop + 1) * hop_samples] if hop < 10 else np.empty(0, dtype=np.int16)
            w_tgt, valid = _prepare_waveform_feed(chunk, hop_samples, target_input_types["waveform_hop"])
            w_src = np.asarray(w_tgt, dtype=source_input_dtypes["waveform_hop"])
            vs = np.asarray([valid], dtype=np.int32)
            raw_src = source_session.run(
                None, {"waveform_hop": w_src, "valid_samples": vs, "state_in": st_src}
            )
            raw_tgt = target_session.run(
                None, {"waveform_hop": w_tgt, "valid_samples": vs, "state_in": st_tgt}
            )
            # Check all 8 semantic outputs for numerical tolerance; check state_out shape/dtype/finiteness + exact counter
            _check_outputs_parity(
                f"stream_hop_{hop}",
                target.name,
                source_outputs[:-1],
                target_outputs[:-1],
                raw_src[:-1],
                raw_tgt[:-1],
                rtol,
                atol,
                plda_atol,
                maxima,
                mean_errors,
            )
            src_map = dict(zip(out_names, raw_src))
            tgt_map = dict(zip(out_names, raw_tgt))
            st_src = src_map["state_out"]
            st_tgt = tgt_map["state_out"]
            if (
                st_tgt.dtype != np.dtype(state_np_dtype)
                or st_tgt.shape != st_src.shape
                or not np.isfinite(st_tgt).all()
                or float(st_tgt[0, 0]) != float(st_src[0, 0])
            ):
                raise RuntimeError(
                    f"Optimized {target.name} violated state_out contract at stream_hop_{hop}."
                )
            if hop < warmup_hops:
                if bool(tgt_map["window_valid"][0]) or int(tgt_map["window_index"][0]) != exhausted_idx:
                    raise RuntimeError(f"Warmup contract violated at hop {hop} for {target.name}.")
            else:
                total_training_rows += int(tgt_map["train_features"].shape[0])

        if total_training_rows == 0:
            raise RuntimeError(
                f"Frontend parity suite for {target.name} did not exercise non-empty training/PLDA rows."
            )

        # 2) Silence (0 active speakers -> else_branch) & explicit mid-hop partial-EOF checks
        quiet_rng = np.random.default_rng(20261116)
        quiet_pcm16 = quiet_rng.integers(-8, 9, size=hop_samples, dtype=np.int16)
        for sub_label, valid_cnt in (("silence", hop_samples), ("partial_eof", max(1, hop_samples // 3))):
            w_tgt, _ = _prepare_waveform_feed(
                quiet_pcm16[:valid_cnt], hop_samples, target_input_types["waveform_hop"]
            )
            w_src = np.asarray(w_tgt, dtype=source_input_dtypes["waveform_hop"])
            st_s = np.zeros((1, state_size), dtype=source_input_dtypes["state_in"])
            st_s[0, 0] = float(warmup_hops)
            st_t = np.asarray(st_s, dtype=state_np_dtype)
            vs = np.asarray([valid_cnt], dtype=np.int32)
            raw_s = source_session.run(None, {"waveform_hop": w_src, "valid_samples": vs, "state_in": st_s})
            raw_t = target_session.run(None, {"waveform_hop": w_tgt, "valid_samples": vs, "state_in": st_t})
            _check_outputs_parity(
                sub_label,
                target.name,
                source_outputs,
                target_outputs,
                raw_s,
                raw_t,
                rtol,
                atol,
                plda_atol,
                maxima,
                mean_errors,
            )
            if sub_label == "silence" and dict(zip(out_names, raw_t))["train_features"].shape[0] != 0:
                raise RuntimeError(f"Silence parity case unexpectedly produced active training rows for {target.name}.")

        # 3) Counter horizon & exhaustion contract
        w_zero = np.zeros((1, 1, hop_samples), dtype=_ORT_AUDIO_DTYPES[target_input_types["waveform_hop"]])
        vs_full = np.asarray([hop_samples], dtype=np.int32)
        counter_cases = [
            (max_steps - 1, True, float(max_steps), max_steps - 1 - warmup_hops),
            (max_steps, False, float(max_steps), exhausted_idx),
        ]
        if max_steps > 2048:
            counter_cases.insert(0, (2048, True, 2049.0, 2048 - warmup_hops))
        for step_val, expect_valid, expect_next, expect_widx in counter_cases:
            st_t = np.zeros((1, state_size), dtype=state_np_dtype)
            st_t[0, 0] = step_val
            tgt_map = dict(
                zip(
                    out_names,
                    target_session.run(
                        None,
                        {"waveform_hop": w_zero, "valid_samples": vs_full, "state_in": st_t},
                    ),
                )
            )
            if (
                bool(tgt_map["window_valid"][0]) != expect_valid
                or int(tgt_map["window_index"][0]) != expect_widx
                or float(tgt_map["state_out"][0, 0]) != expect_next
            ):
                raise RuntimeError(
                    f"Counter contract failed at step={step_val} for {target.name}: "
                    f"valid={bool(tgt_map['window_valid'][0])}, "
                    f"window_index={int(tgt_map['window_index'][0])}, "
                    f"next={float(tgt_map['state_out'][0, 0])}."
                )

    maxima["mean_abs"] = float(np.mean(mean_errors)) if mean_errors else 0.0
    return maxima


def optimize_one(
    source: Path,
    target: Path,
    no_shape_infer: bool,
    enable_fp16: bool,
    rtol: float,
    atol: float,
) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Source ONNX model not found: {source}")
    metadata = read_component_metadata(source)
    source_size = source.stat().st_size
    target.parent.mkdir(parents=True, exist_ok=True)

    with atomic_model_path(target, prefix="community1_onnx_") as temporary_path:
        simplify_onnx(
            source,
            temporary_path,
            no_shape_infer=no_shape_infer,
        )
        converted_to_fp16 = enable_fp16
        if converted_to_fp16:
            convert_model_to_fp16(temporary_path)
        preserve_model_properties(source, temporary_path)
        optimized_model = onnx.load(temporary_path)
        if metadata["component"] == "ahc":
            deduplicate_subgraph_initializer_names(optimized_model)
            onnx.save(optimized_model, temporary_path)
        updated_meta = dict(metadata)
        updated_meta["internal_precision"] = (
            "float16" if converted_to_fp16 else "float32"
        )
        if metadata["component"] == "frontend":
            counter_is_fp16 = converted_to_fp16 and not KEEP_IO_TYPES
            counter_np_dtype = np.float16 if counter_is_fp16 else np.float32
            updated_meta["counter_precision"] = (
                "float16" if counter_is_fp16 else "float32"
            )
            updated_meta["max_stream_steps"] = min(
                int(metadata["max_stream_steps"]),
                int(2 / np.finfo(counter_np_dtype).eps),
            )
        if (
            converted_to_fp16
            and not KEEP_IO_TYPES
            and updated_meta.get("input_dtype") == "float32"
        ):
            updated_meta["input_dtype"] = "float16"
        updated_meta["graph"] = graph_statistics(temporary_path)
        for prop in optimized_model.metadata_props:
            if prop.key == METADATA_KEY:
                prop.value = json.dumps(
                    updated_meta, sort_keys=True, separators=(",", ":")
                )
        onnx.save(optimized_model, temporary_path)
        validation = compare_sessions(
            source,
            temporary_path,
            metadata,
            rtol=rtol,
            atol=atol,
            plda_atol=FP16_PLDA_ATOL if converted_to_fp16 else None,
            fp16_io=converted_to_fp16 and not KEEP_IO_TYPES,
        )

    target_size = target.stat().st_size
    reduction = 100.0 * (source_size - target_size) / source_size
    print(
        f"{source.name}: {source_size / 1_048_576:.2f} MiB -> "
        f"{target_size / 1_048_576:.2f} MiB ({reduction:+.2f}% reduction), "
        f"max_abs={validation['max_abs']:.6g}, "
        f"mean_abs={validation['mean_abs']:.6g}"
    )


def main() -> None:
    source_dir = SOURCE_DIR.expanduser().resolve()
    output_dir = OUTPUT_DIR.expanduser().resolve()
    if source_dir == output_dir:
        raise ValueError("source_dir and output_dir must be different directories.")
    output_dir.mkdir(parents=True, exist_ok=True)
    removed_constituents = remove_split_models(output_dir)
    if removed_constituents:
        print(f"Removed stale split models: {removed_constituents}")

    models_to_optimize = list(MODELS)
    for optional_name in OPTIONAL_MODEL_NAMES:
        if optional_name not in models_to_optimize and (
            source_dir / optional_name
        ).is_file():
            models_to_optimize.append(optional_name)

    for model_name in models_to_optimize:
        optimize_one(
            source_dir / model_name,
            output_dir / model_name,
            no_shape_infer=NO_SHAPE_INFER,
            enable_fp16=ENABLE_FP16,
            rtol=FP16_RTOL if ENABLE_FP16 else RTOL,
            atol=FP16_ATOL if ENABLE_FP16 else ATOL,
        )
    metadata_path = publish_metadata_carrier(source_dir, output_dir)
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()