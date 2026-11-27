"""Apply narrowly targeted FusedConv rewrites and onnxslim to FireRedVAD.

PyTorch's standard ONNX exporter cannot encode Conv with a fused activation or
residual input. This pass replaces only verified Conv-Relu, Conv-Sigmoid, and
memory Conv-Add pairs with com.microsoft::FusedConv. The operator is built into
ONNX Runtime's CPUExecutionProvider and needs no custom-operator library.
Onnxslim then removes redundant Cast and Constant nodes from the staged graph.
An opt-in switch converts internal floating-point compute to FP16 while
preserving the public input and output types.
"""

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference

for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "vad_onnx_metadata.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
from Optimize_ONNX_Common import (
    atomic_model_path,
    convert_graph_to_fp16,
    file_sha256,
    graph_interface,
    graph_maps,
    metadata_properties,
    operator_histogram,
    simplify_onnx,
    tensor_shape,
)
from vad_onnx_metadata import (
    MetadataReader,
    REQUIRED_VAD_METADATA_KEYS,
    metadata_path_for_model,
    read_source_metadata,
)


MICROSOFT_DOMAIN = "com.microsoft"
MICROSOFT_OPSET = 1
ORT_VERSION = ort.__version__
MODEL_FOLDER = Path(__file__).resolve().parent / "FireRedVAD_ONNX"
OPTIMIZED_FOLDER = Path(__file__).resolve().parent / "FireRedVAD_Optimized"

OPTIMIZE_VAD = True                     # Optimize FireRedVAD.onnx.
OPTIMIZE_AED = True                     # Optimize FireRedAED.onnx.
OPTIMIZE_STREAM_VAD = True              # Optimize FireRedStreamVAD.onnx.
OPTIMIZE_LOOKAHEAD_STREAM_VAD = True    # Optimize FireRedLookaheadStreamVAD.onnx.

ENABLE_FP16 = True                      # Convert all float compute to FP16.
F16_KEEP_IO_TYPES = False               # True: keep FP32 public I/O with boundary Casts; False: pure FP16 including I/O.
FRONTEND_KERNEL_NAME = "frontend.frontend_kernel"
FRONTEND_FBANK_NAME = "frontend.fbank_conv"
FP16_MEL_TARGET = 4096.0            # Full-scale sinusoid mel power after kernel rescale; 16x headroom below FP16 max.
FP16_POWER_CEILING = 32000.0        # Saturation limit for mel power in FP16.
FP16_FRONTEND_PEAK_FLOOR = 1e-4     # Smallest peak (in full-scale units) used to normalise the waveform.
RAW_POWER_FLOOR = 1e-7              # Log-mel floor of the FP32 frontend.
LOOKAHEAD_STREAM_MODEL_TYPE = "lookahead_stream_vad"
LOOKAHEAD_STREAM_TASK = "lookahead_streaming_voice_activity_detection"
FIRERED_CPU_DISABLED_OPTIMIZERS = "NchwcTransformer"  # SessionPolicy::FIRERED: keeps NhwcFusedConv active.

# (maximum absolute error, maximum mean absolute error, minimum cosine similarity)
FP16_OUTPUT_LIMITS = {
    "probs": (7.5e-2, 3e-2, 0.998),
    "caches_out": (16.0, 3e-1, 0.995),
    "valid_mask": (1e-3, 1e-3, 0.9999),
}

MODEL_TYPES_BY_TASK = {
    "voice_activity_detection": "vad",
    "audio_event_detection": "aed",
    "streaming_voice_activity_detection": "stream_vad",
    LOOKAHEAD_STREAM_TASK: LOOKAHEAD_STREAM_MODEL_TYPE,
}
STANDARD_CONV_ATTRIBUTES = {
    "dilations": [1],
    "group": 1,
    "kernel_shape": [1],
    "pads": [0, 0],
    "strides": [1],
}
EXPECTED_SLIM_RAW_OPERATORS = {
    "offline": {
        ("ai.onnx", "Add"): 8,
        ("ai.onnx", "Clip"): 1,
        ("ai.onnx", "Conv"): 28,
        ("ai.onnx", "Log"): 1,
        ("ai.onnx", "Mul"): 1,
        ("ai.onnx", "Relu"): 10,
        ("ai.onnx", "Sigmoid"): 1,
        ("ai.onnx", "Split"): 1,
    },
    "stream_vad": {
        ("ai.onnx", "Add"): 8,
        ("ai.onnx", "Clip"): 1,
        ("ai.onnx", "Concat"): 9,
        ("ai.onnx", "Conv"): 28,
        ("ai.onnx", "Log"): 1,
        ("ai.onnx", "Mul"): 1,
        ("ai.onnx", "Relu"): 10,
        ("ai.onnx", "Reshape"): 2,
        ("ai.onnx", "Sigmoid"): 1,
        ("ai.onnx", "Slice"): 1,
        ("ai.onnx", "Split"): 2,
    },
    LOOKAHEAD_STREAM_MODEL_TYPE: {
        ("ai.onnx", "Add"): 8,
        ("ai.onnx", "Clip"): 2,
        ("ai.onnx", "Concat"): 21,
        ("ai.onnx", "Conv"): 28,
        ("ai.onnx", "Log"): 1,
        ("ai.onnx", "Mul"): 10,
        ("ai.onnx", "Relu"): 10,
        ("ai.onnx", "Reshape"): 4,
        ("ai.onnx", "Sigmoid"): 1,
        ("ai.onnx", "Slice"): 22,
        ("ai.onnx", "Split"): 4,
        ("ai.onnx", "Sub"): 1,
    },
}
EXPECTED_FINAL_OPERATORS = {
    "offline": {
        ("ai.onnx", "Add"): 1,
        ("ai.onnx", "Clip"): 1,
        ("ai.onnx", "Conv"): 10,
        ("ai.onnx", "Log"): 1,
        ("ai.onnx", "Mul"): 1,
        ("ai.onnx", "Split"): 1,
        (MICROSOFT_DOMAIN, "FusedConv"): 18,
    },
    "stream_vad": {
        ("ai.onnx", "Add"): 1,
        ("ai.onnx", "Clip"): 1,
        ("ai.onnx", "Concat"): 9,
        ("ai.onnx", "Conv"): 10,
        ("ai.onnx", "Log"): 1,
        ("ai.onnx", "Mul"): 1,
        ("ai.onnx", "Reshape"): 2,
        ("ai.onnx", "Slice"): 1,
        ("ai.onnx", "Split"): 2,
        (MICROSOFT_DOMAIN, "FusedConv"): 18,
    },
    LOOKAHEAD_STREAM_MODEL_TYPE: {
        ("ai.onnx", "Add"): 1,
        ("ai.onnx", "Clip"): 2,
        ("ai.onnx", "Concat"): 21,
        ("ai.onnx", "Conv"): 10,
        ("ai.onnx", "Log"): 1,
        ("ai.onnx", "Mul"): 10,
        ("ai.onnx", "Reshape"): 4,
        ("ai.onnx", "Slice"): 22,
        ("ai.onnx", "Split"): 4,
        ("ai.onnx", "Sub"): 1,
        (MICROSOFT_DOMAIN, "FusedConv"): 18,
    },
}
EXPECTED_FINAL_INITIALIZER_TYPES = {
    "offline": Counter({TensorProto.FLOAT: 40, TensorProto.INT64: 1}),
    "stream_vad": Counter({TensorProto.FLOAT: 40, TensorProto.INT64: 8}),
    LOOKAHEAD_STREAM_MODEL_TYPE: Counter({TensorProto.FLOAT: 41, TensorProto.INT64: 30}),
}
EXPECTED_FINAL_FP16_OPERATORS = {
    "offline": {
        ("ai.onnx", "Abs"): 1,
        ("ai.onnx", "Add"): 3,
        ("ai.onnx", "Clip"): 3,
        ("ai.onnx", "Conv"): 10,
        ("ai.onnx", "Div"): 1,
        ("ai.onnx", "Log"): 2,
        ("ai.onnx", "Mul"): 3,
        ("ai.onnx", "ReduceMax"): 1,
        ("ai.onnx", "Split"): 1,
        (MICROSOFT_DOMAIN, "FusedConv"): 18,
    },
    "stream_vad": {
        ("ai.onnx", "Abs"): 1,
        ("ai.onnx", "Add"): 3,
        ("ai.onnx", "Clip"): 3,
        ("ai.onnx", "Concat"): 9,
        ("ai.onnx", "Conv"): 10,
        ("ai.onnx", "Div"): 1,
        ("ai.onnx", "Log"): 2,
        ("ai.onnx", "Mul"): 3,
        ("ai.onnx", "ReduceMax"): 1,
        ("ai.onnx", "Reshape"): 2,
        ("ai.onnx", "Slice"): 1,
        ("ai.onnx", "Split"): 2,
        (MICROSOFT_DOMAIN, "FusedConv"): 18,
    },
    LOOKAHEAD_STREAM_MODEL_TYPE: {
        ("ai.onnx", "Abs"): 1,
        ("ai.onnx", "Add"): 3,
        ("ai.onnx", "Clip"): 4,
        ("ai.onnx", "Concat"): 21,
        ("ai.onnx", "Conv"): 10,
        ("ai.onnx", "Div"): 1,
        ("ai.onnx", "Log"): 2,
        ("ai.onnx", "Mul"): 12,
        ("ai.onnx", "ReduceMax"): 1,
        ("ai.onnx", "Reshape"): 4,
        ("ai.onnx", "Slice"): 22,
        ("ai.onnx", "Split"): 4,
        ("ai.onnx", "Sub"): 1,
        (MICROSOFT_DOMAIN, "FusedConv"): 18,
    },
}
EXPECTED_FINAL_FP16_INITIALIZER_TYPES = {
    "offline": Counter({TensorProto.FLOAT16: 45, TensorProto.INT64: 1}),
    "stream_vad": Counter({TensorProto.FLOAT16: 45, TensorProto.INT64: 8}),
    LOOKAHEAD_STREAM_MODEL_TYPE: Counter({TensorProto.FLOAT16: 45, TensorProto.INT64: 30}),
}
EXPECTED_RESIDUAL_PAIRS = {
    "offline": 7,
    "stream_vad": 7,
    LOOKAHEAD_STREAM_MODEL_TYPE: 7,
}


def profile_for_model_type(model_type):
    if model_type in ("vad", "aed"):
        return "offline"
    if model_type in ("stream_vad", LOOKAHEAD_STREAM_MODEL_TYPE):
        return model_type
    raise ValueError(f"Unsupported model type {model_type!r}")


def is_default_frontend_profile(model):
    if not model.graph.input:
        return False
    audio_elem_type = model.graph.input[0].type.tensor_type.elem_type
    has_resize = any(node.op_type == "Resize" for node in model.graph.node)
    return audio_elem_type == TensorProto.FLOAT and not has_resize


def is_default_fp16_frontend_profile(model):
    if not model.graph.input:
        return False
    audio_elem_type = model.graph.input[0].type.tensor_type.elem_type
    has_resize = any(node.op_type == "Resize" for node in model.graph.node)
    return audio_elem_type == TensorProto.FLOAT16 and not has_resize


def restore_static_interface(model, expected_interface):
    """Restore verified static output dimensions generalized by symbolic shape inference."""
    expected_outputs = {name: (elem_type, shape) for name, elem_type, shape in expected_interface["outputs"]}
    for output_info in model.graph.output:
        spec = expected_outputs.get(output_info.name)
        if spec is None:
            continue
        _, expected_shape = spec
        dims = output_info.type.tensor_type.shape.dim
        if len(dims) != len(expected_shape):
            continue
        for dim_proto, exp_dim in zip(dims, expected_shape):
            if isinstance(exp_dim, int):
                dim_proto.ClearField("dim_param")
                dim_proto.dim_value = int(exp_dim)


def _single(items, description):
    items = list(items)
    if len(items) != 1:
        raise ValueError(f"Expected exactly one {description}, found {len(items)}")
    return items[0]


def find_frontend_nodes(model):
    """Locate the fused STFT Conv, mel Conv, floor Clip and Log by weight name."""
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)
    stft_conv = _single(
        (n for n in model.graph.node
         if n.op_type == "Conv" and len(n.input) > 1 and n.input[1] == FRONTEND_KERNEL_NAME),
        "fused STFT Conv",
    )
    mel_conv = _single(
        (n for n in model.graph.node
         if n.op_type == "Conv" and len(n.input) > 1 and n.input[1] == FRONTEND_FBANK_NAME),
        "mel filterbank Conv",
    )
    floor_clip = _single(
        (n for n in consumers.get(mel_conv.output[0], []) if n.op_type == "Clip"),
        "mel floor Clip",
    )
    log_node = _single(
        (n for n in consumers.get(floor_clip.output[0], []) if n.op_type == "Log"),
        "mel Log",
    )
    return stft_conv, mel_conv, floor_clip, log_node, consumers


def fp16_frontend_scale(kernel, fbank):
    """Power-of-two kernel scale that keeps a full-scale sinusoid's mel power at FP16_MEL_TARGET."""
    taps = kernel.shape[2]
    bins = kernel.shape[0] // 2
    sample_index = np.arange(taps)
    frequencies = np.linspace(0.0, 0.5, 1601)
    phases = np.array([0.0, 0.25, 0.5, 0.75]) * np.pi
    frames = np.sin(
        2.0 * np.pi * frequencies[None, :, None] * sample_index[None, None, :]
        + phases[:, None, None]
    ).reshape(-1, taps)
    spectrum = kernel[:, 0, :] @ frames.T
    power = spectrum[:bins] ** 2 + spectrum[bins:] ** 2
    mel_peak = float((fbank[:, :, 0] @ power).max())
    if not np.isfinite(mel_peak) or mel_peak <= 0.0:
        raise ValueError(f"Invalid frontend mel peak {mel_peak}")
    return 2.0 ** math.floor(math.log2(math.sqrt(FP16_MEL_TARGET / mel_peak)))


def rescale_frontend_for_fp16(model):
    """Make the log-mel frontend FP16-safe while keeping its FP32 result.

    The waveform is peak-normalised, the STFT kernel is scaled by a power of two, and
    the log is corrected by 2*ln(peak) - 2*ln(scale), so no FP32 island is needed.
    """
    stft_conv, mel_conv, floor_clip, log_node, consumers = find_frontend_nodes(model)
    initializers = {item.name: item for item in model.graph.initializer}
    for name in (FRONTEND_KERNEL_NAME, FRONTEND_FBANK_NAME):
        if name not in initializers or len(consumers.get(name, [])) != 1:
            raise ValueError(f"Frontend weight {name!r} is missing or shared")
    kernel = numpy_helper.to_array(initializers[FRONTEND_KERNEL_NAME]).astype(np.float64)
    fbank = numpy_helper.to_array(initializers[FRONTEND_FBANK_NAME]).astype(np.float64)
    if kernel.ndim != 3 or kernel.shape[1] != 1 or fbank.ndim != 3 or fbank.shape[2] != 1:
        raise ValueError(f"Unexpected frontend kernel shapes {kernel.shape} / {fbank.shape}")

    scale = fp16_frontend_scale(kernel, fbank)
    initializers[FRONTEND_KERNEL_NAME].CopyFrom(
        numpy_helper.from_array((kernel * scale).astype(np.float32), FRONTEND_KERNEL_NAME)
    )

    waveform = stft_conv.input[0]
    audio_is_int16 = model.graph.input[0].type.tensor_type.elem_type == TensorProto.INT16
    peak_floor = FP16_FRONTEND_PEAK_FLOOR * (32768.0 if audio_is_int16 else 1.0)
    prefix = "/frontend_fp16/"
    existing_names = {node.name for node in model.graph.node}
    existing_names.update(item.name for item in model.graph.initializer)
    if any(name.startswith(prefix) for name in existing_names):
        raise ValueError("Frontend FP16 rescale was already applied")

    def scalar(key, value):
        name = prefix + key
        model.graph.initializer.append(
            numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)
        )
        return name

    peak_floor_name = scalar("peak_floor", peak_floor)
    one_name = scalar("one", 1.0)
    two_name = scalar("two", 2.0)
    ceiling_name = scalar("power_ceiling", FP16_POWER_CEILING)
    offset_name = scalar("log_offset", -2.0 * math.log(scale))
    log_floor_name = scalar("log_floor", math.log(RAW_POWER_FLOOR))

    def tensor(key):
        return prefix + key

    pre_nodes = [
        helper.make_node("Abs", [waveform], [tensor("abs")], name=prefix + "Abs"),
        helper.make_node("ReduceMax", [tensor("abs")], [tensor("peak")],
                         name=prefix + "ReduceMax", keepdims=0),
        helper.make_node("Clip", [tensor("peak"), peak_floor_name], [tensor("peak_eff")],
                         name=prefix + "PeakClip"),
        helper.make_node("Div", [one_name, tensor("peak_eff")], [tensor("gain")],
                         name=prefix + "Gain"),
        helper.make_node("Mul", [waveform, tensor("gain")], [tensor("normalized")],
                         name=prefix + "Normalize"),
    ]
    stft_index = next(i for i, n in enumerate(model.graph.node) if n.name == stft_conv.name)
    for offset, node in enumerate(pre_nodes):
        model.graph.node.insert(stft_index + offset, node)
    stft_conv = model.graph.node[stft_index + len(pre_nodes)]
    stft_conv.input[0] = tensor("normalized")

    old_floor_name = floor_clip.input[1] if len(floor_clip.input) > 1 else ""
    floor_clip.input[:] = [floor_clip.input[0], "", ceiling_name]
    final_log_output = log_node.output[0]
    log_node.output[0] = tensor("log_raw")
    log_index = next(i for i, n in enumerate(model.graph.node) if n.name == log_node.name)
    post_nodes = [
        helper.make_node("Log", [tensor("peak_eff")], [tensor("ln_peak")], name=prefix + "LogPeak"),
        helper.make_node("Mul", [tensor("ln_peak"), two_name], [tensor("ln_peak2")],
                         name=prefix + "LogPeakTwice"),
        helper.make_node("Add", [tensor("ln_peak2"), offset_name], [tensor("correction")],
                         name=prefix + "Correction"),
        helper.make_node("Add", [tensor("log_raw"), tensor("correction")], [tensor("log_shifted")],
                         name=prefix + "Shift"),
        helper.make_node("Clip", [tensor("log_shifted"), log_floor_name], [final_log_output],
                         name=prefix + "LogFloor"),
    ]
    for offset, node in enumerate(post_nodes, start=1):
        model.graph.node.insert(log_index + offset, node)

    if old_floor_name and not any(old_floor_name in node.input for node in model.graph.node):
        kept = [item for item in model.graph.initializer if item.name != old_floor_name]
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept)
    return scale


def require_pure_fp16(model, keep_io_types=True):
    """Reject any FP32 initializer or Cast that is not on a public input or output.

    With keep_io_types=False, FP32 public inputs and outputs are rejected as well.
    """
    float32_initializers = [
        item.name for item in model.graph.initializer if item.data_type == TensorProto.FLOAT
    ]
    if float32_initializers:
        raise ValueError(f"FP32 initializers remain in FP16 graph: {float32_initializers}")
    if not keep_io_types:
        float32_io = [
            value.name
            for value in (*model.graph.input, *model.graph.output)
            if value.type.tensor_type.elem_type == TensorProto.FLOAT
        ]
        if float32_io:
            raise ValueError(f"FP32 public I/O remains in pure FP16 graph: {float32_io}")
    allowed_cast_boundary = (
        {value.name for value in (*model.graph.input, *model.graph.output)}
        if keep_io_types
        else {
            value.name
            for value in model.graph.input
            if value.type.tensor_type.elem_type == TensorProto.INT16
        }
    )
    for node in model.graph.node:
        if node.op_type == "Cast" and not (set(node.input) | set(node.output)) & allowed_cast_boundary:
            raise ValueError(f"Unexpected Cast {node.name!r} breaks pure FP16 compute")


def convert_firered_to_fp16(model, model_type):
    rescale_frontend_for_fp16(model)
    converted, _ = convert_graph_to_fp16(
        model,
        force_fp16_initializers=True,
        keep_io_types=F16_KEEP_IO_TYPES,
    )
    return converted


def sync_audio_dtype_metadata(metadata, model):
    """Point input_audio_dtype at the model's actual audio input type."""
    dtype_names = {
        TensorProto.FLOAT16: "float16",
        TensorProto.FLOAT: "float",
        TensorProto.INT16: "int16",
    }
    audio_name = dtype_names[model.graph.input[0].type.tensor_type.elem_type]
    return tuple(
        (key, audio_name if key == "input_audio_dtype" else value)
        for key, value in metadata
    )


def attributes(node):
    return {
        attribute.name: helper.get_attribute_value(attribute)
        for attribute in node.attribute
    }


def value_info_map(model):
    inferred = shape_inference.infer_shapes(model)
    return {
        value.name: value
        for value in (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)
    }


def require_float_rank3(values, tensor_name, channel_count=None):
    value = values.get(tensor_name)
    if value is None:
        raise ValueError(f"Shape inference did not describe {tensor_name!r}")
    tensor_type = value.type.tensor_type
    if tensor_type.elem_type != TensorProto.FLOAT or len(tensor_type.shape.dim) != 3:
        raise ValueError(f"Expected float32 rank-3 tensor for {tensor_name!r}")
    shape = tensor_shape(value)
    if shape[0] != 1 or (channel_count is not None and shape[1] != channel_count):
        raise ValueError(f"Unexpected shape for {tensor_name!r}: {shape}")
    return shape


def validate_interface(model, model_type):
    inputs = graph_interface(model)["inputs"]
    outputs = graph_interface(model)["outputs"]
    audio_types = {
        TensorProto.FLOAT16,
        TensorProto.FLOAT,
        TensorProto.INT16,
    }
    float_types = {TensorProto.FLOAT, TensorProto.FLOAT16}
    if model_type == LOOKAHEAD_STREAM_MODEL_TYPE:
        if len(inputs) != 3 or len(outputs) != 3:
            raise ValueError(
                "Lookahead-Stream-VAD must have three inputs "
                "(audio, caches_in, flush) and three outputs "
                f"(probs, caches_out, valid_mask), got inputs={inputs}, outputs={outputs}"
            )
        audio, caches_in, flush = inputs
        probs, caches_out, valid_mask = outputs
        if audio[0] != "audio" or audio[1] not in audio_types or audio[2][:2] != (1, 1):
            raise ValueError(f"Unexpected Lookahead-Stream-VAD audio input: {audio}")
        if isinstance(audio[2][2], int):
            raise ValueError("Lookahead-Stream-VAD audio length must remain dynamic")
        if (
            caches_in[0] != "caches_in"
            or caches_in[1] not in float_types
            or len(caches_in[2]) != 3
            or caches_in[2][:2] != (1, 1)
            or not isinstance(caches_in[2][2], int)
            or caches_in[2][2] <= 0
        ):
            raise ValueError(f"Unexpected Lookahead-Stream-VAD caches_in: {caches_in}")
        if flush[0] != "flush" or flush[1] not in float_types or flush[2] != (1,):
            raise ValueError(f"Unexpected Lookahead-Stream-VAD flush input: {flush}")
        if probs[0] != "probs" or probs[1] not in float_types or probs[2][:2] != (1, 1):
            raise ValueError(f"Unexpected Lookahead-Stream-VAD probs output: {probs}")
        if isinstance(probs[2][2], int):
            raise ValueError("Lookahead-Stream-VAD probs length must remain dynamic")
        if caches_out != ("caches_out", caches_in[1], caches_in[2]):
            raise ValueError(
                f"Lookahead-Stream-VAD caches_out {caches_out} must match caches_in {caches_in}"
            )
        if (
            valid_mask[0] != "valid_mask"
            or valid_mask[1] not in float_types
            or valid_mask[2][:2] != (1, 1)
            or isinstance(valid_mask[2][2], int)
        ):
            raise ValueError(f"Unexpected Lookahead-Stream-VAD valid_mask output: {valid_mask}")
    elif model_type == "stream_vad":
        if len(inputs) != 2 or len(outputs) != 2:
            raise ValueError("Stream-VAD must have two inputs and two outputs")
        audio, caches = inputs
        probs, caches_out = outputs
        if audio[0] != "audio" or audio[1] not in audio_types or audio[2][:2] != (1, 1):
            raise ValueError(f"Unexpected Stream-VAD audio input: {audio}")
        if isinstance(audio[2][2], int):
            raise ValueError("Stream-VAD audio length must remain dynamic")
        if (
            caches[0] != "caches_in"
            or caches[1] not in float_types
            or caches[2] != (8, 1, 128, 19)
        ):
            raise ValueError(f"Unexpected Stream-VAD cache input: {caches}")
        if probs[0] != "probs" or probs[1] not in float_types or probs[2][:2] != (1, 1):
            raise ValueError(f"Unexpected Stream-VAD probability output: {probs}")
        if isinstance(probs[2][2], int):
            raise ValueError("Stream-VAD probability length must remain dynamic")
        if caches_out != ("caches_out", caches[1], (8, 1, 128, 19)):
            raise ValueError(f"Unexpected Stream-VAD cache output: {caches_out}")
    else:
        output_channels = 3 if model_type == "aed" else 1
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(
                f"Unexpected {model_type} interface: inputs={inputs}, outputs={outputs}"
            )
        audio = inputs[0]
        probs = outputs[0]
        if (
            audio[0] != "audio"
            or audio[1] not in audio_types
            or len(audio[2]) != 3
            or audio[2][:2] != (1, 1)
            or not isinstance(audio[2][2], (int, str))
        ):
            raise ValueError(f"Unexpected {model_type} audio input: {audio}")
        if (
            probs[0] != "probs"
            or probs[1] not in float_types
            or len(probs[2]) != 3
            or probs[2][:2] != (1, output_channels)
            or not isinstance(probs[2][2], (int, str))
        ):
            raise ValueError(f"Unexpected {model_type} probability output: {probs}")


def validate_raw_graph(model, model_type):
    validate_interface(model, model_type)
    if any(node.domain not in ("", "ai.onnx") for node in model.graph.node):
        raise ValueError("Raw graph contains a non-standard-domain node")
    standard_opsets = [
        item.version for item in model.opset_import if item.domain in ("", "ai.onnx")
    ]
    if standard_opsets != [20] or len(model.opset_import) != 1:
        raise ValueError("Expected exactly one ai.onnx opset-20 import")
    initializer_names = [item.name for item in model.graph.initializer]
    if len(initializer_names) != len(set(initializer_names)):
        raise ValueError("Raw graph contains duplicate initializer names")


def validate_slimmed_raw_graph(model, model_type):
    validate_raw_graph(model, model_type)
    profile = profile_for_model_type(model_type)
    hist = Counter(operator_histogram(model))
    for forbidden in ("Pad", "Constant", "Gather", "Shape", "Range", "Unsqueeze"):
        if hist[("ai.onnx", forbidden)] != 0:
            raise ValueError(
                f"Unexpected {forbidden} operator after ai.onnx slimming: {dict(hist)}"
            )
    if is_default_frontend_profile(model) and dict(hist) != EXPECTED_SLIM_RAW_OPERATORS[profile]:
        raise ValueError(
            f"Unexpected slimmed raw operator inventory for {profile}: {dict(hist)}"
        )


def _validate_common_post_rewrite(model, model_type):
    validate_interface(model, model_type)
    opsets = {(item.domain or "ai.onnx", item.version) for item in model.opset_import}
    if opsets != {("ai.onnx", 20), (MICROSOFT_DOMAIN, MICROSOFT_OPSET)}:
        raise ValueError(f"Unexpected optimized opset imports: {sorted(opsets)}")
    hist = Counter(operator_histogram(model))
    if hist[(MICROSOFT_DOMAIN, "FusedConv")] != 18:
        raise ValueError(f"Expected 18 FusedConv nodes, got {dict(hist)}")
    for forbidden in ("Pad", "Constant", "Gather", "Shape", "Range", "Unsqueeze", "Relu", "Sigmoid"):
        if hist[("ai.onnx", forbidden)] != 0:
            raise ValueError(f"Unexpected {forbidden} operator in optimized graph: {dict(hist)}")


def validate_rewritten_graph(model, model_type):
    profile = profile_for_model_type(model_type)
    _validate_common_post_rewrite(model, model_type)
    if is_default_frontend_profile(model) and operator_histogram(model) != EXPECTED_FINAL_OPERATORS[profile]:
        raise ValueError(
            f"Unexpected rewritten operator inventory: {operator_histogram(model)}"
        )
    if any(
        item.data_type not in (TensorProto.FLOAT, TensorProto.INT64)
        for item in model.graph.initializer
    ):
        raise ValueError("Expected rewritten initializers to be float32 or int64")
    onnx.checker.check_model(model, check_custom_domain=False)


def validate_rewritten_fp16_graph(model, model_type, keep_io_types=True):
    _validate_common_post_rewrite(model, model_type)
    float_types = {
        item.data_type
        for item in model.graph.initializer
        if item.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16)
    }
    if TensorProto.FLOAT16 not in float_types:
        raise ValueError("Expected FP16 initializers in converted FP16 graph")
    require_pure_fp16(model, keep_io_types)
    onnx.checker.check_model(model, check_custom_domain=False)


def validate_final_graph(model, model_type, use_fp16=False, keep_io_types=True):
    profile = profile_for_model_type(model_type)
    _validate_common_post_rewrite(model, model_type)
    if use_fp16:
        require_pure_fp16(model, keep_io_types)
        if not keep_io_types and is_default_fp16_frontend_profile(model):
            actual_operators = Counter(operator_histogram(model))
            expected_operators = Counter(EXPECTED_FINAL_FP16_OPERATORS[profile])
            if actual_operators != expected_operators:
                raise ValueError(
                    f"Unexpected slimmed FP16 operator inventory: {operator_histogram(model)}"
                )
            expected_initializer_types = EXPECTED_FINAL_FP16_INITIALIZER_TYPES[profile].copy()
            initializer_types = Counter(
                item.data_type for item in model.graph.initializer
            )
            if initializer_types != expected_initializer_types:
                raise ValueError(
                    f"Unexpected slimmed FP16 initializer types: {initializer_types}; "
                    f"expected {expected_initializer_types}"
                )
    elif is_default_frontend_profile(model):
        actual_operators = Counter(operator_histogram(model))
        expected_operators = Counter(EXPECTED_FINAL_OPERATORS[profile])
        if actual_operators != expected_operators:
            raise ValueError(
                f"Unexpected slimmed operator inventory: {operator_histogram(model)}"
            )

        expected_initializer_types = EXPECTED_FINAL_INITIALIZER_TYPES[profile].copy()
        initializer_types = Counter(
            item.data_type for item in model.graph.initializer
        )
        if initializer_types != expected_initializer_types:
            raise ValueError(
                f"Unexpected slimmed initializer types: {initializer_types}; "
                f"expected {expected_initializer_types}"
            )
    onnx.checker.check_model(model, check_custom_domain=False)


def model_type_from_metadata(model_path):
    metadata = read_source_metadata(model_path)
    task = metadata.get("task")
    try:
        return MODEL_TYPES_BY_TASK[task]
    except KeyError as error:
        raise ValueError(
            f"Cannot determine the FireRed model type for {model_path}: "
            f"unsupported or missing metadata task {task!r}"
        ) from error


def require_initializer(initializers, name, expected_shape):
    tensor = initializers.get(name)
    if tensor is None:
        raise ValueError(f"Missing immutable initializer {name!r}")
    array = numpy_helper.to_array(tensor)
    if array.dtype != np.float32 or array.shape != expected_shape:
        raise ValueError(
            f"Unexpected initializer {name!r}: {array.dtype} {array.shape}; "
            f"expected float32 {expected_shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"Initializer {name!r} contains NaN or Inf")
    return array


def find_activation_pairs(model, model_type, values, initializers, consumers):
    graph_outputs = {value.name for value in model.graph.output}
    pairs = []
    activation_counts = Counter()
    weight_shapes = Counter()
    matched_weights = set()
    for conv in model.graph.node:
        if conv.domain not in ("", "ai.onnx") or conv.op_type != "Conv":
            continue
        if len(conv.input) != 3 or len(conv.output) != 1:
            continue
        users = consumers.get(conv.output[0], [])
        if len(users) != 1 or users[0].domain not in ("", "ai.onnx"):
            continue
        activation = users[0]
        if activation.op_type not in ("Relu", "Sigmoid"):
            continue
        if (
            len(activation.input) != 1
            or len(activation.output) != 1
            or activation.input[0] != conv.output[0]
            or attributes(activation)
        ):
            raise ValueError(f"Malformed activation after {conv.name!r}")
        if attributes(conv) != STANDARD_CONV_ATTRIBUTES:
            raise ValueError(f"Unexpected pointwise Conv attributes at {conv.name!r}")

        weight_tensor = initializers.get(conv.input[1])
        if weight_tensor is None:
            raise ValueError(f"Pointwise Conv {conv.name!r} has a mutable weight")
        weight_shape = tuple(weight_tensor.dims)
        weight = require_initializer(initializers, conv.input[1], weight_shape)
        if weight.ndim != 3 or weight.shape[2] != 1 or weight.shape[1] not in (80, 128, 256):
            raise ValueError(f"Unexpected pointwise weight shape at {conv.name!r}: {weight.shape}")
        require_initializer(initializers, conv.input[2], (weight.shape[0],))
        require_float_rank3(values, conv.input[0], weight.shape[1])
        require_float_rank3(values, conv.output[0], weight.shape[0])
        require_float_rank3(values, activation.output[0], weight.shape[0])
        if conv.output[0] in graph_outputs:
            raise ValueError(f"Intermediate Conv output {conv.output[0]!r} is public")
        if activation.op_type == "Sigmoid" and activation.output[0] not in graph_outputs:
            raise ValueError("The matched Sigmoid is not the public probability output")
        if conv.input[1] in matched_weights:
            raise ValueError(f"Initializer {conv.input[1]!r} is matched more than once")

        pairs.append((conv, activation))
        activation_counts[activation.op_type] += 1
        weight_shapes[weight_shape] += 1
        matched_weights.add(conv.input[1])

    output_channels = 3 if model_type == "aed" else 1
    expected_shapes = Counter(
        {
            (256, 80, 1): 1,
            (128, 256, 1): 1,
            (256, 128, 1): 8,
            (output_channels, 256, 1): 1,
        }
    )
    if activation_counts != Counter({"Relu": 10, "Sigmoid": 1}):
        raise ValueError(f"Expected 10 Relu and 1 Sigmoid pair, got {activation_counts}")
    if weight_shapes != expected_shapes:
        raise ValueError(f"Unexpected activation weight inventory: {weight_shapes}")
    if len(pairs) != 11 or len(matched_weights) != 11:
        raise ValueError("Activation fusion candidates are incomplete or ambiguous")
    return pairs


def find_residual_pairs(model, model_type, values, initializers, consumers):
    profile = profile_for_model_type(model_type)
    if profile == "stream_vad":
        expected_weight_shape = (128, 1, 20)
        expected_attributes = {
            "dilations": [1],
            "group": 128,
            "kernel_shape": [20],
            "pads": [0, 0],
            "strides": [1],
        }
    elif profile == LOOKAHEAD_STREAM_MODEL_TYPE:
        expected_weight_shape = (128, 1, 40)
        expected_attributes = {
            "dilations": [1],
            "group": 128,
            "kernel_shape": [40],
            "pads": [0, 0],
            "strides": [1],
        }
    else:
        expected_weight_shape = (128, 1, 40)
        expected_attributes = {
            "dilations": [1],
            "group": 128,
            "kernel_shape": [40],
            "pads": [19, 20],
            "strides": [1],
        }

    pairs = []
    matched_weights = set()
    for conv in model.graph.node:
        if conv.domain not in ("", "ai.onnx") or conv.op_type != "Conv":
            continue
        if len(conv.input) != 2 or len(conv.output) != 1:
            continue
        weight = initializers.get(conv.input[1])
        if weight is None or tuple(weight.dims) != expected_weight_shape:
            continue
        users = consumers.get(conv.output[0], [])
        if len(users) != 1 or users[0].domain not in ("", "ai.onnx"):
            continue
        add = users[0]
        if add.op_type != "Add":
            continue
        if len(add.input) != 2 or len(add.output) != 1 or attributes(add):
            raise ValueError(f"Malformed residual Add after {conv.name!r}")
        if attributes(conv) != expected_attributes:
            raise ValueError(f"Unexpected memory Conv attributes at {conv.name!r}: {attributes(conv)}")
        require_initializer(initializers, conv.input[1], expected_weight_shape)
        other_inputs = [name for name in add.input if name != conv.output[0]]
        if len(other_inputs) != 1:
            raise ValueError(f"Residual Add at {add.name!r} is ambiguous")
        residual_name = other_inputs[0]
        require_float_rank3(values, conv.input[0], 128)
        require_float_rank3(values, conv.output[0], 128)
        require_float_rank3(values, residual_name, 128)
        require_float_rank3(values, add.output[0], 128)
        if conv.input[1] in matched_weights:
            raise ValueError(f"Memory initializer {conv.input[1]!r} is matched twice")
        pairs.append((conv, add, residual_name))
        matched_weights.add(conv.input[1])

    expected_count = EXPECTED_RESIDUAL_PAIRS[profile]
    if len(pairs) != expected_count or len(matched_weights) != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} memory Conv-Add pairs, got {len(pairs)}"
        )
    return pairs


def unique_node_name(existing_names, source_name, suffix):
    if not source_name:
        raise ValueError("Cannot generate an auditable fused name from an unnamed Conv")
    candidate = source_name + suffix
    if candidate in existing_names:
        raise ValueError(f"Cannot generate collision-free node name {candidate!r}")
    existing_names.add(candidate)
    return candidate


def rewrite_graph(model, model_type):
    original_interface = graph_interface(model)
    original_initializer_names = tuple(item.name for item in model.graph.initializer)
    original_histogram = Counter(operator_histogram(model))
    original_metadata = metadata_properties(model)
    values = value_info_map(model)
    _, consumers = graph_maps(model)
    initializers = {item.name: item for item in model.graph.initializer}
    activation_pairs = find_activation_pairs(
        model, model_type, values, initializers, consumers
    )
    residual_pairs = find_residual_pairs(
        model, model_type, values, initializers, consumers
    )

    replacements = {}
    removed_ids = set()
    stale_value_names = set()
    existing_names = {node.name for node in model.graph.node if node.name}
    activation_outputs = []
    residual_outputs = []

    for conv, activation in activation_pairs:
        fused = helper.make_node(
            "FusedConv",
            list(conv.input),
            list(activation.output),
            name=unique_node_name(existing_names, conv.name, f"_Fused{activation.op_type}"),
            domain=MICROSOFT_DOMAIN,
            activation=activation.op_type,
            **attributes(conv),
        )
        replacements[id(conv)] = fused
        removed_ids.update((id(conv), id(activation)))
        stale_value_names.add(conv.output[0])
        activation_outputs.extend(activation.output)

    for conv, add, residual_name in residual_pairs:
        fused = helper.make_node(
            "FusedConv",
            [conv.input[0], conv.input[1], "", residual_name],
            list(add.output),
            name=unique_node_name(existing_names, conv.name, "_FusedResidual"),
            domain=MICROSOFT_DOMAIN,
            **attributes(conv),
        )
        replacements[id(add)] = fused
        removed_ids.update((id(conv), id(add)))
        stale_value_names.add(conv.output[0])
        residual_outputs.extend(add.output)

    rewritten_nodes = []
    for node in model.graph.node:
        replacement = replacements.get(id(node))
        if replacement is not None:
            rewritten_nodes.append(replacement)
        elif id(node) not in removed_ids:
            rewritten_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)

    retained_value_info = [
        value for value in model.graph.value_info if value.name not in stale_value_names
    ]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_value_info)
    model.opset_import.append(helper.make_opsetid(MICROSOFT_DOMAIN, MICROSOFT_OPSET))

    if graph_interface(model) != original_interface:
        raise RuntimeError("Rewrite changed graph input/output names, types, or shapes")
    if tuple(item.name for item in model.graph.initializer) != original_initializer_names:
        raise RuntimeError("Rewrite changed initializer names or ordering")
    if metadata_properties(model) != original_metadata:
        raise RuntimeError("Rewrite changed model metadata")
    if len(model.graph.initializer) != len(original_initializer_names):
        raise RuntimeError("Rewrite unexpectedly added or removed an initializer")
    expected_histogram = original_histogram.copy()
    for _, activation in activation_pairs:
        expected_histogram[("ai.onnx", "Conv")] -= 1
        expected_histogram[("ai.onnx", activation.op_type)] -= 1
    for _, _, _ in residual_pairs:
        expected_histogram[("ai.onnx", "Conv")] -= 1
        expected_histogram[("ai.onnx", "Add")] -= 1
    expected_histogram[(MICROSOFT_DOMAIN, "FusedConv")] += (
        len(activation_pairs) + len(residual_pairs)
    )
    expected_histogram = +expected_histogram
    if Counter(operator_histogram(model)) != expected_histogram:
        raise RuntimeError(
            f"Final operator histogram changed: {operator_histogram(model)}; "
            f"expected {dict(expected_histogram)}"
        )
    if len(model.opset_import) != 2:
        raise RuntimeError("Final graph has unexpected opset imports")
    onnx.checker.check_model(model, check_custom_domain=False)
    return (
        activation_outputs,
        residual_outputs,
        len(stale_value_names),
        len(activation_pairs),
        len(residual_pairs),
    )


def comparison_metrics(expected, actual):
    difference = np.abs(expected - actual)
    finite = difference[np.isfinite(difference)]
    max_abs = float(finite.max()) if finite.size else 0.0
    mean_abs = float(finite.mean()) if finite.size else 0.0
    denominator = np.maximum(np.abs(expected), np.float32(1e-10))
    relative = difference / denominator
    finite_relative = relative[np.isfinite(relative)]
    max_relative = float(finite_relative.max()) if finite_relative.size else 0.0
    expected_flat = expected[np.isfinite(expected)].astype(np.float64, copy=False).ravel()
    actual_flat = actual[np.isfinite(actual)].astype(np.float64, copy=False).ravel()
    denominator_cosine = np.linalg.norm(expected_flat) * np.linalg.norm(actual_flat)
    if denominator_cosine == 0.0:
        cosine = 1.0 if np.array_equal(expected_flat, actual_flat) else 0.0
    else:
        cosine = float(np.dot(expected_flat, actual_flat) / denominator_cosine)
    return max_abs, mean_abs, max_relative, cosine


def build_firered_session_options(graph_opt_level, *, disable_nchwc_only=True):
    """Build SessionOptions aligned with SessionPolicy::FIRERED."""
    options = ort.SessionOptions()
    options.log_severity_level = 4
    options.log_verbosity_level = 4
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    options.enable_cpu_mem_arena = True
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = graph_opt_level
    configs = {
        "session.set_denormal_as_zero": "1",
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
        "session.enable_quant_qdq_cleanup": "1",
        "session.qdq_matmulnbits_accuracy_level": "4",
        "session.use_device_allocator_for_initializers": "1",
        "session.graph_optimizations_loop_level": "2",
        "optimization.enable_gelu_approximation": "1",
        "optimization.minimal_build_optimizations": "",
        "optimization.enable_cast_chain_elimination": "1",
        "optimization.disable_specified_optimizers": (
            FIRERED_CPU_DISABLED_OPTIMIZERS if disable_nchwc_only else ""
        ),
    }
    for key, value in configs.items():
        options.add_session_config_entry(key, value)
    return options


def build_firered_run_options():
    run_options = ort.RunOptions()
    run_options.log_severity_level = 4
    run_options.log_verbosity_level = 4
    run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")
    return run_options


def _run_lookahead_eof_stream(session, audio_1d, metadata, run_options=None):
    """Stream an utterance using exact steady-block + single EOF tail + flush_steps rules."""
    in_sr = int(metadata.get("input_sample_rate", 16000))
    model_sr = int(metadata.get("model_sample_rate", 16000))
    win = int(metadata.get("window_length_samples", 400))
    hop = int(metadata.get("hop_length_samples", 160))
    audio_cache = int(metadata["audio_cache_samples"])
    total_lookahead = int(metadata["total_lookahead_frames"])

    window_in = max(1, int(np.ceil(win * in_sr / model_sr)))
    min_chunk = max(1, int(np.ceil((win + 1 - audio_cache) * in_sr / model_sr)))
    block = int(round(in_sr * 0.200))
    steady_out = 1 + (audio_cache + int(block * model_sr / in_sr) - (win + 1)) // hop
    flush_steps = (total_lookahead + steady_out - 1) // steady_out

    onnx_dtypes = {
        "tensor(float16)": np.float16,
        "tensor(float)": np.float32,
        "tensor(int16)": np.int16,
    }
    inputs = session.get_inputs()
    audio_dtype = onnx_dtypes[inputs[0].type]
    cache_dtype = onnx_dtypes[inputs[1].type]
    flush_dtype = onnx_dtypes[inputs[2].type]
    cache_shape = tuple(inputs[1].shape)

    n = int(audio_1d.shape[0])
    if n < window_in:
        return np.zeros((0,), dtype=np.float32)

    audio_cast = audio_1d.astype(audio_dtype, copy=False)
    caches = np.zeros(cache_shape, dtype=cache_dtype)
    flush_zero = np.array([0.0], dtype=flush_dtype)
    flush_one = np.array([1.0], dtype=flush_dtype)
    collected = []

    full_blocks = n // block
    for idx in range(full_blocks):
        chunk = audio_cast[idx * block:(idx + 1) * block].reshape(1, 1, block)
        probs, caches, valid_mask = session.run(
            None,
            {"audio": chunk, "caches_in": caches, "flush": flush_zero},
            run_options=run_options,
        )
        mask = valid_mask.reshape(-1) > 0.5
        if np.any(mask):
            collected.append(probs.reshape(-1)[mask].astype(np.float32))

    rem = n % block
    min_tail = window_in if full_blocks == 0 else min_chunk
    if rem >= min_tail:
        tail = audio_cast[full_blocks * block:].reshape(1, 1, rem)
        probs, caches, valid_mask = session.run(
            None,
            {"audio": tail, "caches_in": caches, "flush": flush_zero},
            run_options=run_options,
        )
        mask = valid_mask.reshape(-1) > 0.5
        if np.any(mask):
            collected.append(probs.reshape(-1)[mask].astype(np.float32))

    zero_block = np.zeros((1, 1, block), dtype=audio_dtype)
    for _ in range(flush_steps):
        probs, caches, valid_mask = session.run(
            None,
            {"audio": zero_block, "caches_in": caches, "flush": flush_one},
            run_options=run_options,
        )
        mask = valid_mask.reshape(-1) > 0.5
        if np.any(mask):
            collected.append(probs.reshape(-1)[mask].astype(np.float32))

    if not collected:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(collected, axis=0)


def validate_outputs(
    raw_session,
    final_session,
    inputs,
    case_name,
    use_fp16,
    model_type=None,
    run_options=None,
    raw_outputs=None,
):
    final_dtypes = {
        "tensor(float16)": np.float16,
        "tensor(float)": np.float32,
        "tensor(int16)": np.int16,
    }
    final_inputs = {
        item.name: inputs[item.name].astype(final_dtypes[item.type], copy=False)
        for item in final_session.get_inputs()
    }
    if raw_outputs is None:
        raw_outputs = raw_session.run(None, inputs)
    final_outputs = final_session.run(None, final_inputs, run_options=run_options)
    metrics = []
    for metadata, raw_output, final_output in zip(
        raw_session.get_outputs(), raw_outputs, final_outputs
    ):
        if use_fp16 and raw_output.dtype == np.float32 and final_output.dtype == np.float16:
            final_output = final_output.astype(np.float32)
        if raw_output.shape != final_output.shape or raw_output.dtype != final_output.dtype:
            raise RuntimeError(f"Runtime contract changed for {metadata.name!r} in {case_name}")
        if not np.array_equal(np.isnan(raw_output), np.isnan(final_output)):
            raise RuntimeError(f"NaN behavior changed for {metadata.name!r} in {case_name}")
        if not np.array_equal(np.isinf(raw_output), np.isinf(final_output)):
            raise RuntimeError(f"Inf behavior changed for {metadata.name!r} in {case_name}")
        max_abs, mean_abs, max_relative, cosine = comparison_metrics(
            raw_output, final_output
        )
        if use_fp16:
            limits = FP16_OUTPUT_LIMITS.get(metadata.name)
            if limits is None:
                raise RuntimeError(
                    f"No FP16 validation limits are defined for {metadata.name!r}"
                )
            max_abs_limit, mean_abs_limit, cosine_limit = limits
            if (
                max_abs > max_abs_limit
                or mean_abs > mean_abs_limit
                or cosine < cosine_limit
            ):
                raise RuntimeError(
                    f"FP16 output {metadata.name!r} exceeded quality limits in "
                    f"{case_name}: max_abs={max_abs} (limit {max_abs_limit}), "
                    f"mean_abs={mean_abs} (limit {mean_abs_limit}), "
                    f"cosine={cosine} (minimum {cosine_limit})"
                )
        elif raw_output.dtype == np.float16:
            # Same-precision FP16 comparison (e.g. ORT_DISABLE_ALL vs SessionPolicy::FIRERED):
            # 1 ULP in float16 is ~9.77e-4 relative; caches_out carries un-normalized activations.
            if metadata.name == "caches_out":
                rtol, atol = 5e-3, 5e-2
            else:
                rtol, atol = 2e-3, 2e-3
            if not np.allclose(
                raw_output.astype(np.float32),
                final_output.astype(np.float32),
                rtol=rtol,
                atol=atol,
                equal_nan=True,
            ):
                raise RuntimeError(
                    f"FP16 runtime output {metadata.name!r} changed in {case_name}: "
                    f"max_abs={max_abs}, max_relative={max_relative}"
                )
        else:
            tol = (
                1e-4
                if model_type == LOOKAHEAD_STREAM_MODEL_TYPE and metadata.name == "caches_out"
                else 1e-5
            )
            if not np.allclose(
                raw_output,
                final_output,
                rtol=tol,
                atol=tol,
                equal_nan=True,
            ):
                raise RuntimeError(
                    f"Runtime output {metadata.name!r} changed in {case_name}: "
                    f"max_abs={max_abs}, max_relative={max_relative}"
                )
        metrics.append((metadata.name, max_abs, mean_abs, max_relative, cosine))
    return metrics


def validate_runtime(raw_path, final_path, model_type, use_fp16=False):
    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CPUExecutionProvider is unavailable")

    raw_resolved = Path(raw_path).resolve()
    final_resolved = Path(final_path).resolve()
    same_model_path = raw_resolved == final_resolved

    disabled_options = build_firered_session_options(
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        disable_nchwc_only=False,
    )
    policy_options = build_firered_session_options(
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        disable_nchwc_only=True,
    )
    run_options = build_firered_run_options()
    raw_session = ort.InferenceSession(
        str(raw_resolved),
        sess_options=disabled_options,
        providers=["CPUExecutionProvider"],
    )
    final_policy_session = ort.InferenceSession(
        str(final_resolved),
        sess_options=policy_options,
        providers=["CPUExecutionProvider"],
    )
    candidate_sessions = []
    if not same_model_path:
        final_disabled_session = ort.InferenceSession(
            str(final_resolved),
            sess_options=disabled_options,
            providers=["CPUExecutionProvider"],
        )
        candidate_sessions.append(("ORT_DISABLE_ALL", final_disabled_session, run_options))
    candidate_sessions.append(("SessionPolicy::FIRERED", final_policy_session, run_options))

    raw_input_names = [item.name for item in raw_session.get_inputs()]
    raw_output_names = [item.name for item in raw_session.get_outputs()]
    for _, candidate_session, _ in candidate_sessions:
        if raw_input_names != [
            item.name for item in candidate_session.get_inputs()
        ] or raw_output_names != [
            item.name for item in candidate_session.get_outputs()
        ]:
            raise RuntimeError("Final runtime interface differs from the raw graph")

    generator = np.random.default_rng(20260721)
    metadata = read_source_metadata(raw_resolved)
    input_sample_rate = int(metadata.get("input_sample_rate", 16000))
    model_sample_rate = int(metadata.get("model_sample_rate", 16000))
    window_length = int(metadata.get("window_length_samples", 400))
    hop_length = int(metadata.get("hop_length_samples", 160))
    nominal_audio_length = int(metadata.get("input_audio_length", input_sample_rate))
    minimum_audio_length = max(
        1,
        int(np.ceil(window_length * input_sample_rate / model_sample_rate)),
    )
    audio_metadata = raw_session.get_inputs()[0]
    audio_dtype = {
        "tensor(float16)": np.float16,
        "tensor(float)": np.float32,
        "tensor(int16)": np.int16,
    }.get(audio_metadata.type)
    if audio_dtype is None:
        raise TypeError(f"Unsupported FireRed audio input type: {audio_metadata.type}")
    raw_output_is_fp16 = raw_session.get_outputs()[0].type == "tensor(float16)"

    def make_audio(length, mode="random"):
        shape = (1, 1, length)
        if mode == "silence":
            return np.zeros(shape, dtype=audio_dtype)
        if audio_dtype == np.int16:
            audio = generator.integers(
                -32768, 32768, size=shape, dtype=np.int16)
        else:
            audio = generator.uniform(-1.0, 1.0, size=shape).astype(audio_dtype)
        if mode == "impulse":
            audio.fill(0)
            audio[0, 0, length // 2] = 32767 if audio_dtype == np.int16 else 1.0
        return audio

    cases = []
    min_lh_len = None
    if model_type == LOOKAHEAD_STREAM_MODEL_TYPE:
        cache_metadata = raw_session.get_inputs()[1]
        flush_metadata = raw_session.get_inputs()[2]
        cache_shape = tuple(cache_metadata.shape)
        float_dtypes = {
            "tensor(float16)": np.float16,
            "tensor(float)": np.float32,
        }
        cache_dtype = float_dtypes.get(cache_metadata.type)
        flush_dtype = float_dtypes.get(flush_metadata.type)
        if cache_dtype is None or flush_dtype is None:
            raise TypeError(
                f"Unsupported Lookahead-Stream-VAD cache/flush types: "
                f"{cache_metadata.type}, {flush_metadata.type}"
            )
        audio_cache_samples = int(metadata["audio_cache_samples"])
        min_lh_len = max(
            1,
            int(
                np.ceil(
                    (window_length + 1 - audio_cache_samples)
                    * input_sample_rate
                    / model_sample_rate
                )
            ),
        )
        nom_lh_len = max(min_lh_len, int(round(input_sample_rate * 0.160)))
        steady_lh_len = max(min_lh_len, input_sample_rate // 5)
        warm_caches = np.zeros(cache_shape, dtype=cache_dtype)
        flush_zero = np.array([0.0], dtype=flush_dtype)
        for _ in range(12):
            _, warm_caches, _ = raw_session.run(
                None,
                {
                    "audio": make_audio(nom_lh_len),
                    "caches_in": warm_caches,
                    "flush": flush_zero,
                },
                run_options=run_options,
            )
        test_specs = (
            (min_lh_len, False, 0.0, "random"),
            (nom_lh_len, False, 0.0, "random"),
            (nom_lh_len, True, 0.0, "random"),
            (nom_lh_len, True, 1.0, "random"),
            (steady_lh_len, True, 0.0, "random"),
            (steady_lh_len, False, 0.0, "silence"),
        )
        for idx, (audio_len, pop_cache, flush_val, mode) in enumerate(test_specs):
            caches = (
                warm_caches.copy()
                if pop_cache
                else np.zeros(cache_shape, dtype=cache_dtype)
            )
            cases.append(
                (
                    f"case_{idx}_len={audio_len}_cache={pop_cache}_flush={flush_val}_{mode}",
                    {
                        "audio": make_audio(audio_len, mode),
                        "caches_in": caches,
                        "flush": np.array([flush_val], dtype=flush_dtype),
                    },
                )
            )
    elif model_type == "stream_vad":
        cache_metadata = raw_session.get_inputs()[1]
        cache_shape = tuple(cache_metadata.shape)
        if not all(isinstance(dimension, int) for dimension in cache_shape):
            raise ValueError(f"Stream-VAD cache shape must be static: {cache_shape}")
        cache_dtype = {
            "tensor(float16)": np.float16,
            "tensor(float)": np.float32,
        }.get(cache_metadata.type)
        if cache_dtype is None:
            raise TypeError(f"Unsupported Stream-VAD cache type: {cache_metadata.type}")
        stream_lengths = (
            minimum_audio_length,
            minimum_audio_length + 1,
            max(minimum_audio_length, nominal_audio_length),
            max(minimum_audio_length, nominal_audio_length + input_sample_rate // 100),
            max(minimum_audio_length, input_sample_rate),
        )
        for audio_length, populated_cache in zip(
            stream_lengths,
            (False, True, False, True, True),
        ):
            cases.append(
                (
                    f"length={audio_length},populated_cache={populated_cache}",
                    {
                        "audio": make_audio(audio_length, "random"),
                        "caches_in": (
                            generator.standard_normal(cache_shape).astype(cache_dtype)
                            if populated_cache
                            else np.zeros(cache_shape, dtype=cache_dtype)
                        ),
                    },
                )
            )
    else:
        configured_length = audio_metadata.shape[-1]
        if not isinstance(configured_length, int):
            configured_length = max(minimum_audio_length, nominal_audio_length)
        cases = [
            ("random", {"audio": make_audio(configured_length, "random")}),
            ("silence", {"audio": make_audio(configured_length, "silence")}),
            ("impulse", {"audio": make_audio(configured_length, "impulse")}),
        ]

    # Run raw_session once per case and reuse across candidate sessions.
    cached_raw_outputs = [
        raw_session.run(None, inputs, run_options=run_options)
        for _, inputs in cases
    ]
    aggregate = {}
    for session_label, candidate_session, active_run_options in candidate_sessions:
        for (case_name, inputs), raw_outputs in zip(cases, cached_raw_outputs):
            for output_name, max_abs, mean_abs, max_relative, cosine in validate_outputs(
                raw_session,
                candidate_session,
                inputs,
                f"{session_label}:{case_name}",
                use_fp16,
                model_type=model_type,
                run_options=active_run_options,
                raw_outputs=raw_outputs,
            ):
                previous = aggregate.get(output_name, (0.0, 0.0, 0.0, 1.0))
                aggregate[output_name] = (
                    max(previous[0], max_abs),
                    max(previous[1], mean_abs),
                    max(previous[2], max_relative),
                    min(previous[3], cosine),
                )

    validated_count = len(cases)
    if model_type == LOOKAHEAD_STREAM_MODEL_TYPE:
        block_samples = int(round(input_sample_rate * 0.200))
        eof_lengths = (
            max(0, minimum_audio_length - 1),
            minimum_audio_length,
            block_samples + min_lh_len - 1,
            block_samples + min_lh_len,
            block_samples * 2 + int(round(input_sample_rate * 0.055)),
        )
        for eof_len in eof_lengths:
            eof_audio = make_audio(eof_len, "random").reshape(-1)
            raw_probs = _run_lookahead_eof_stream(
                raw_session, eof_audio, metadata, run_options=run_options
            )
            pol_probs = _run_lookahead_eof_stream(
                final_policy_session, eof_audio, metadata, run_options=run_options
            )
            expected_frames = (
                0
                if eof_len < minimum_audio_length
                else 1
                + (
                    int(eof_len * model_sample_rate / input_sample_rate)
                    - window_length
                )
                // hop_length
            )
            if raw_probs.shape != (expected_frames,) or pol_probs.shape != (expected_frames,):
                raise RuntimeError(
                    f"Lookahead EOF stream frame count mismatch for len={eof_len}: "
                    f"raw={raw_probs.shape}, policy={pol_probs.shape}, expected=({expected_frames},)"
                )
            if not np.isfinite(pol_probs).all():
                raise RuntimeError(
                    f"Lookahead EOF stream produced non-finite probs for len={eof_len}"
                )
            max_abs, mean_abs, max_relative, cosine = comparison_metrics(
                raw_probs, pol_probs
            )
            if use_fp16:
                max_abs_limit, mean_abs_limit, cosine_limit = FP16_OUTPUT_LIMITS["probs"]
                if (
                    max_abs > max_abs_limit
                    or mean_abs > mean_abs_limit
                    or cosine < cosine_limit
                ):
                    raise RuntimeError(
                        f"Lookahead EOF stream exceeded FP16 limits for len={eof_len}: "
                        f"max_abs={max_abs}, mean_abs={mean_abs}, cosine={cosine}"
                    )
            elif raw_output_is_fp16:
                if not np.allclose(raw_probs, pol_probs, rtol=2e-3, atol=2e-3):
                    raise RuntimeError(
                        f"FP16 Lookahead EOF stream changed for len={eof_len}: max_abs={max_abs}"
                    )
            elif not np.allclose(raw_probs, pol_probs, rtol=1e-5, atol=1e-5):
                raise RuntimeError(
                    f"Lookahead EOF stream changed for len={eof_len}: max_abs={max_abs}"
                )
            previous = aggregate.get("probs", (0.0, 0.0, 0.0, 1.0))
            aggregate["probs"] = (
                max(previous[0], max_abs),
                max(previous[1], mean_abs),
                max(previous[2], max_relative),
                min(previous[3], cosine),
            )
            validated_count += 1

    return validated_count, aggregate


def restore_metadata_props(model, expected_metadata):
    del model.metadata_props[:]
    for key, value in expected_metadata:
        model.metadata_props.add(key=key, value=value)


def publish_model(
    model,
    source_path,
    final_path,
    model_type,
    *,
    final_is_fp16,
    compare_as_fp16,
    expected_interface,
    expected_metadata,
    source_digest,
    prefix,
):
    final_interface = graph_interface(model)
    for side in ("inputs", "outputs"):
        if [(n, s) for n, _, s in final_interface[side]] != [
            (n, s) for n, _, s in expected_interface[side]
        ]:
            raise RuntimeError(f"Public {side} names or shapes differ from the source model")
    final_metadata = sync_audio_dtype_metadata(expected_metadata, model)
    with atomic_model_path(final_path, prefix=prefix) as staged_path:
        onnx.save(model, staged_path, save_as_external_data=False)
        staged_model = simplify_onnx(staged_path, no_shape_infer=True)
        restore_static_interface(staged_model, expected_interface)
        restore_metadata_props(staged_model, final_metadata)
        onnx.save(staged_model, staged_path, save_as_external_data=False)
        validate_final_graph(
            staged_model, model_type, use_fp16=final_is_fp16, keep_io_types=F16_KEEP_IO_TYPES
        )
        if graph_interface(staged_model) != final_interface:
            raise RuntimeError("Onnxslim changed the public graph interface")
        if metadata_properties(staged_model) != final_metadata:
            raise RuntimeError("Onnxslim changed model metadata")
        validated_cases, metrics = validate_runtime(
            source_path,
            staged_path,
            model_type,
            use_fp16=compare_as_fp16,
        )
        if file_sha256(source_path) != source_digest:
            raise RuntimeError("Source model changed while optimization was running")
    metadata_path_for_model(final_path).unlink(missing_ok=True)
    return staged_model, validated_cases, metrics


def print_runtime_metrics(metrics):
    for output_name, values in metrics.items():
        print(
            f"Runtime {output_name}: max_abs={values[0]:.3e}, "
            f"max_mean_abs={values[1]:.3e}, max_relative={values[2]:.3e}, "
            f"min_cosine={values[3]:.12f}"
        )


def optimize_graph(
    raw_path,
    final_path,
    model_type,
    remove_source=True,
    use_fp16=ENABLE_FP16,
):
    import tempfile as _tempfile

    raw_path = Path(raw_path).resolve()
    final_path = Path(final_path).resolve()
    profile_for_model_type(model_type)
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)

    raw_digest = file_sha256(raw_path)
    raw_model = onnx.load(raw_path, load_external_data=True)
    expected_interface = graph_interface(raw_model)
    expected_metadata = metadata_properties(raw_model)
    validate_raw_graph(raw_model, model_type)
    original_node_count = len(raw_model.graph.node)
    del raw_model

    with _tempfile.TemporaryDirectory(prefix="firered_preslim_", dir=final_path.parent) as tmp_dir:
        preslim_path = Path(tmp_dir) / f"{final_path.stem}_preslim.onnx"
        model = simplify_onnx(raw_path, preslim_path, no_shape_infer=False)

    restore_static_interface(model, expected_interface)
    restore_metadata_props(model, expected_metadata)
    validate_slimmed_raw_graph(model, model_type)

    (
        activation_outputs,
        residual_outputs,
        stale_value_count,
        candidate_activation_count,
        candidate_residual_count,
    ) = rewrite_graph(model, model_type)
    validate_rewritten_graph(model, model_type)
    if use_fp16:
        model = convert_firered_to_fp16(model, model_type)
        validate_rewritten_fp16_graph(model, model_type, F16_KEEP_IO_TYPES)

    pre_publish_nodes = len(model.graph.node)
    pre_publish_inits = len(model.graph.initializer)
    staged_model, validated_cases, metrics = publish_model(
        model,
        raw_path,
        final_path,
        model_type,
        final_is_fp16=use_fp16,
        compare_as_fp16=use_fp16,
        expected_interface=expected_interface,
        expected_metadata=expected_metadata,
        source_digest=raw_digest,
        prefix="firered_fusedconv_",
    )
    final_node_count = len(staged_model.graph.node)
    final_initializer_count = len(staged_model.graph.initializer)

    raw_metadata_path = metadata_path_for_model(raw_path)
    if remove_source and raw_path != final_path:
        raw_path.unlink()
        raw_metadata_path.unlink(missing_ok=True)
    print(f"Matched activation candidates: {candidate_activation_count} (10 Relu, 1 Sigmoid)")
    print(f"Matched memory Conv-Add candidates: {candidate_residual_count}")
    print(
        f"Inserted {MICROSOFT_DOMAIN}::FusedConv nodes: "
        f"{len(activation_outputs) + len(residual_outputs)}"
    )
    print(
        f"Applied onnxslim: {pre_publish_nodes} -> {final_node_count} nodes; "
        f"{pre_publish_inits} -> {final_initializer_count} initializers"
    )
    print(f"Deleted stale value_info entries: {stale_value_count}")
    print(f"Nodes: {original_node_count} -> {final_node_count}")
    print(f"Added opset import: {MICROSOFT_DOMAIN} {MICROSOFT_OPSET}")
    print(
        f"Precision: {'FP16' if use_fp16 else 'FP32'}"
        f"{' (FP16 I/O)' if use_fp16 and not F16_KEEP_IO_TYPES else ''}"
    )
    print_runtime_metrics(metrics)
    print(
        f"Validated {validated_cases} raw/final cases on ONNX Runtime "
        f"{ORT_VERSION} CPUExecutionProvider (ORT_DISABLE_ALL + SessionPolicy::FIRERED)"
    )
    if raw_path == final_path:
        print(f"Optimized model replaced in place: {final_path}")
    elif remove_source:
        print(f"Removed source model after validated replacement: {raw_path}")
    else:
        print(f"Preserved source model: {raw_path}")
    print(f"Final model written: {final_path}")


def optimize_exported_models(
    model_folder=MODEL_FOLDER,
    optimized_folder=OPTIMIZED_FOLDER,
    use_fp16=ENABLE_FP16,
):
    enabled_by_type = {
        "vad": OPTIMIZE_VAD,
        "aed": OPTIMIZE_AED,
        "stream_vad": OPTIMIZE_STREAM_VAD,
        LOOKAHEAD_STREAM_MODEL_TYPE: OPTIMIZE_LOOKAHEAD_STREAM_VAD,
    }
    model_folder = Path(model_folder).resolve()
    optimized_folder = Path(optimized_folder).resolve()
    if model_folder == optimized_folder:
        raise ValueError("Source and optimized model folders must be different")
    discovered_paths = sorted(
        path
        for path in model_folder.glob("*.onnx")
        if not path.stem.endswith("_Metadata")
    )
    if not discovered_paths:
        raise FileNotFoundError(f"No ONNX models found in {model_folder}")

    raw_paths = [path for path in discovered_paths if path.stem.endswith("_raw")]
    raw_targets = {
        path.with_name(f"{path.stem.removesuffix('_raw')}.onnx")
        for path in raw_paths
    }
    all_jobs = [
        (
            path,
            optimized_folder / f"{path.stem.removesuffix('_raw')}.onnx",
        )
        for path in raw_paths
    ]
    all_jobs.extend(
        (path, optimized_folder / path.name)
        for path in discovered_paths
        if path not in raw_paths and path not in raw_targets
    )
    if len({final_path for _, final_path in all_jobs}) != len(all_jobs):
        raise ValueError("Multiple exported models map to the same final ONNX path")

    jobs = []
    skipped_names = []
    for source_path, final_path in all_jobs:
        model_type = model_type_from_metadata(source_path)
        if enabled_by_type.get(model_type, True):
            jobs.append((source_path, final_path, model_type))
        else:
            skipped_names.append(source_path.name)

    if not jobs:
        print("No models enabled for optimization (all OPTIMIZE_* flags are False).")
        return

    optimized_folder.mkdir(parents=True, exist_ok=True)
    print(f"Using installed ONNX Runtime {ORT_VERSION}")
    print(f"Found {len(jobs)} enabled exported model(s) in {model_folder}")
    print(f"Writing optimized models to {optimized_folder}")
    for source_path, final_path, model_type in jobs:
        model = onnx.load(source_path, load_external_data=True)
        already_optimized = any(
            node.domain == MICROSOFT_DOMAIN and node.op_type == "FusedConv"
            for node in model.graph.node
        )
        if already_optimized:
            source_digest = file_sha256(source_path)
            expected_interface = graph_interface(model)
            expected_metadata = metadata_properties(model)
            floating_initializer_types = {
                item.data_type
                for item in model.graph.initializer
                if item.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16)
            }
            source_is_fp16 = TensorProto.FLOAT16 in floating_initializer_types
            source_is_slimmed = not any(
                node.domain in ("", "ai.onnx") and node.op_type == "Constant"
                for node in model.graph.node
            )
            if source_is_slimmed:
                validate_final_graph(
                    model, model_type, use_fp16=source_is_fp16, keep_io_types=F16_KEEP_IO_TYPES
                )
            elif source_is_fp16:
                validate_rewritten_fp16_graph(model, model_type, F16_KEEP_IO_TYPES)
            else:
                validate_rewritten_graph(model, model_type)
            convert_to_fp16 = use_fp16 and not source_is_fp16
            if convert_to_fp16:
                model = convert_firered_to_fp16(model, model_type)
            final_is_fp16 = source_is_fp16 or convert_to_fp16
            pre_slim_node_count = len(model.graph.node)
            pre_slim_initializer_count = len(model.graph.initializer)
            staged_model, validated_cases, metrics = publish_model(
                model,
                source_path,
                final_path,
                model_type,
                final_is_fp16=final_is_fp16,
                compare_as_fp16=convert_to_fp16,
                expected_interface=expected_interface,
                expected_metadata=expected_metadata,
                source_digest=source_digest,
                prefix="firered_validated_",
            )
            print(
                f"Applied onnxslim: {pre_slim_node_count} -> "
                f"{len(staged_model.graph.node)} nodes; "
                f"{pre_slim_initializer_count} -> "
                f"{len(staged_model.graph.initializer)} initializers"
            )
            print_runtime_metrics(metrics)
            if convert_to_fp16:
                print(
                    f"Converted to FP16 and validated {validated_cases} case(s): "
                    f"{final_path}"
                )
            elif source_is_fp16:
                print(
                    f"Slimmed FP16 graph and validated {validated_cases} case(s): "
                    f"{final_path}"
                )
            else:
                print(
                    f"Slimmed FP32 graph and validated {validated_cases} case(s): "
                    f"{final_path}"
                )
        else:
            optimize_graph(
                source_path,
                final_path,
                model_type,
                remove_source=False,
                use_fp16=use_fp16,
            )

    remaining_source_models = sorted(
        path
        for path in model_folder.glob("*.onnx")
        if not path.stem.endswith("_Metadata")
    )
    if remaining_source_models != discovered_paths:
        raise RuntimeError(
            f"Source model inventory changed unexpectedly: {remaining_source_models}"
        )
    if skipped_names:
        print(
            f"Preserved existing optimized model(s) untouched: {', '.join(skipped_names)}"
        )
    print(f"Optimized and validated {len(jobs)} model(s)")


def _validate_embedded_metadata(model, model_type, model_path):
    """Validate that embedded metadata_props agree with the graph interface and task."""
    metadata_map = {item.key: item.value for item in model.metadata_props}
    reader = MetadataReader(metadata_map)
    for key in REQUIRED_VAD_METADATA_KEYS:
        reader.string(key, required=True)

    dtype_names = {
        TensorProto.FLOAT16: "float16",
        TensorProto.FLOAT: "float",
        TensorProto.INT16: "int16",
    }
    audio_input = model.graph.input[0]
    actual_audio_dtype = dtype_names.get(audio_input.type.tensor_type.elem_type)
    meta_audio_dtype = reader.string("input_audio_dtype", required=True).lower()
    if meta_audio_dtype.startswith("tensor(") and meta_audio_dtype.endswith(")"):
        meta_audio_dtype = meta_audio_dtype[7:-1]
    if actual_audio_dtype != meta_audio_dtype:
        raise ValueError(
            f"Metadata input_audio_dtype={meta_audio_dtype!r} disagrees with "
            f"graph audio input type {actual_audio_dtype!r} in {model_path}."
        )

    audio_shape = tensor_shape(audio_input)
    model_dynamic = not isinstance(audio_shape[-1], int)
    meta_dynamic = reader.required_bool("dynamic_axes")
    if model_dynamic != meta_dynamic:
        raise ValueError(
            f"Metadata dynamic_axes={meta_dynamic} disagrees with graph shape {audio_shape} in {model_path}."
        )
    if not model_dynamic and reader.required_int("input_audio_length") != audio_shape[-1]:
        raise ValueError(
            f"Metadata input_audio_length disagrees with static graph length {audio_shape[-1]} in {model_path}."
        )
    if reader.required_int("opset") != 20:
        raise ValueError(f"Expected metadata opset=20 in {model_path}.")
    if model_type == "aed":
        labels = reader.string("event_labels", required=True).split(",")
        out_channels = tensor_shape(model.graph.output[0])[1]
        if len(labels) != out_channels:
            raise ValueError(
                f"AED metadata event_labels ({len(labels)}) disagrees with output channels ({out_channels})."
            )
    elif model_type == LOOKAHEAD_STREAM_MODEL_TYPE:
        for key in (
            "window_length_samples",
            "hop_length_samples",
            "audio_cache_samples",
            "total_lookback_frames",
            "total_lookahead_frames",
            "pipeline_delay_frames",
            "total_cache_elements",
        ):
            if reader.required_int(key) <= 0:
                raise ValueError(f"Lookahead metadata {key!r} must be positive in {model_path}.")
        cache_elems = tensor_shape(model.graph.input[1])[2]
        if reader.required_int("total_cache_elements") != cache_elems:
            raise ValueError(
                f"Metadata total_cache_elements={reader.required_int('total_cache_elements')} "
                f"disagrees with caches_in shape dim {cache_elems} in {model_path}."
            )


def verify_optimized_model(model_path, reference_raw_path=None):
    """Non-destructively verify an optimized FireRed ONNX model against graph & SessionPolicy::FIRERED contracts."""
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    model_type = model_type_from_metadata(model_path)
    model = onnx.load(str(model_path), load_external_data=True)
    floating_types = {
        item.data_type
        for item in model.graph.initializer
        if item.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16)
    }
    model_is_fp16 = TensorProto.FLOAT16 in floating_types
    io_is_fp32 = any(
        value.type.tensor_type.elem_type == TensorProto.FLOAT
        for value in (*model.graph.input, *model.graph.output)
    )
    validate_final_graph(
        model,
        model_type,
        use_fp16=model_is_fp16,
        keep_io_types=io_is_fp32,
    )
    _validate_embedded_metadata(model, model_type, model_path)

    compare_path = (
        Path(reference_raw_path).expanduser().resolve()
        if reference_raw_path is not None
        else model_path
    )
    compare_as_fp16 = False
    if reference_raw_path is not None and model_is_fp16 and compare_path != model_path:
        raw_model = onnx.load(str(compare_path), load_external_data=False)
        raw_is_fp32 = any(
            item.data_type == TensorProto.FLOAT for item in raw_model.graph.initializer
        )
        compare_as_fp16 = raw_is_fp32
        del raw_model
    validated_cases, metrics = validate_runtime(
        compare_path,
        model_path,
        model_type,
        use_fp16=compare_as_fp16,
    )
    print(
        f"Verified {model_path.name} ({model_type}, "
        f"{'FP16' if model_is_fp16 else 'FP32'}"
        f"{' pure I/O' if model_is_fp16 and not io_is_fp32 else ''}, "
        f"nodes={len(model.graph.node)}, inits={len(model.graph.initializer)}, "
        f"sha256={file_sha256(model_path)})"
    )
    print_runtime_metrics(metrics)
    print(
        f"Passed {validated_cases} case(s) under ORT_DISABLE_ALL and SessionPolicy::FIRERED "
        f"(enable_cast_chain_elimination=1, disabled={FIRERED_CPU_DISABLED_OPTIMIZERS})"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Optimize or verify FireRedVAD ONNX models."
    )
    parser.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Verify an existing optimized ONNX model without writing files.",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Optional raw FP32 model path to compare against when using --verify.",
    )
    args = parser.parse_args()
    if args.verify is not None:
        verify_optimized_model(args.verify, reference_raw_path=args.raw)
    else:
        optimize_exported_models()


if __name__ == "__main__":
    main()
