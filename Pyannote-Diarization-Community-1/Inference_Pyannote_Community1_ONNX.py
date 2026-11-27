import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "Example_Audio.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
from Example_Audio import model_audio_path
from vad_onnx_metadata import (
    community1_metadata_path,
    parse_community1_metadata,
)


script_dir = Path(__file__).resolve().parent
ONNX_MODEL_DIR = script_dir / "Pyannote_Community1_Optimized"
TEST_AUDIO = Path(model_audio_path("pyannote_community1"))

# ONNX Runtime settings. An empty provider list explicitly selects CPU.
ORT_ACCELERATE_PROVIDERS = []
ORT_LOG = False
MAX_THREADS = 1
DEVICE_ID = 0
DISABLE_CPU_EP_FALLBACK = False  # Dynamic shape/control nodes require CPU EP.
CPU_DISABLE_MATMUL_ADD_FUSION = False
CPU_DISABLE_NCHWC = False
CPU_EXTRA_DISABLED_OPTIMIZERS: list[str] = []
CPU_FP16_DISABLED_OPTIMIZERS = (
    "MatMulAddFusion",
    "NchwcTransformer",
    "ConvAddActivationFusion",
    "MatmulTransposeFusion",
)

# Diarization settings.
NUM_SPEAKERS = None
MIN_SPEAKERS = None
MAX_SPEAKERS = None
USE_AUDIO_NORMALIZER = False
NORMALIZE_TARGET_RMS = 4096.0
FALLBACK_FINITE_BLOCK_ROWS = 4096
JSON_PATH = None
RTTM_PATH = None
EXCLUSIVE_RTTM_PATH = None
AHC_BACKEND = "auto"  # ["auto", "onnx", "scipy"]

METADATA_KEY = "pyannote.community1"
MODEL_ID = "pyannote/speaker-diarization-community-1"
MODEL_NAMES = {
    "frontend": "segmentation_embedding.onnx",
    "backend": "vbx_clustering_diarization.onnx",
}
OPTIONAL_MODEL_NAMES = {
    "ahc": "ahc_initial_clustering.onnx",
}
ALL_MODEL_NAMES = {
    **MODEL_NAMES,
    **OPTIONAL_MODEL_NAMES,
}
PCM16_SCALE = np.float32(1.0 / 32768.0)
_ORT_AUDIO_DTYPES = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(int16)": np.int16,
}
_FLOAT_TYPES = ("tensor(float)", "tensor(float16)")
_ORT_TENSOR_DTYPES = {
    **_ORT_AUDIO_DTYPES,
    "tensor(bool)": np.bool_,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
}
_METADATA_AUDIO_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    "int16": np.int16,
}


@dataclass(frozen=True)
class FrameGrid:
    start: float
    duration: float
    step: float

    def middle(self, index: int) -> float:
        return self.start + index * self.step + 0.5 * self.duration


@dataclass(frozen=True)
class SpeechTurn:
    start: float
    end: float
    speaker: str


@dataclass
class LoadedAudio:
    waveform: np.ndarray
    sample_rate: int
    source_sample_rate: int
    source_channels: int
    duration: float


@dataclass
class DiarizationResult:
    diarization: list[SpeechTurn]
    exclusive_diarization: list[SpeechTurn]
    speaker_embeddings: np.ndarray

    def serialize(self, elapsed: float) -> dict:
        def serialize_turns(turns: list[SpeechTurn]) -> list[dict]:
            return [
                {
                    "start": round(turn.start, 3),
                    "end": round(turn.end, 3),
                    "speaker": turn.speaker,
                }
                for turn in turns
            ]

        return {
            "diarization": serialize_turns(self.diarization),
            "exclusive_diarization": serialize_turns(
                self.exclusive_diarization
            ),
            "elapsed_seconds": round(elapsed, 6),
            "speaker_embeddings": self.speaker_embeddings.tolist(),
        }


def unique_metadata_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate metadata key: {key}")
        result[key] = value
    return result


def metadata_count(metadata: dict, key: str, minimum: int = 1) -> int:
    value = metadata[key]
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise ValueError(f"{key}: expected an exact numeric count")
    if not minimum <= value <= np.iinfo(np.int32).max or int(value) != value:
        raise ValueError(f"{key}: invalid count")
    return int(value)


def read_metadata(session: ort.InferenceSession, component: str) -> dict:
    raw = session.get_modelmeta().custom_metadata_map.get(METADATA_KEY)
    if raw is None:
        raise ValueError(
            f"{component} model has no {METADATA_KEY!r} metadata. "
            "Re-export it with Export_Pyannote_Community1.py."
        )
    try:
        metadata = json.loads(raw, parse_float=Decimal, object_pairs_hook=unique_metadata_pairs)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid {component} model metadata: {error}") from error
    if metadata.get("component") != component:
        raise ValueError(
            f"Expected {component!r} model, got {metadata.get('component')!r}."
        )
    if metadata.get("model_id") != MODEL_ID:
        raise ValueError(
            f"Unexpected model_id in {component} metadata: "
            f"{metadata.get('model_id')!r}."
        )
    if type(metadata.get("format_version")) is not int or metadata["format_version"] != 5:
        raise ValueError(
            f"{component} requires the supported format-5 model contract."
        )
    return metadata


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_package_metadata(model_dir: Path) -> tuple[Path, dict]:
    metadata_path = community1_metadata_path(model_dir)
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Required Community-1 metadata model is missing: {metadata_path}. "
            "Re-export with Export_Pyannote_Community1.py."
        )
    session = ort.InferenceSession(
        str(metadata_path), create_session_options(["CPUExecutionProvider"]), providers=["CPUExecutionProvider"]
    )
    try:
        manifest = parse_community1_metadata(
            session.get_modelmeta().custom_metadata_map
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid Community-1 package metadata in {metadata_path}: {error}"
        ) from error
    return metadata_path, manifest


def validate_package_metadata(
    manifest: dict,
    model_paths: dict[str, Path],
    component_metadata: dict[str, dict],
) -> None:
    models = manifest["models"]
    allowed_sets = (set(MODEL_NAMES), set(ALL_MODEL_NAMES))
    if set(models) not in allowed_sets:
        raise ValueError(
            f"Community-1 metadata describes {sorted(models)}, expected "
            f"{sorted(MODEL_NAMES)} or {sorted(ALL_MODEL_NAMES)}."
        )
    for component, details in models.items():
        path = model_paths[component]
        if details.get("file") != path.name:
            raise ValueError(
                f"Community-1 {component} filename mismatch: "
                f"{details.get('file')!r} != {path.name!r}."
            )
        expected_hash = details.get("sha256")
        actual_hash = sha256(path)
        if expected_hash != actual_hash:
            raise ValueError(
                f"Community-1 {component} SHA-256 mismatch for {path}."
            )
        embedded = component_metadata[component]
        for key in ("component", "format_version", "model_id"):
            if details.get(key) != embedded.get(key):
                raise ValueError(
                    f"Community-1 {component} {key} metadata does not match "
                    "the package carrier."
                )


def resolve_model_path(model_dir: Path, component: str) -> Path:
    path = model_dir / ALL_MODEL_NAMES[component]
    if path.is_file():
        return path
    raise FileNotFoundError(
        f"Could not find the {component} ONNX model under {model_dir}."
    )


def resolve_providers(
    requested: list[str],
) -> tuple[list[str], list[dict], str]:
    available = ort.get_available_providers()
    providers = list(dict.fromkeys(requested)) or ["CPUExecutionProvider"]
    unavailable = [provider for provider in providers if provider not in available]
    if unavailable:
        raise ValueError(
            f"Unavailable ONNX Runtime providers: {unavailable}. "
            f"Available providers: {available}"
        )

    provider_options = []
    for provider in providers:
        if provider == "OpenVINOExecutionProvider":
            provider_options.append(
                {
                    "device_type": "CPU",
                    "precision": "ACCURACY",
                    "num_of_threads": MAX_THREADS or 8,
                    "num_streams": 1,
                    "enable_opencl_throttling": False,
                    "enable_qdq_optimizer": False,
                    "disable_dynamic_shapes": False,
                }
            )
        elif provider == "CUDAExecutionProvider":
            provider_options.append(
                {
                    "device_id": DEVICE_ID,
                    "gpu_mem_limit": 24 * 1024 * 1024 * 1024,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                    "sdpa_kernel": "2",
                    "use_tf32": "1",
                    "fuse_conv_bias": "0",
                    "cudnn_conv_use_max_workspace": "1",
                    "cudnn_conv1d_pad_to_nc1d": "0",
                    "tunable_op_enable": "0",
                    "tunable_op_tuning_enable": "0",
                    "do_copy_in_default_stream": "0",
                    "enable_cuda_graph": "0",
                    "prefer_nhwc": "0",
                }
            )
        elif provider == "DmlExecutionProvider":
            provider_options.append(
                {
                    "device_id": DEVICE_ID,
                    "performance_preference": "high_performance",
                    "device_filter": "gpu",
                    "disable_metacommands": "false",
                    "enable_graph_capture": "false",
                    "enable_graph_serialization": "false",
                }
            )
        else:
            provider_options.append({})

    primary = providers[0]
    if primary in {"CUDAExecutionProvider", "TensorrtExecutionProvider"}:
        device_type = "cuda"
    elif primary == "DmlExecutionProvider":
        device_type = "dml"
    else:
        device_type = "cpu"
    return providers, provider_options, device_type


def create_session_options(providers: list[str]) -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.log_severity_level = 0 if ORT_LOG else 2
    options.log_verbosity_level = 4
    options.inter_op_num_threads = MAX_THREADS
    options.intra_op_num_threads = MAX_THREADS
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    entries = {
        "session.set_denormal_as_zero": "1",
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
        "session.enable_quant_qdq_cleanup": "1",
        "session.use_device_allocator_for_initializers": "1",
        "session.graph_optimizations_loop_level": "2",
        "optimization.enable_gelu_approximation": "1",
        "optimization.enable_cast_chain_elimination": "1",
    }
    if DISABLE_CPU_EP_FALLBACK and "CPUExecutionProvider" not in providers:
        entries["session.disable_cpu_ep_fallback"] = "1"
    for key, value in entries.items():
        options.add_session_config_entry(key, value)
    return options


def create_run_options() -> ort.RunOptions:
    options = ort.RunOptions()
    options.log_severity_level = 0 if ORT_LOG else 4
    options.log_verbosity_level = 4
    options.add_run_config_entry("disable_synchronize_execution_providers", "0")
    return options


def _iter_graphs(graph):
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == attr.GRAPH:
                yield from _iter_graphs(attr.g)
            elif attr.type == attr.GRAPHS:
                for child in attr.graphs:
                    yield from _iter_graphs(child)


def _model_uses_float16(path: Path) -> bool:
    import onnx

    fp16_type = onnx.TensorProto.FLOAT16
    model = onnx.load(str(path), load_external_data=False)
    raw = {item.key: item.value for item in model.metadata_props}.get(METADATA_KEY)
    if raw is not None:
        try:
            parsed = json.loads(raw, object_pairs_hook=unique_metadata_pairs)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and parsed.get("internal_precision") == "float16":
            return True
    for graph in _iter_graphs(model.graph):
        for initializer in graph.initializer:
            if initializer.data_type == fp16_type:
                return True
        for collection in (graph.input, graph.output, graph.value_info):
            for value_info in collection:
                if value_info.type.tensor_type.elem_type == fp16_type:
                    return True
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == fp16_type:
                    return True
                if attr.type == onnx.AttributeProto.TENSORS and any(
                    tensor.data_type == fp16_type for tensor in attr.tensors
                ):
                    return True
    return False


def disabled_optimizers(
    providers: list[str], path: Path | None = None
) -> list[str] | None:
    if set(providers) != {"CPUExecutionProvider"}:
        return None
    disabled = []
    if CPU_DISABLE_MATMUL_ADD_FUSION:
        disabled.append("MatMulAddFusion")
    if CPU_DISABLE_NCHWC:
        disabled.append("NchwcTransformer")
    disabled.extend(CPU_EXTRA_DISABLED_OPTIMIZERS)
    if path is not None and _model_uses_float16(path):
        for name in CPU_FP16_DISABLED_OPTIMIZERS:
            if name not in disabled:
                disabled.append(name)
    return disabled or None


def create_session(
    path: Path,
    providers: list[str],
    provider_options: list[dict],
) -> ort.InferenceSession:
    return ort.InferenceSession(
        str(path),
        sess_options=create_session_options(providers),
        providers=providers,
        provider_options=provider_options,
        disabled_optimizers=disabled_optimizers(providers, path),
    )


def audio_normalizer(
    audio: np.ndarray, target_value: float = NORMALIZE_TARGET_RMS
) -> np.ndarray:
    normalized = audio.astype(np.float32)
    rms = np.sqrt(np.mean(normalized * normalized, dtype=np.float32))
    normalized *= np.float32(target_value) / (rms + np.float32(1e-7))
    np.clip(normalized, -32768.0, 32767.0, out=normalized)
    return normalized.astype(np.int16)


def load_audio(path: Path, target_sample_rate: int) -> LoadedAudio:
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    try:
        source = AudioSegment.from_file(path).set_sample_width(2)
    except (CouldntDecodeError, OSError) as error:
        raise RuntimeError(f"Could not decode {path}: {error}") from error

    source_sample_rate = source.frame_rate
    source_channels = source.channels
    duration = source.frame_count() / source_sample_rate
    converted = source.set_channels(1).set_frame_rate(target_sample_rate)
    audio = np.frombuffer(
        converted.raw_data,
        dtype="<i2",
    )
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    if USE_AUDIO_NORMALIZER:
        audio = audio_normalizer(audio)
    return LoadedAudio(
        waveform=np.ascontiguousarray(audio, dtype=np.int16),
        sample_rate=target_sample_rate,
        source_sample_rate=source_sample_rate,
        source_channels=source_channels,
        duration=duration,
    )


def resolve_audio_dtype(input_type: str, metadata: dict) -> type[np.generic]:
    if input_type not in _ORT_AUDIO_DTYPES:
        raise ValueError(f"Unsupported ONNX waveform input type: {input_type!r}.")
    metadata_name = str(metadata.get("input_dtype", "")).lower()
    if metadata_name not in _METADATA_AUDIO_DTYPES:
        raise ValueError(
            f"Unsupported input_dtype in model metadata: {metadata_name!r}."
        )
    input_dtype = _ORT_AUDIO_DTYPES[input_type]
    if input_dtype != _METADATA_AUDIO_DTYPES[metadata_name]:
        raise ValueError(
            "ONNX waveform input type disagrees with embedded input_dtype metadata."
        )
    return input_dtype


def numpy_dtype_from_onnx_type(type_name: str) -> type[np.generic]:
    try:
        return _ORT_TENSOR_DTYPES[type_name]
    except KeyError as error:
        raise TypeError(f"Unsupported ONNX tensor type: {type_name}") from error


def resolve_tensor_shape(
    node_arg, *dynamic_extents: int
) -> tuple[int, ...]:
    dynamic_axes = [
        axis
        for axis, dimension in enumerate(node_arg.shape)
        if not isinstance(dimension, int)
    ]
    if len(dynamic_axes) != len(dynamic_extents):
        raise ValueError(
            f"Tensor {node_arg.name!r} shape {node_arg.shape} requires "
            f"{len(dynamic_axes)} dynamic extents, got {len(dynamic_extents)}."
        )
    extent_by_axis = dict(zip(dynamic_axes, dynamic_extents))
    return tuple(
        dimension if isinstance(dimension, int) else extent_by_axis[axis]
        for axis, dimension in enumerate(node_arg.shape)
    )


def validate_runtime_shape(node_arg, runtime_shape: tuple[int, ...]) -> None:
    if len(node_arg.shape) != len(runtime_shape):
        raise ValueError(
            f"Tensor {node_arg.name!r} expects rank {len(node_arg.shape)}, "
            f"got shape {runtime_shape}."
        )
    for dimension, runtime_dimension in zip(node_arg.shape, runtime_shape):
        if isinstance(dimension, int) and dimension != runtime_dimension:
            raise ValueError(
                f"Tensor {node_arg.name!r} expects shape {node_arg.shape}, "
                f"got shape {runtime_shape}."
            )


def prepare_waveform_input(
    waveform: np.ndarray,
    input_metadata,
    output: np.ndarray | None = None,
) -> np.ndarray:
    input_dtype = numpy_dtype_from_onnx_type(input_metadata.type)
    dynamic_axes = sum(
        not isinstance(dimension, int) for dimension in input_metadata.shape
    )
    if dynamic_axes > 1:
        raise ValueError(
            f"Waveform input has ambiguous dynamic shape {input_metadata.shape}."
        )
    shape = resolve_tensor_shape(
        input_metadata, *((waveform.size,) if dynamic_axes else ())
    )
    if input_dtype == np.int16:
        return np.ascontiguousarray(
            waveform.reshape(shape), dtype=input_dtype
        )

    if output is None or output.shape != shape or output.dtype != input_dtype:
        output = np.empty(shape, dtype=input_dtype)
    np.multiply(
        waveform,
        PCM16_SCALE,
        out=output.reshape(-1),
        casting="unsafe",
    )
    return output


def create_device_value(array: np.ndarray, device_type: str) -> ort.OrtValue:
    return ort.OrtValue.ortvalue_from_numpy(
        np.ascontiguousarray(array), device_type, DEVICE_ID
    )


def run_iobinding(
    session: ort.InferenceSession,
    inputs: dict[str, ort.OrtValue],
    device_type: str,
    run_options: ort.RunOptions,
    host_outputs: frozenset[str] = frozenset(),
    binding: ort.IOBinding | None = None,
    output_names: list[str] | None = None,
) -> list[ort.OrtValue]:
    if binding is None:
        binding = session.io_binding()
    else:
        binding.clear_binding_inputs()
        binding.clear_binding_outputs()
    for name, value in inputs.items():
        binding.bind_ortvalue_input(name, value)
    if output_names is None:
        output_names = [output.name for output in session.get_outputs()]
    for output_name in output_names:
        if output_name in host_outputs:
            binding.bind_output(output_name, "cpu", 0)
        else:
            binding.bind_output(output_name, device_type, DEVICE_ID)
    session.run_with_iobinding(binding, run_options=run_options)
    return binding.get_outputs()


def initialize_clusters(normalized: np.ndarray, threshold: np.float32) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage

    dendrogram = linkage(
        normalized.astype(np.float32, copy=False),
        method="centroid",
        metric="euclidean",
    )
    initial = fcluster(dendrogram, float(threshold), criterion="distance")
    initial -= 1
    return np.ascontiguousarray(initial, dtype=np.int32)


def resolve_cluster_target(
    num_clusters: int | None,
    min_clusters: int,
    max_clusters: float,
    automatic_clusters: int,
) -> int | None:
    if automatic_clusters < min_clusters:
        return min_clusters
    if automatic_clusters > max_clusters:
        return int(max_clusters)
    return num_clusters


def binarize_turns(
    diarization: np.ndarray,
    frames: FrameGrid,
    state_buffer: np.ndarray | None = None,
    change_buffer: np.ndarray | None = None,
) -> list[tuple[float, float, int]]:
    if diarization.shape[0] == 0:
        return []

    last_frame = diarization.shape[0] - 1
    if state_buffer is None or state_buffer.size < diarization.shape[0]:
        state_buffer = np.empty(diarization.shape[0], dtype=np.bool_)
    else:
        state_buffer = state_buffer[: diarization.shape[0]]
    if change_buffer is None or change_buffer.size < last_frame:
        change_buffer = np.empty(last_frame, dtype=np.bool_)
    else:
        change_buffer = change_buffer[:last_frame]
    turns = []
    for speaker, scores in enumerate(diarization.T):
        np.not_equal(scores, 0.5, out=state_buffer)
        states = state_buffer
        decisive_count = np.count_nonzero(states)
        if decisive_count == 0:
            continue
        if decisive_count == scores.size:
            np.greater(scores, 0.5, out=states)
            decisive = None
            first_frame = 0
        else:
            decisive = np.flatnonzero(states)
            states = scores[decisive] > 0.5
            first_frame = int(decisive[0])

        num_comparisons = states.size - 1
        np.not_equal(
            states[1:],
            states[:-1],
            out=change_buffer[:num_comparisons],
        )
        change_positions = np.flatnonzero(
            change_buffer[:num_comparisons]
        )
        change_positions += 1
        start_frame = first_frame if states[0] else None
        for position in change_positions:
            frame = int(position if decisive is None else decisive[position])
            if states[position]:
                start_frame = frame
                continue
            if start_frame is None:
                continue
            turns.append(
                (
                    frames.middle(int(start_frame)),
                    frames.middle(frame),
                    speaker,
                )
            )
            start_frame = None
        if start_frame is not None:
            turns.append(
                (
                    frames.middle(int(start_frame)),
                    frames.middle(last_frame),
                    speaker,
                )
            )
    return sorted(turns, key=lambda turn: (turn[0], turn[1], turn[2]))


def label_turns(
    regular: list[tuple[float, float, int]],
    exclusive: list[tuple[float, float, int]],
    centroids: np.ndarray,
) -> tuple[list[SpeechTurn], list[SpeechTurn], np.ndarray]:
    labels = sorted({speaker for _, _, speaker in regular})
    mapping = {
        speaker: f"SPEAKER_{index:02d}"
        for index, speaker in enumerate(labels)
    }
    for _, _, speaker in exclusive:
        if speaker not in mapping:
            mapping[speaker] = f"SPEAKER_{len(mapping):02d}"
            labels.append(speaker)

    maximum_label = max(labels, default=-1)
    if maximum_label >= centroids.shape[0]:
        centroids = np.pad(
            centroids,
            ((0, maximum_label + 1 - centroids.shape[0]), (0, 0)),
        )
    if not labels:
        ordered_centroids = np.zeros(
            (0, centroids.shape[1]), dtype=centroids.dtype
        )
    elif all(label == index for index, label in enumerate(labels)):
        ordered_centroids = centroids[: len(labels)]
    else:
        ordered_centroids = centroids[labels]
    regular_turns = [
        SpeechTurn(start, end, mapping[speaker])
        for start, end, speaker in regular
    ]
    exclusive_turns = [
        SpeechTurn(start, end, mapping[speaker])
        for start, end, speaker in exclusive
    ]
    return regular_turns, exclusive_turns, ordered_centroids


class Community1DevicePipeline:
    FRONTEND_INPUTS = [
        "waveform_hop",
        "valid_samples",
        "state_in",
    ]
    FRONTEND_OUTPUTS = [
        "window_valid",
        "window_index",
        "segmentations",
        "inactive_speakers",
        "embeddings",
        "train_embeddings",
        "train_features",
        "normalized_train_embeddings",
        "state_out",
    ]
    BACKEND_INPUTS = [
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
    ]
    BACKEND_OUTPUTS = [
        "centroids",
        "regular_diarization",
        "exclusive_diarization",
    ]
    BACKEND_HOST_OUTPUTS = frozenset(BACKEND_OUTPUTS)
    AHC_INPUTS = [
        "normalized_train_embeddings",
        "threshold",
    ]
    AHC_OUTPUTS = [
        "initial_clusters",
        "initial_cluster_ids",
    ]

    def __init__(
        self,
        frontend_session: ort.InferenceSession,
        backend_session: ort.InferenceSession,
        frontend_metadata: dict,
        backend_metadata: dict,
        device_type: str,
        ahc_session: ort.InferenceSession | None = None,
        ahc_metadata: dict | None = None,
    ):
        self.frontend_session = frontend_session
        self.backend_session = backend_session
        self.ahc_session = ahc_session
        self.frontend_binding = frontend_session.io_binding()
        self.backend_binding = backend_session.io_binding()
        self.ahc_binding = (
            ahc_session.io_binding() if ahc_session is not None else None
        )
        self.device_type = device_type
        self.run_options = create_run_options()
        self.sample_rate = metadata_count(frontend_metadata, "sample_rate")
        self.num_samples = metadata_count(frontend_metadata, "num_samples")
        self.hop_samples = metadata_count(frontend_metadata, "hop_samples")
        self.warmup_hops = metadata_count(frontend_metadata, "warmup_hops")
        self.flush_hops = metadata_count(frontend_metadata, "flush_hops", 0)
        self.state_size = metadata_count(frontend_metadata, "state_size")
        self.max_stream_steps = metadata_count(frontend_metadata, "max_stream_steps")
        exhausted_raw = frontend_metadata.get("counter_exhausted_window_index", -1)
        if (
            isinstance(exhausted_raw, bool)
            or not isinstance(exhausted_raw, (int, Decimal))
            or int(exhausted_raw) != exhausted_raw
            or not np.iinfo(np.int32).min <= exhausted_raw < 0
        ):
            raise ValueError("Invalid counter_exhausted_window_index metadata")
        self.counter_exhausted_window_index = int(exhausted_raw)
        self.num_frames = metadata_count(frontend_metadata, "num_frames")
        self.num_local_speakers = metadata_count(backend_metadata, "num_local_speakers")
        self.embedding_dimension = metadata_count(frontend_metadata, "embedding_dimension")
        self.plda_dimension = metadata_count(frontend_metadata, "plda_dimension")
        self.ahc_threshold = np.float32(str(backend_metadata["ahc_threshold"]))
        if not np.isfinite(self.ahc_threshold) or self.ahc_threshold <= 0:
            raise ValueError("Invalid float32 AHC threshold")
        state_dtype = {
            value.name: _ORT_TENSOR_DTYPES.get(value.type)
            for value in frontend_session.get_inputs()
        }.get("state_in")
        if state_dtype not in (np.float32, np.float16):
            raise ValueError("Invalid frontend input dtype: state_in")
        self.state_dtype = state_dtype
        counter_precision_raw = frontend_metadata.get("counter_precision")
        if counter_precision_raw is None:
            counter_dtype = (
                np.float16
                if frontend_metadata.get("internal_precision") == "float16"
                else self.state_dtype
            )
        elif counter_precision_raw == "float32":
            counter_dtype = np.float32
        elif counter_precision_raw == "float16":
            counter_dtype = np.float16
        else:
            raise ValueError(
                f"Unsupported counter_precision in frontend metadata: {counter_precision_raw!r}"
            )
        self.counter_dtype = counter_dtype
        # The step counter lives in the state tensor; bound by both public state and internal counter precision.
        self.max_stream_steps = min(
            self.max_stream_steps,
            int(2 / np.finfo(self.state_dtype).eps),
            int(2 / np.finfo(self.counter_dtype).eps),
        )
        if (self.num_samples % self.hop_samples or
                self.warmup_hops != self.num_samples // self.hop_samples - 1 + self.flush_hops or
                not self.warmup_hops < self.max_stream_steps):
            raise ValueError("Inconsistent streaming geometry or counter horizon")
        receptive_field = backend_metadata["receptive_field"]
        self.frame_grid = FrameGrid(
            start=float(receptive_field["start"]),
            duration=float(receptive_field["duration"]),
            step=float(receptive_field["step"]),
        )
        if (not all(math.isfinite(value) for value in (self.frame_grid.start, self.frame_grid.duration,
                                                     self.frame_grid.step)) or
                self.frame_grid.start != 0 or not 0 < self.frame_grid.step <= self.frame_grid.duration):
            raise ValueError("Invalid segmentation frame grid")

        self._validate_session(
            frontend_session, self.FRONTEND_INPUTS, self.FRONTEND_OUTPUTS
        )
        self._validate_session(
            backend_session, self.BACKEND_INPUTS, self.BACKEND_OUTPUTS
        )
        frontend_inputs = {
            value.name: value for value in frontend_session.get_inputs()
        }
        self.frontend_hop_input = frontend_inputs["waveform_hop"]
        self.backend_inputs = {
            value.name: value for value in backend_session.get_inputs()
        }
        self.ahc_inputs = (
            {value.name: value for value in ahc_session.get_inputs()}
            if ahc_session is not None
            else {}
        )
        self.model_inputs = {
            **frontend_inputs,
            **self.backend_inputs,
            **self.ahc_inputs,
        }
        if ahc_session is not None:
            self._validate_session(
                ahc_session, self.AHC_INPUTS, self.AHC_OUTPUTS
            )
            validate_runtime_shape(self.ahc_inputs["threshold"], (1,))
            if (
                self.ahc_inputs["normalized_train_embeddings"].type
                not in _FLOAT_TYPES
                or self.ahc_inputs["threshold"].type not in _FLOAT_TYPES
            ):
                raise ValueError("Invalid AHC input dtype.")
            ahc_emb_shape = self.ahc_inputs[
                "normalized_train_embeddings"
            ].shape
            if (
                len(ahc_emb_shape) != 2
                or ahc_emb_shape[1] != self.embedding_dimension
            ):
                raise ValueError(
                    "AHC input shape disagrees with embedding_dimension."
                )
            if (
                ahc_metadata is not None
                and metadata_count(ahc_metadata, "embedding_dimension")
                != self.embedding_dimension
            ):
                raise ValueError(
                    "Embedding and AHC metadata dimensions disagree."
                )
        self.input_dtype = resolve_audio_dtype(
            self.frontend_hop_input.type, frontend_metadata
        )
        validate_runtime_shape(self.frontend_hop_input, (1, 1, self.hop_samples))
        validate_runtime_shape(frontend_inputs["valid_samples"], (1,))
        validate_runtime_shape(frontend_inputs["state_in"], (1, self.state_size))
        if frontend_inputs["valid_samples"].type != "tensor(int32)":
            raise ValueError("Invalid frontend input dtype: valid_samples")
        frontend_outputs = {
            value.name: value for value in frontend_session.get_outputs()
        }
        self._frontend_dtypes = {
            name: numpy_dtype_from_onnx_type(frontend_outputs[name].type)
            for name in (
                "segmentations",
                "embeddings",
                "train_embeddings",
                "train_features",
                "normalized_train_embeddings",
                "state_out",
            )
        }
        if self._frontend_dtypes["state_out"] != self.state_dtype:
            raise ValueError("Frontend state_in and state_out dtypes disagree.")
        if (
            self.num_frames != int(frontend_metadata["mask_num_frames"])
        ):
            raise ValueError("Segmentation and embedding frame grids disagree.")
        if (
            self.plda_dimension != int(backend_metadata["plda_dimension"])
        ):
            raise ValueError("Embedding and VBx PLDA dimensions disagree.")
        if (
            self.embedding_dimension
            != int(backend_metadata["embedding_dimension"])
        ):
            raise ValueError("Embedding and clustering dimensions disagree.")

        self._device_input_cache: dict[
            str, tuple[tuple[int, ...], np.dtype, ort.OrtValue]
        ] = {}
        self._hop_array = np.zeros(
            (1, 1, self.hop_samples), dtype=self.input_dtype
        )
        self._hop_value = create_device_value(self._hop_array, self.device_type)
        self._zero_state_array = np.zeros(
            (1, self.state_size), dtype=self.state_dtype
        )
        self._state_arrays = [np.zeros((1, self.state_size), dtype=self.state_dtype) for _ in range(4)]
        self._state_values = [
            create_device_value(arr, self.device_type)
            for arr in self._state_arrays
        ]
        self._valid_samples_array = np.zeros((1,), dtype=np.int32)
        self._valid_samples_value = create_device_value(
            self._valid_samples_array, self.device_type
        )
        self._out_window_valid = np.zeros((1,), dtype=np.bool_)
        self._out_window_index = np.zeros((1,), dtype=np.int32)
        self._out_segmentations = np.zeros(
            (1, self.num_frames, self.num_local_speakers),
            dtype=self._frontend_dtypes["segmentations"],
        )
        self._out_inactive = np.zeros(
            (1, self.num_local_speakers), dtype=np.bool_
        )
        self._out_embeddings = np.zeros(
            (1, self.num_local_speakers, self.embedding_dimension),
            dtype=self._frontend_dtypes["embeddings"],
        )
        self._fixed_host_outputs = {
            "window_valid": ort.OrtValue.ortvalue_from_numpy(
                self._out_window_valid, "cpu", 0
            ),
            "window_index": ort.OrtValue.ortvalue_from_numpy(
                self._out_window_index, "cpu", 0
            ),
            "segmentations": ort.OrtValue.ortvalue_from_numpy(
                self._out_segmentations, "cpu", 0
            ),
            "inactive_speakers": ort.OrtValue.ortvalue_from_numpy(
                self._out_inactive, "cpu", 0
            ),
            "embeddings": ort.OrtValue.ortvalue_from_numpy(
                self._out_embeddings, "cpu", 0
            ),
        }
        self._dynamic_output_names = (
            "train_embeddings",
            "train_features",
            "normalized_train_embeddings",
        )
        self._bound_destinations: dict[int, dict[str, ort.OrtValue]] = {}
        self._live_bindings = (
            self._make_frontend_binding(0, 1),
            self._make_frontend_binding(1, 0),
        )
        self._scratch_first_bindings = (
            self._make_frontend_binding(0, 2),
            self._make_frontend_binding(1, 2),
        )
        self._scratch_chain_bindings = (self._make_frontend_binding(2, 3), self._make_frontend_binding(3, 2))
        self._stream_parity = 0
        self._stream_steps = 0

        self._seg_windows_buf = np.empty(
            (0, self.num_frames, self.num_local_speakers),
            dtype=self._frontend_dtypes["segmentations"],
        )
        self._inact_windows_buf = np.empty(
            (0, self.num_local_speakers), dtype=np.bool_
        )
        self._emb_windows_buf = np.empty(
            (0, self.num_local_speakers, self.embedding_dimension),
            dtype=self._frontend_dtypes["embeddings"],
        )
        self._train_embeddings_buf = np.empty(
            (0, self.embedding_dimension), self._frontend_dtypes["train_embeddings"]
        )
        self._train_features_buf = np.empty(
            (0, self.plda_dimension), self._frontend_dtypes["train_features"]
        )
        self._normalized_buf = np.empty(
            (0, self.embedding_dimension),
            self._frontend_dtypes["normalized_train_embeddings"],
        )
        self._batch_output_values = []

        self._override_weights_buffer: np.ndarray | None = None
        self._cluster_indices: np.ndarray | None = None
        self._turn_state_buffer = np.empty(0, dtype=np.bool_)
        self._turn_change_buffer = np.empty(0, dtype=np.bool_)
        self._fallback_centroid_buffer = np.empty(
            resolve_tensor_shape(self.backend_inputs["train_embeddings"], 1),
            dtype=np.float32,
        )
        self._fallback_finite_mask = np.empty(0, dtype=np.bool_)
        self._fallback_finite_scratch = np.empty(
            (0, self.embedding_dimension), dtype=np.bool_
        )
        self._empty_override: tuple[int, ort.OrtValue] | None = None
        self._use_override_values = tuple(
            self._constant_input_value("use_override", (), value)
            for value in (False, True)
        )
        self._constrained_values = tuple(
            self._constant_input_value("constrained", (), value)
            for value in (False, True)
        )
        self._fallback_initial_value = self._constant_input_value(
            "initial_clusters", (1,), 0
        )
        self._fallback_cluster_ids_value = self._constant_input_value(
            "initial_cluster_ids", (1,), 0
        )
        self._fallback_override_value = self._constant_input_value(
            "override_centroid_weights", (1, 1), 1
        )
        self._fallback_features_value = self._constant_input_value(
            "train_features", (1,), 0
        )
        self._ahc_threshold_value = (
            create_device_value(
                np.asarray(
                    [self.ahc_threshold],
                    dtype=numpy_dtype_from_onnx_type(
                        self.ahc_inputs["threshold"].type
                    ),
                ),
                self.device_type,
            )
            if self.ahc_session is not None
            else None
        )

    @staticmethod
    def _validate_session(
        session: ort.InferenceSession,
        expected_inputs: list[str],
        expected_outputs: list[str],
    ) -> None:
        inputs = [value.name for value in session.get_inputs()]
        outputs = [value.name for value in session.get_outputs()]
        if inputs != expected_inputs or outputs != expected_outputs:
            raise ValueError(
                f"Unexpected ONNX interface: inputs={inputs}, outputs={outputs}."
            )

    def _constant_input_value(
        self,
        name: str,
        dynamic_extents: tuple[int, ...],
        fill_value,
    ) -> ort.OrtValue:
        metadata = self.backend_inputs[name]
        array = np.full(
            resolve_tensor_shape(metadata, *dynamic_extents),
            fill_value,
            dtype=numpy_dtype_from_onnx_type(metadata.type),
        )
        return create_device_value(array, self.device_type)

    def _device_input(
        self,
        name: str,
        array: np.ndarray,
        cache_key: str | None = None,
    ) -> ort.OrtValue:
        metadata = self.model_inputs[name]
        array = np.ascontiguousarray(
            array, dtype=numpy_dtype_from_onnx_type(metadata.type)
        )
        validate_runtime_shape(metadata, array.shape)
        if self.device_type == "cpu":
            return create_device_value(array, self.device_type)

        cache_key = cache_key or name
        signature = (array.shape, array.dtype)
        cached = self._device_input_cache.get(cache_key)
        if cached is not None and cached[:2] == signature:
            cached[2].update_inplace(array)
            return cached[2]

        value = create_device_value(array, self.device_type)
        self._device_input_cache[cache_key] = (*signature, value)
        return value

    def _empty_override_value(self, num_rows: int) -> ort.OrtValue:
        if self._empty_override is None or self._empty_override[0] != num_rows:
            metadata = self.backend_inputs["override_centroid_weights"]
            value = create_device_value(
                np.empty(
                    resolve_tensor_shape(metadata, num_rows, 0),
                    dtype=numpy_dtype_from_onnx_type(metadata.type),
                ),
                self.device_type,
            )
            self._empty_override = (num_rows, value)
        return self._empty_override[1]

    def _fallback_centroid(self, embeddings: np.ndarray) -> np.ndarray:
        rows = embeddings.reshape(-1, self.embedding_dimension)
        num_rows = rows.shape[0]
        if self._fallback_finite_mask.size < num_rows:
            self._fallback_finite_mask = np.empty(num_rows, dtype=np.bool_)
        finite_mask = self._fallback_finite_mask[:num_rows]

        block_rows = min(num_rows, FALLBACK_FINITE_BLOCK_ROWS)
        if self._fallback_finite_scratch.shape[0] < block_rows:
            self._fallback_finite_scratch = np.empty(
                (block_rows, self.embedding_dimension), dtype=np.bool_
            )
        for start in range(0, num_rows, FALLBACK_FINITE_BLOCK_ROWS):
            stop = min(start + FALLBACK_FINITE_BLOCK_ROWS, num_rows)
            finite_block = self._fallback_finite_scratch[: stop - start]
            np.isfinite(rows[start:stop], out=finite_block)
            np.all(finite_block, axis=1, out=finite_mask[start:stop])

        finite_count = np.count_nonzero(finite_mask)
        centroid = self._fallback_centroid_buffer
        if finite_count:
            np.sum(
                rows,
                axis=0,
                dtype=np.float32,
                out=centroid[0],
                where=finite_mask[:, None],
            )
            centroid /= np.float32(finite_count)
        else:
            centroid.fill(0.0)
        return centroid

    def _binarize_turns(
        self, diarization: np.ndarray
    ) -> list[tuple[float, float, int]]:
        num_frames = diarization.shape[0]
        if self._turn_state_buffer.size < num_frames:
            self._turn_state_buffer = np.empty(num_frames, dtype=np.bool_)
        if self._turn_change_buffer.size < max(num_frames - 1, 0):
            self._turn_change_buffer = np.empty(
                num_frames - 1, dtype=np.bool_
            )
        return binarize_turns(
            diarization,
            self.frame_grid,
            self._turn_state_buffer,
            self._turn_change_buffer,
        )

    def _make_frontend_binding(
        self, state_in_slot: int, state_out_slot: int
    ) -> ort.IOBinding:
        binding = self.frontend_session.io_binding()
        binding.bind_ortvalue_input("waveform_hop", self._hop_value)
        binding.bind_ortvalue_input(
            "valid_samples", self._valid_samples_value
        )
        binding.bind_ortvalue_input(
            "state_in", self._state_values[state_in_slot]
        )
        for name, ort_val in self._fixed_host_outputs.items():
            binding.bind_ortvalue_output(name, ort_val)
        for name in self._dynamic_output_names:
            binding.bind_output(name, "cpu", 0)
        binding.bind_ortvalue_output(
            "state_out", self._state_values[state_out_slot]
        )
        self._bound_destinations[id(binding)] = self._fixed_host_outputs
        return binding

    def _exec_frontend_binding(
        self, binding: ort.IOBinding, destination: dict[str, ort.OrtValue] | None = None
    ) -> list[ort.OrtValue]:
        target_map = self._fixed_host_outputs if destination is None else destination
        binding_id = id(binding)
        if self._bound_destinations.get(binding_id) is not target_map:
            for name in self.FRONTEND_OUTPUTS[2:5]:
                binding.bind_ortvalue_output(name, target_map[name])
            self._bound_destinations[binding_id] = target_map
        for name in self._dynamic_output_names:
            binding.bind_output(name, "cpu", 0)
        self.frontend_session.run_with_iobinding(
            binding, run_options=self.run_options
        )
        return binding.get_outputs()

    def _load_hop_buffer(
        self, pcm16: np.ndarray | None, start: int = 0, valid_override: int | None = None
    ) -> None:
        flat_hop = self._hop_array.reshape(-1)
        if pcm16 is None:
            valid = 0
        elif valid_override is not None:
            if (type(valid_override) is not int or not 0 <= valid_override <= self.hop_samples or
                    valid_override > max(0, pcm16.size - start)):
                raise ValueError("Invalid or truncated hop input")
            valid = valid_override
        else:
            valid = max(0, min(self.hop_samples, pcm16.size - start))

        if valid > 0 and pcm16 is not None:
            chunk = pcm16[start : start + valid]
            if self.input_dtype == np.int16:
                flat_hop[:valid] = chunk
            else:
                np.multiply(
                    chunk,
                    PCM16_SCALE,
                    out=flat_hop[:valid],
                    casting="unsafe",
                )
        if valid < self.hop_samples:
            flat_hop[valid:] = 0
        self._valid_samples_array[0] = valid
        if self.device_type != "cpu":
            self._hop_value.update_inplace(self._hop_array)
            self._valid_samples_value.update_inplace(self._valid_samples_array)

    def reset_stream(self) -> None:
        self._stream_parity = 0
        self._stream_steps = 0
        if self.device_type == "cpu":
            self._state_arrays[0].fill(0.0)
        else:
            self._state_values[0].update_inplace(self._zero_state_array)

    def allocate_window_slot(self) -> tuple[dict[str, np.ndarray], dict[str, ort.OrtValue]]:
        """Allocate a reusable strong-owned fixed-output window slot and its precreated OrtValue views."""
        arrays = {
            "segmentations": np.empty_like(self._out_segmentations),
            "inactive_speakers": np.empty_like(self._out_inactive),
            "embeddings": np.empty_like(self._out_embeddings),
        }
        return arrays, {name: ort.OrtValue.ortvalue_from_numpy(values) for name, values in arrays.items()}

    def _owned_window_destination(self):
        return self.allocate_window_slot()

    def _window_result(self, outputs, arrays):
        return {"window_index": int(self._out_window_index[0]),
                **{name: arrays[name][0] for name in self.FRONTEND_OUTPUTS[2:5]},
                **{name: outputs[index].numpy() for index, name in enumerate(self._dynamic_output_names, 5)}}

    def _verify_step_window(self, step: int) -> bool:
        valid = bool(self._out_window_valid[0])
        win_idx = int(self._out_window_index[0])
        if step < self.warmup_hops:
            if valid or win_idx != self.counter_exhausted_window_index:
                raise RuntimeError("Unexpected streaming output during warmup")
            return False
        expected_index = step - self.warmup_hops
        if (
            not valid
            or win_idx == self.counter_exhausted_window_index
            or win_idx != expected_index
        ):
            raise RuntimeError("Unexpected streaming output index")
        return True

    def step_hop_into(
        self,
        pcm16_hop: np.ndarray,
        slot: tuple[dict[str, np.ndarray], dict[str, ort.OrtValue]],
        valid_samples: int | None = None,
    ) -> dict[str, np.ndarray | int] | None:
        """Run one streaming hop directly into a caller-reused prebound window slot with zero fixed-output allocation."""
        if pcm16_hop.dtype != np.int16 or pcm16_hop.ndim != 1 or pcm16_hop.size > self.hop_samples:
            raise ValueError("Streaming input must be a mono PCM16 hop")
        step = self._stream_steps
        if step >= self.max_stream_steps:
            raise ValueError("Streaming counter horizon exhausted; reset at a committed boundary")
        self._load_hop_buffer(pcm16_hop, 0, valid_samples)
        arrays, destination = slot if step >= self.warmup_hops else (None, None)
        outputs = self._exec_frontend_binding(
            self._live_bindings[self._stream_parity], destination
        )
        self._stream_parity ^= 1
        self._stream_steps = step + 1
        if not self._verify_step_window(step):
            return None
        return self._window_result(outputs, arrays)

    def step_hop(
        self, pcm16_hop: np.ndarray, valid_samples: int | None = None
    ) -> dict[str, np.ndarray | int] | None:
        """Run one streaming hop with zero-copy state_out -> state_in ping-pong IOBinding."""
        if pcm16_hop.dtype != np.int16 or pcm16_hop.ndim != 1 or pcm16_hop.size > self.hop_samples:
            raise ValueError("Streaming input must be a mono PCM16 hop")
        step = self._stream_steps
        if step >= self.max_stream_steps:
            raise ValueError("Streaming counter horizon exhausted; reset at a committed boundary")
        self._load_hop_buffer(pcm16_hop, 0, valid_samples)
        arrays, destination = self._owned_window_destination() if step >= self.warmup_hops else (None, None)
        outputs = self._exec_frontend_binding(
            self._live_bindings[self._stream_parity], destination
        )
        self._stream_parity ^= 1
        self._stream_steps = step + 1
        if not self._verify_step_window(step):
            return None
        return self._window_result(outputs, arrays)

    def flush_lookahead(
        self, commit: bool = True
    ) -> list[dict[str, np.ndarray | int]]:
        """Drain lookahead windows; commit=False branches into scratch state without mutating live state."""
        if self._stream_steps + self.flush_hops > self.max_stream_steps:
            raise ValueError("Flush exceeds exact streaming counter horizon")
        emitted: list[dict[str, np.ndarray | int]] = []
        self._load_hop_buffer(None)
        if commit:
            for _ in range(self.flush_hops):
                step = self._stream_steps
                arrays, destination = self._owned_window_destination() if step >= self.warmup_hops else (None, None)
                outputs = self._exec_frontend_binding(
                    self._live_bindings[self._stream_parity], destination
                )
                self._stream_parity ^= 1
                self._stream_steps = step + 1
                if self._verify_step_window(step):
                    emitted.append(self._window_result(outputs, arrays))
            return emitted

        if self.flush_hops <= 0:
            return emitted
        bindings = (
            self._scratch_first_bindings[self._stream_parity],
                        *(self._scratch_chain_bindings[index % len(self._scratch_chain_bindings)]
                            for index in range(self.flush_hops - 1)),
        )
        for index, binding in enumerate(bindings):
            step = self._stream_steps + index
            arrays, destination = self._owned_window_destination() if step >= self.warmup_hops else (None, None)
            outputs = self._exec_frontend_binding(binding, destination)
            if self._verify_step_window(step):
                emitted.append(self._window_result(outputs, arrays))
        return emitted

    def _run_streaming_frontend(
        self, pcm16: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        total_samples = pcm16.size
        if pcm16.dtype != np.int16 or pcm16.ndim != 1:
            raise ValueError("Audio must be mono PCM16")
        num_windows = 0 if not total_samples else max(0, -(-(total_samples - self.num_samples) // self.hop_samples)) + 1
        total_hops = num_windows + self.warmup_hops
        if total_hops > self.max_stream_steps:
            raise ValueError("File exceeds exact streaming counter horizon")

        if self._seg_windows_buf.shape[0] < num_windows:
            self._seg_windows_buf = np.empty(
                (num_windows, self.num_frames, self.num_local_speakers),
                dtype=self._frontend_dtypes["segmentations"],
            )
            self._inact_windows_buf = np.empty(
                (num_windows, self.num_local_speakers), dtype=np.bool_
            )
            self._emb_windows_buf = np.empty(
                (
                    num_windows,
                    self.num_local_speakers,
                    self.embedding_dimension,
                ),
                dtype=self._frontend_dtypes["embeddings"],
            )
            max_rows = num_windows * self.num_local_speakers
            self._train_embeddings_buf = np.empty(
                (max_rows, self.embedding_dimension),
                self._frontend_dtypes["train_embeddings"],
            )
            self._train_features_buf = np.empty(
                (max_rows, self.plda_dimension),
                self._frontend_dtypes["train_features"],
            )
            self._normalized_buf = np.empty(
                (max_rows, self.embedding_dimension),
                self._frontend_dtypes["normalized_train_embeddings"],
            )
            self._batch_output_values = [
                {"segmentations": ort.OrtValue.ortvalue_from_numpy(self._seg_windows_buf[index:index + 1]),
                 "inactive_speakers": ort.OrtValue.ortvalue_from_numpy(self._inact_windows_buf[index:index + 1]),
                 "embeddings": ort.OrtValue.ortvalue_from_numpy(self._emb_windows_buf[index:index + 1])}
                for index in range(num_windows)
            ]
        seg_windows = self._seg_windows_buf[:num_windows]
        inact_windows = self._inact_windows_buf[:num_windows]
        emb_windows = self._emb_windows_buf[:num_windows]

        self.reset_stream()

        emitted = 0
        rows = 0
        for hop in range(total_hops):
            self._load_hop_buffer(pcm16, hop * self.hop_samples)
            target_index = hop - self.warmup_hops
            destination = self._batch_output_values[target_index] if target_index >= 0 else None
            outputs = self._exec_frontend_binding(
                self._live_bindings[self._stream_parity], destination
            )
            self._stream_parity ^= 1
            self._stream_steps += 1

            if not self._verify_step_window(hop):
                continue
            win_idx = int(self._out_window_index[0])
            if win_idx != emitted:
                raise RuntimeError("Unexpected streaming output index")
            emitted += 1

            tr_emb = outputs[5].numpy()
            stop = rows + tr_emb.shape[0]
            self._train_embeddings_buf[rows:stop] = tr_emb
            self._train_features_buf[rows:stop] = outputs[6].numpy()
            self._normalized_buf[rows:stop] = outputs[7].numpy()
            rows = stop

        if emitted != num_windows:
            raise RuntimeError(
                f"Expected {num_windows} emitted diarization windows, got {emitted}."
            )

        return (
            seg_windows,
            inact_windows,
            emb_windows,
            self._train_embeddings_buf[:rows],
            self._train_features_buf[:rows],
            self._normalized_buf[:rows],
        )

    def _run_backend(
        self,
        embeddings: ort.OrtValue,
        inactive_speakers: ort.OrtValue,
        segmentations: ort.OrtValue,
        train_embeddings: ort.OrtValue,
        train_features: ort.OrtValue,
        initial_clusters: ort.OrtValue,
        initial_cluster_ids: ort.OrtValue,
        override_centroid_weights: ort.OrtValue,
        use_override: bool,
        constrained: bool,
        host_outputs: bool,
    ) -> list[ort.OrtValue]:
        return run_iobinding(
            self.backend_session,
            {
                "embeddings": embeddings,
                "train_embeddings": train_embeddings,
                "train_features": train_features,
                "inactive_speakers": inactive_speakers,
                "segmentations": segmentations,
                "initial_clusters": initial_clusters,
                "initial_cluster_ids": initial_cluster_ids,
                "override_centroid_weights": override_centroid_weights,
                "use_override": self._use_override_values[use_override],
                "constrained": self._constrained_values[constrained],
            },
            self.device_type,
            self.run_options,
            self.BACKEND_HOST_OUTPUTS if host_outputs else frozenset(),
            self.backend_binding,
            self.BACKEND_OUTPUTS,
        )

    def __call__(
        self,
        audio: LoadedAudio,
        num_speakers: int | None,
        min_speakers: int | None,
        max_speakers: int | None,
    ) -> DiarizationResult:
        if audio.sample_rate != self.sample_rate:
            raise ValueError("Audio sample rate disagrees with model metadata")
        if not audio.waveform.size:
            return DiarizationResult([], [], np.empty((0, self.embedding_dimension), np.float32))
        bounds_requested = any(
            value is not None
            for value in (num_speakers, min_speakers, max_speakers)
        )
        num_speakers, minimum, maximum = set_speaker_bounds(
            num_speakers, min_speakers, max_speakers
        )
        (
            seg_windows,
            inact_windows,
            emb_windows,
            train_emb_np,
            train_feat_np,
            normalized,
        ) = self._run_streaming_frontend(audio.waveform)

        embeddings_value = self._device_input("embeddings", emb_windows)
        inactive_value = self._device_input("inactive_speakers", inact_windows)
        segmentations_value = self._device_input("segmentations", seg_windows)

        num_training_embeddings = train_emb_np.shape[0]
        if num_training_embeddings < 2:
            if num_training_embeddings == 0:
                train_embeddings = self._device_input(
                    "train_embeddings",
                    self._fallback_centroid(emb_windows),
                    cache_key="fallback_centroid",
                )
                train_features = self._fallback_features_value
            else:
                train_embeddings = self._device_input(
                    "train_embeddings", train_emb_np
                )
                train_features = self._device_input(
                    "train_features", train_feat_np
                )
            backend_outputs = self._run_backend(
                embeddings_value,
                inactive_value,
                segmentations_value,
                train_embeddings,
                train_features,
                self._fallback_initial_value,
                self._fallback_cluster_ids_value,
                self._fallback_override_value,
                use_override=True,
                constrained=False,
                host_outputs=True,
            )
        else:
            train_embeddings_value = self._device_input(
                "train_embeddings", train_emb_np
            )
            train_features_value = self._device_input(
                "train_features", train_feat_np
            )
            if self.ahc_session is not None:
                ahc_outputs = run_iobinding(
                    self.ahc_session,
                    {
                        "normalized_train_embeddings": self._device_input(
                            "normalized_train_embeddings", normalized
                        ),
                        "threshold": self._ahc_threshold_value,
                    },
                    self.device_type,
                    self.run_options,
                    frozenset(),
                    self.ahc_binding,
                    self.AHC_OUTPUTS,
                )
                initial_value, initial_cluster_ids_value = (
                    ahc_outputs[0],
                    ahc_outputs[1],
                )
            else:
                initial_clusters = initialize_clusters(
                    normalized, self.ahc_threshold
                )
                initial_value = self._device_input(
                    "initial_clusters", initial_clusters
                )
                initial_cluster_ids = np.arange(
                    int(initial_clusters.max()) + 1, dtype=np.int32
                )
                initial_cluster_ids_value = self._device_input(
                    "initial_cluster_ids", initial_cluster_ids
                )
            backend_outputs = self._run_backend(
                embeddings_value,
                inactive_value,
                segmentations_value,
                train_embeddings_value,
                train_features_value,
                initial_value,
                initial_cluster_ids_value,
                self._empty_override_value(num_training_embeddings),
                use_override=False,
                constrained=True,
                host_outputs=not bounds_requested,
            )
            automatic_clusters = backend_outputs[0].shape()[0]
            target_clusters = resolve_cluster_target(
                num_speakers, minimum, maximum, automatic_clusters
            )
            if (
                target_clusters is not None
                and target_clusters != automatic_clusters
            ):
                from sklearn.cluster import KMeans

                labels = KMeans(
                    n_clusters=target_clusters,
                    n_init=3,
                    random_state=42,
                    copy_x=False,
                ).fit_predict(normalized.astype(np.float32, copy=False))
                weights_shape = (num_training_embeddings, target_clusters)
                weights_shape = resolve_tensor_shape(
                    self.backend_inputs["override_centroid_weights"],
                    *weights_shape,
                )
                if (
                    self._override_weights_buffer is None
                    or self._override_weights_buffer.shape != weights_shape
                ):
                    self._override_weights_buffer = np.empty(
                        weights_shape,
                        dtype=numpy_dtype_from_onnx_type(
                            self.backend_inputs["override_centroid_weights"].type
                        ),
                    )
                if (
                    self._cluster_indices is None
                    or self._cluster_indices.size != target_clusters
                    or self._cluster_indices.dtype != labels.dtype
                ):
                    self._cluster_indices = np.arange(
                        target_clusters, dtype=labels.dtype
                    )
                weights = self._override_weights_buffer
                np.equal(
                    labels[:, None],
                    self._cluster_indices,
                    out=weights,
                    casting="unsafe",
                )
                backend_outputs = self._run_backend(
                    embeddings_value,
                    inactive_value,
                    segmentations_value,
                    train_embeddings_value,
                    train_features_value,
                    initial_value,
                    initial_cluster_ids_value,
                    self._device_input("override_centroid_weights", weights),
                    use_override=True,
                    constrained=False,
                    host_outputs=True,
                )
        regular = self._binarize_turns(backend_outputs[1].numpy())
        exclusive = self._binarize_turns(backend_outputs[2].numpy())
        regular_turns, exclusive_turns, centroids = label_turns(
            regular, exclusive, backend_outputs[0].numpy()
        )
        duration = audio.waveform.size / self.sample_rate
        regular_turns = [SpeechTurn(max(0.0, turn.start), min(duration, turn.end), turn.speaker)
                         for turn in regular_turns if max(0.0, turn.start) < min(duration, turn.end)]
        exclusive_turns = [SpeechTurn(max(0.0, turn.start), min(duration, turn.end), turn.speaker)
                           for turn in exclusive_turns if max(0.0, turn.start) < min(duration, turn.end)]
        return DiarizationResult(
            diarization=regular_turns,
            exclusive_diarization=exclusive_turns,
            speaker_embeddings=centroids,
        )


def set_speaker_bounds(
    num_speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
) -> tuple[int | None, int, float]:
    minimum = num_speakers or min_speakers or 1
    maximum = float(num_speakers or max_speakers or np.inf)
    if minimum > maximum:
        raise ValueError(
            "min_speakers must be smaller than or equal to max_speakers, "
            f"got {minimum} and {maximum}."
        )
    if minimum == maximum:
        num_speakers = minimum
    return num_speakers, minimum, maximum


def write_rttm(path: Path, uri: str, turns: list[SpeechTurn]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for turn in turns:
            file.write(
                f"SPEAKER {uri} 1 {turn.start:.3f} "
                f"{turn.end - turn.start:.3f} <NA> <NA> "
                f"{turn.speaker} <NA> <NA>\n"
            )


def positive_integer(value: int | None, name: str) -> None:
    if value is not None and value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model_dir",
        nargs="?",
        type=Path,
        default=ONNX_MODEL_DIR,
        help="Directory containing the merged Community-1 ONNX models.",
    )
    parser.add_argument(
        "--ahc-backend",
        choices=("auto", "onnx", "scipy"),
        default=AHC_BACKEND,
        help="Run AHC initial clustering via ONNX session or host SciPy.",
    )
    return parser.parse_args()


def main(model_dir: Path, ahc_backend: str = AHC_BACKEND) -> None:
    positive_integer(NUM_SPEAKERS, "num speakers")
    positive_integer(MIN_SPEAKERS, "min speakers")
    positive_integer(MAX_SPEAKERS, "max speakers")
    if ahc_backend not in {"auto", "onnx", "scipy"}:
        raise ValueError(f"Unsupported ahc_backend: {ahc_backend!r}")

    model_dir = model_dir.expanduser().resolve()
    metadata_path, package_manifest = read_package_metadata(model_dir)
    manifest_components = list(package_manifest["models"])
    model_paths = {
        component: resolve_model_path(model_dir, component)
        for component in manifest_components
    }
    standalone_ahc_path = model_dir / OPTIONAL_MODEL_NAMES["ahc"]
    if "ahc" not in model_paths and ahc_backend in {"auto", "onnx"}:
        if standalone_ahc_path.is_file():
            model_paths["ahc"] = standalone_ahc_path
        elif ahc_backend == "onnx":
            raise FileNotFoundError(
                f"Requested --ahc-backend=onnx, but {standalone_ahc_path} does not exist."
            )
    elif ahc_backend == "onnx" and "ahc" not in model_paths:
        raise FileNotFoundError(
            f"Requested --ahc-backend=onnx, but {standalone_ahc_path} does not exist."
        )

    providers, provider_options, device_type = resolve_providers(
        ORT_ACCELERATE_PROVIDERS
    )
    sessions = {
        component: create_session(path, providers, provider_options)
        for component, path in model_paths.items()
    }
    metadata = {
        component: read_metadata(sessions[component], component)
        for component in sessions
    }
    validate_package_metadata(package_manifest, model_paths, metadata)
    active_ahc_session = (
        None if ahc_backend == "scipy" else sessions.get("ahc")
    )
    active_ahc_metadata = (
        None if ahc_backend == "scipy" else metadata.get("ahc")
    )
    print(f"\nUsable Providers: {sessions['frontend'].get_providers()}")
    print(f"OrtValue Device: {device_type}:{DEVICE_ID}")
    print(
        f"AHC Backend: {'onnx' if active_ahc_session is not None else 'scipy'}"
    )
    print(f"Metadata: {metadata_path}")
    for component, path in model_paths.items():
        print(f"{component.title()}: {path}")

    pipeline = Community1DevicePipeline(
        sessions["frontend"],
        sessions["backend"],
        metadata["frontend"],
        metadata["backend"],
        device_type,
        ahc_session=active_ahc_session,
        ahc_metadata=active_ahc_metadata,
    )
    audio_path = TEST_AUDIO.expanduser().resolve()
    audio = load_audio(audio_path, pipeline.sample_rate)
    print(
        f"Audio: {audio_path} ({audio.duration:.3f}s, "
        f"{audio.source_sample_rate} Hz, {audio.source_channels} channel(s))"
    )

    start = time.perf_counter()
    result = pipeline(
        audio,
        num_speakers=NUM_SPEAKERS,
        min_speakers=MIN_SPEAKERS,
        max_speakers=MAX_SPEAKERS,
    )
    elapsed = time.perf_counter() - start
    for turn in result.diarization:
        print(
            f"{turn.speaker} speaks between "
            f"t={turn.start:.3f}s and t={turn.end:.3f}s"
        )
    speakers = sorted({turn.speaker for turn in result.diarization})
    rtf = elapsed / audio.duration
    print(
        f"Detected {len(speakers)} speaker(s) in {elapsed:.3f}s "
        f"(RTF: {rtf:.4f})."
    )

    if JSON_PATH is not None:
        JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        JSON_PATH.write_text(
            json.dumps(result.serialize(elapsed), indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"JSON: {JSON_PATH}")
    if RTTM_PATH is not None:
        write_rttm(RTTM_PATH, audio_path.stem, result.diarization)
        print(f"RTTM: {RTTM_PATH}")
    if EXCLUSIVE_RTTM_PATH is not None:
        write_rttm(
            EXCLUSIVE_RTTM_PATH,
            audio_path.stem,
            result.exclusive_diarization,
        )
        print(f"Exclusive RTTM: {EXCLUSIVE_RTTM_PATH}")


if __name__ == "__main__":
    _args = parse_args()
    main(_args.model_dir, ahc_backend=_args.ahc_backend)
