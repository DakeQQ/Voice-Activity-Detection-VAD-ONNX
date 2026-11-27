import argparse
import hashlib
import importlib
import inspect
import json
import math
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
import yaml
from scipy.linalg import eigh

script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from AHC_Initial_Clustering import (
    AHC_SPLIT_MODEL_NAME,
    export_ahc_initial_clustering,
)
from Merge_Pyannote_Community1 import (
    build_merged_models,
    remove_split_models,
)
from STFT_Process import create_stft_kernels
from vad_onnx_metadata import (
    community1_metadata_path,
    export_community1_metadata_carrier,
)


download_path = Path.home() / "Downloads" / "speaker-diarization-community-1"
model_path_segmentation = download_path / "segmentation" / "pytorch_model.bin"
export_folder = script_dir / "Pyannote_Community1_ONNX"
onnx_model_segmentation = export_folder / "segmentation.onnx"
onnx_model_embedding = export_folder / "embedding.onnx"
onnx_model_ahc = export_folder / AHC_SPLIT_MODEL_NAME
onnx_model_vbx = export_folder / "vbx.onnx"
onnx_model_clustering = export_folder / "clustering.onnx"
onnx_model_reconstruction = export_folder / "reconstruction.onnx"

OPSET = 20
INPUT_AUDIO_LENGTH = 48000      # Static ONNX window length in samples.
IN_AUDIO_DTYPE = "F32"          # ["F16", "F32", "INT16"]; float inputs use normalized PCM in [-1, 1].

_INPUT_AUDIO_DTYPES = {
    "F16": (torch.float16, onnx.TensorProto.FLOAT16, "float16"),
    "F32": (torch.float32, onnx.TensorProto.FLOAT, "float32"),
    "INT16": (torch.int16, onnx.TensorProto.INT16, "int16"),
}
IN_AUDIO_DTYPE = IN_AUDIO_DTYPE.upper()
if IN_AUDIO_DTYPE not in _INPUT_AUDIO_DTYPES:
    raise ValueError(
        f"Unsupported IN_AUDIO_DTYPE={IN_AUDIO_DTYPE!r}; "
        f"expected one of {tuple(_INPUT_AUDIO_DTYPES)}."
    )
IN_TORCH_DTYPE, IN_ONNX_DTYPE, IN_METADATA_DTYPE = _INPUT_AUDIO_DTYPES[
    IN_AUDIO_DTYPE
]

SEGMENTATION_STEP = 1.0
MAX_STREAM_STEPS = int(2.0 / torch.finfo(torch.float32).eps)


def convolution_output_length(
    input_length: int, kernel_size: int, stride: int = 1
) -> int:
    return (input_length - kernel_size) // stride + 1


def segmentation_frame_count(input_length: int) -> int:
    return _SOURCE_SEGMENTATION.num_frames(input_length)


class CheckpointProblem(Enum):
    BINARY_CLASSIFICATION = 0
    MONO_LABEL_CLASSIFICATION = 1
    MULTI_LABEL_CLASSIFICATION = 2
    REPRESENTATION = 3
    REGRESSION = 4


class CheckpointResolution(Enum):
    FRAME = 1
    CHUNK = 2


@dataclass
class CheckpointSpecifications:
    problem: CheckpointProblem
    resolution: CheckpointResolution
    duration: float
    min_duration: float | None = None
    warm_up: tuple[float, float] | None = (0.0, 0.0)
    classes: list[str] | None = None
    powerset_max_classes: int | None = None
    permutation_invariant: bool = False


CHECKPOINT_SAFE_GLOBALS = [
    (CheckpointProblem, "pyannote.audio.core.task.Problem"),
    (CheckpointResolution, "pyannote.audio.core.task.Resolution"),
    (CheckpointSpecifications, "pyannote.audio.core.task.Specifications"),
]


def load_checkpoint(path: Path) -> dict:
    with torch.serialization.safe_globals(CHECKPOINT_SAFE_GLOBALS):
        return torch.load(path, map_location="cpu", weights_only=True)


def find_embedding_checkpoint(model_dir: Path) -> Path:
    for candidate in sorted(model_dir.iterdir()):
        if candidate.is_dir() and candidate.name.strip() == "embedding":
            checkpoint = candidate / "pytorch_model.bin"
            if checkpoint.is_file():
                return checkpoint
    raise FileNotFoundError(f"Embedding checkpoint not found under {model_dir}")


def checkpoint_architecture(package: dict) -> torch.nn.Module:
    architecture = package["pyannote.audio"]["architecture"]
    model_type = getattr(
        importlib.import_module(architecture["module"]), architecture["class"]
    )
    return model_type(**(package.get("hyper_parameters") or {}))


_SEGMENTATION_PACKAGE = load_checkpoint(model_path_segmentation)
_EMBEDDING_PACKAGE = load_checkpoint(find_embedding_checkpoint(download_path))
_SOURCE_SEGMENTATION = checkpoint_architecture(_SEGMENTATION_PACKAGE)
_SOURCE_EMBEDDING = checkpoint_architecture(_EMBEDDING_PACKAGE)
_SOURCE_EMBEDDING.load_state_dict(_EMBEDDING_PACKAGE["state_dict"], strict=True)
_SEGMENTATION_SPEC = _SEGMENTATION_PACKAGE["pyannote.audio"]["specifications"]
SAMPLE_RATE = int(_SEGMENTATION_PACKAGE["hyper_parameters"]["sample_rate"])
if int(_SOURCE_EMBEDDING.hparams.sample_rate) != SAMPLE_RATE:
    raise ValueError("Segmentation and embedding checkpoint sample rates differ.")
SEGMENTATION_DURATION = float(_SEGMENTATION_SPEC.duration)
SEGMENTATION_WINDOW_DURATION = INPUT_AUDIO_LENGTH / SAMPLE_RATE
SEGMENTATION_NUM_SPEAKERS = len(_SEGMENTATION_SPEC.classes)
POWERSET_MAPPING = [
    [float(speaker in subset) for speaker in range(SEGMENTATION_NUM_SPEAKERS)]
    for size in range(_SEGMENTATION_SPEC.powerset_max_classes + 1)
    for subset in combinations(range(SEGMENTATION_NUM_SPEAKERS), size)
]
SEGMENTATION_NUM_POWERSET_CLASSES = len(POWERSET_MAPPING)
if _SEGMENTATION_PACKAGE["state_dict"]["classifier.weight"].shape[0] != SEGMENTATION_NUM_POWERSET_CLASSES:
    raise ValueError("Checkpoint classifier does not match its powerset specification.")
_SEGMENTATION_RF_SIZE = _SOURCE_SEGMENTATION.receptive_field_size(1)
_SEGMENTATION_RF_CENTER = _SOURCE_SEGMENTATION.receptive_field_center(0)
SEGMENTATION_RECEPTIVE_FIELD = {
    "start": (_SEGMENTATION_RF_CENTER - (_SEGMENTATION_RF_SIZE - 1) / 2) / SAMPLE_RATE,
    "duration": _SEGMENTATION_RF_SIZE / SAMPLE_RATE,
    "step": (_SOURCE_SEGMENTATION.receptive_field_center(1) - _SEGMENTATION_RF_CENTER) / SAMPLE_RATE,
}
KALDI_FBANK_OPTIONS = {
    name: parameter.default
    for name, parameter in inspect.signature(kaldi.fbank).parameters.items()
    if parameter.default is not inspect.Parameter.empty
}
KALDI_FBANK_OPTIONS.update(_SOURCE_EMBEDDING._fbank.keywords)
if (
    not KALDI_FBANK_OPTIONS["snip_edges"]
    or KALDI_FBANK_OPTIONS["dither"] != 0.0
    or KALDI_FBANK_OPTIONS["use_energy"]
    or KALDI_FBANK_OPTIONS["window_type"] != "hamming"
    or _SOURCE_EMBEDDING.hparams.fbank_centering_span is not None
):
    raise ValueError("The exported frontend requires deterministic snip-edges Hamming fbank with global CMN.")
FBANK_FRAME_LENGTH = int(SAMPLE_RATE * KALDI_FBANK_OPTIONS["frame_length"] * 0.001)
FBANK_FRAME_SHIFT = int(SAMPLE_RATE * KALDI_FBANK_OPTIONS["frame_shift"] * 0.001)
FBANK_NFFT = (
    kaldi._next_power_of_2(FBANK_FRAME_LENGTH)
    if KALDI_FBANK_OPTIONS["round_to_power_of_two"]
    else FBANK_FRAME_LENGTH
)
FBANK_NUM_MELS = int(KALDI_FBANK_OPTIONS["num_mel_bins"])
EMBEDDING_DIMENSION, _EMBEDDING_STATS_DIMENSION = _EMBEDDING_PACKAGE["state_dict"]["resnet.seg_1.weight"].shape
EMBEDDING_POOL_CHANNELS = _EMBEDDING_STATS_DIMENSION // 2
_MINIMUM_FBANK_FRAMES = 1
while _SOURCE_EMBEDDING.resnet.num_frames(_MINIMUM_FBANK_FRAMES) < 2:
    _MINIMUM_FBANK_FRAMES += 1
EMBEDDING_MIN_NUM_SAMPLES = FBANK_FRAME_LENGTH + (_MINIMUM_FBANK_FRAMES - 1) * FBANK_FRAME_SHIFT
with np.load(download_path / "plda" / "plda.npz") as _PLDA_DATA:
    PLDA_DIMENSION = int(_PLDA_DATA["mu"].shape[0])
with (download_path / "config.yaml").open(encoding="utf-8") as _CONFIG_FILE:
    CLUSTERING_SETTINGS = yaml.safe_load(_CONFIG_FILE)["params"]["clustering"]
AHC_THRESHOLD = float(CLUSTERING_SETTINGS["threshold"])

if INPUT_AUDIO_LENGTH < EMBEDDING_MIN_NUM_SAMPLES:
    raise ValueError(f"INPUT_AUDIO_LENGTH must be at least {EMBEDDING_MIN_NUM_SAMPLES}.")
if not 0.0 < SEGMENTATION_STEP <= SEGMENTATION_WINDOW_DURATION:
    raise ValueError("SEGMENTATION_STEP must be positive and no greater than the export window.")
SEGMENTATION_NUM_SAMPLES = INPUT_AUDIO_LENGTH
STREAM_HOP_SAMPLES = round(SEGMENTATION_STEP * SAMPLE_RATE)
if STREAM_HOP_SAMPLES <= 0 or SEGMENTATION_NUM_SAMPLES % STREAM_HOP_SAMPLES:
    raise ValueError("INPUT_AUDIO_LENGTH must be an integer multiple of the streaming hop.")
if STREAM_HOP_SAMPLES % FBANK_FRAME_SHIFT:
    raise ValueError("Streaming hop must be an integer multiple of the fbank frame shift.")
STREAM_WINDOW_HOPS = SEGMENTATION_NUM_SAMPLES // STREAM_HOP_SAMPLES
HOP_FBANK_FRAMES = STREAM_HOP_SAMPLES // FBANK_FRAME_SHIFT
FBANK_WARMUP_FRAMES = (FBANK_FRAME_LENGTH - 1) // FBANK_FRAME_SHIFT
if HOP_FBANK_FRAMES <= FBANK_WARMUP_FRAMES:
    raise ValueError("Streaming hop is too short for one Kaldi fbank frame.")
FBANK_AUDIO_TAIL_SAMPLES = FBANK_WARMUP_FRAMES * FBANK_FRAME_SHIFT
SEGMENTATION_NUM_FRAMES = segmentation_frame_count(INPUT_AUDIO_LENGTH)
FBANK_NUM_FRAMES = convolution_output_length(INPUT_AUDIO_LENGTH, FBANK_FRAME_LENGTH, FBANK_FRAME_SHIFT)
EMBEDDING_FEATURE_NUM_FRAMES = _SOURCE_EMBEDDING.resnet.num_frames(FBANK_NUM_FRAMES)


def cast_audio_to_float32(waveform: torch.Tensor) -> torch.Tensor:
    if IN_AUDIO_DTYPE == "F32":
        return waveform
    return waveform.float()


def audio_to_float32(waveform: torch.Tensor) -> torch.Tensor:
    waveform = cast_audio_to_float32(waveform)
    if IN_AUDIO_DTYPE == "INT16":
        waveform = waveform * (1.0 / 32768.0)
    return waveform


class Community1SincNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        source = _SOURCE_SEGMENTATION.sincnet
        self.wav_norm1d = deepcopy(source.wav_norm1d)
        self.conv1d = deepcopy(source.conv1d)
        filterbank = source.conv1d[0].filterbank
        self.in_channels = int(_SEGMENTATION_PACKAGE["hyper_parameters"]["num_channels"])
        self.sinc_kernel_size = int(filterbank.kernel_size)
        self.sinc_stride = int(filterbank.stride)
        self.conv1d[0] = torch.nn.Conv1d(
            self.in_channels,
            filterbank.n_feats_out,
            self.sinc_kernel_size,
            stride=self.sinc_stride,
            bias=False,
        )
        self.pool1d = deepcopy(source.pool1d)
        self.norm1d = deepcopy(source.norm1d)
        self.use_polyphase = False
        self.use_4d_stages = False
        self.poly_blocks = 0

    def prepare_polyphase(self) -> None:
        if self.in_channels == 1 and self.sinc_stride > 1:
            weight = self.conv1d[0].weight.detach()
            out_ch, _, kernel_size = weight.shape
            blocks = math.ceil(kernel_size / self.sinc_stride)
            pad_w = blocks * self.sinc_stride - kernel_size
            w_padded = F.pad(weight, (0, pad_w))
            w_poly = (
                w_padded.reshape(out_ch, blocks, self.sinc_stride)
                .transpose(1, 2)
                .unsqueeze(2)
                .contiguous()
            )
            self.register_buffer("sinc_poly_weight", w_poly)
            self.conv1d[0] = torch.nn.Identity()
            self.poly_blocks = blocks
            self.use_polyphase = True

        for idx in range(1, len(self.conv1d)):
            c1d = self.conv1d[idx]
            p1d = self.pool1d[idx]
            k_c = c1d.kernel_size[0] if isinstance(c1d.kernel_size, tuple) else int(c1d.kernel_size)
            s_c = c1d.stride[0] if isinstance(c1d.stride, tuple) else int(c1d.stride)
            p_c = c1d.padding[0] if isinstance(c1d.padding, tuple) else int(c1d.padding)
            d_c = c1d.dilation[0] if isinstance(c1d.dilation, tuple) else int(c1d.dilation)
            c2d = torch.nn.Conv2d(
                c1d.in_channels,
                c1d.out_channels,
                kernel_size=(1, k_c),
                stride=(1, s_c),
                padding=(0, p_c),
                dilation=(1, d_c),
                groups=c1d.groups,
                bias=c1d.bias is not None,
            )
            c2d.weight.data.copy_(c1d.weight.detach().unsqueeze(2))
            if c1d.bias is not None and c2d.bias is not None:
                c2d.bias.data.copy_(c1d.bias.detach())
            self.conv1d[idx] = c2d

            k_p = p1d.kernel_size[0] if isinstance(p1d.kernel_size, tuple) else int(p1d.kernel_size)
            s_p = p1d.stride[0] if isinstance(p1d.stride, tuple) else int(p1d.stride)
            pad_p = p1d.padding[0] if isinstance(p1d.padding, tuple) else int(p1d.padding)
            dil_p = p1d.dilation[0] if isinstance(p1d.dilation, tuple) else int(p1d.dilation)
            self.pool1d[idx] = torch.nn.MaxPool2d(
                kernel_size=(1, k_p),
                stride=(1, s_p),
                padding=(0, pad_p),
                dilation=(1, dil_p),
                ceil_mode=p1d.ceil_mode,
            )
        self.use_4d_stages = len(self.conv1d) > 1

    def _effective_sinc0_frames(self, length: int) -> int:
        out_len = convolution_output_length(
            length, self.sinc_kernel_size, self.sinc_stride
        )
        p0 = self.pool1d[0]
        k_p = p0.kernel_size[0] if isinstance(p0.kernel_size, tuple) else int(p0.kernel_size)
        s_p = p0.stride[0] if isinstance(p0.stride, tuple) else int(p0.stride)
        pad_p = p0.padding[0] if isinstance(p0.padding, tuple) else int(p0.padding)
        dil_p = p0.dilation[0] if isinstance(p0.dilation, tuple) else int(p0.dilation)
        if not p0.ceil_mode and pad_p == 0 and dil_p == 1 and out_len >= k_p:
            pooled = (out_len - k_p) // s_p + 1
            return (pooled - 1) * s_p + k_p
        return out_len

    def _forward_sinc0(self, output: torch.Tensor, length: int) -> torch.Tensor:
        if not self.use_polyphase:
            return self.conv1d[0](output)
        out_len = self._effective_sinc0_frames(length)
        needed = (out_len + self.poly_blocks - 1) * self.sinc_stride
        if needed > length:
            x_aligned = F.pad(output, (0, needed - length))
        elif needed < length:
            x_aligned = output[:, :, :needed]
        else:
            x_aligned = output
        num_blocks = needed // self.sinc_stride
        x_poly = (
            x_aligned.reshape(1, num_blocks, self.sinc_stride)
            .transpose(1, 2)
            .unsqueeze(2)
        )
        return F.conv2d(x_poly, self.sinc_poly_weight, stride=(1, 1)).squeeze(2)

    def forward(self, waveform: torch.Tensor, input_length: int) -> torch.Tensor:
        output = self.wav_norm1d(waveform)
        for index, (convolution, pooling, normalization) in enumerate(
            zip(self.conv1d, self.pool1d, self.norm1d)
        ):
            if index == 0:
                output = torch.abs(self._forward_sinc0(output, input_length))
                output = F.leaky_relu(normalization(pooling(output)))
                if self.use_4d_stages:
                    output = output.unsqueeze(2)
            else:
                output = pooling(convolution(output))
                output = F.leaky_relu(
                    F.instance_norm(
                        output,
                        weight=normalization.weight,
                        bias=normalization.bias,
                        eps=normalization.eps,
                    )
                )
        if self.use_4d_stages:
            output = output.squeeze(2)
        return output


class Community1PyanNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.sincnet = Community1SincNet()
        self.lstm = deepcopy(_SOURCE_SEGMENTATION.lstm)
        self.linear = deepcopy(_SOURCE_SEGMENTATION.linear)
        classifier_shape = _SEGMENTATION_PACKAGE["state_dict"]["classifier.weight"].shape
        self.classifier = torch.nn.Linear(classifier_shape[1], classifier_shape[0])

    def fold_lstm_biases(self) -> None:
        with torch.no_grad():
            for layer_idx in range(self.lstm.num_layers):
                suffixes = ("", "_reverse") if self.lstm.bidirectional else ("",)
                for suffix in suffixes:
                    bias_ih = getattr(self.lstm, f"bias_ih_l{layer_idx}{suffix}")
                    bias_hh = getattr(self.lstm, f"bias_hh_l{layer_idx}{suffix}")
                    bias_ih.add_(bias_hh)
                    bias_hh.zero_()

    def forward_logits_flat_f32(
        self, waveform_f32: torch.Tensor, input_length: int, total_frames: int
    ) -> torch.Tensor:
        output = self.sincnet(waveform_f32, input_length).transpose(1, 2)
        output, _ = self.lstm(output)
        flat = output.reshape(total_frames, output.shape[-1])
        for linear in self.linear:
            flat = F.leaky_relu(linear(flat))
        return self.classifier(flat)


class _SegmentationWindowBranch(torch.nn.Module):
    def __init__(
        self,
        segmentation: Community1PyanNet,
        powerset_seg_3d: torch.Tensor,
        powerset_both_t: torch.Tensor,
        minimum_clean_frames: float,
        active_min_frames: float,
    ):
        super().__init__()
        self.segmentation = segmentation
        self.register_buffer("powerset_seg_3d", powerset_seg_3d)
        self.register_buffer("powerset_both_t", powerset_both_t)
        self.minimum_clean_frames = minimum_clean_frames
        self.active_min_frames = active_min_frames

    def forward(
        self, window_waveform: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        powerset_scores = self.segmentation.forward_logits_flat_f32(
            window_waveform, SEGMENTATION_NUM_SAMPLES, SEGMENTATION_NUM_FRAMES
        )
        powerset_classes = torch.argmax(powerset_scores, dim=-1)
        segmentations = self.powerset_seg_3d.index_select(1, powerset_classes)
        masks_both = self.powerset_both_t.index_select(2, powerset_classes)
        counts_both = torch.sum(masks_both, dim=2, keepdim=True)
        masks, clean_masks = torch.split(
            masks_both, SEGMENTATION_NUM_SPEAKERS, dim=1
        )
        total_frame_counts, clean_frame_counts = torch.split(
            counts_both, SEGMENTATION_NUM_SPEAKERS, dim=1
        )
        embedding_masks = torch.where(
            clean_frame_counts > self.minimum_clean_frames, clean_masks, masks
        )
        active = clean_frame_counts.squeeze(2) >= self.active_min_frames
        inactive = total_frame_counts.squeeze(2) == 0.0
        return segmentations, embedding_masks, active, inactive


class _SegmentationValidGate(torch.nn.Module):
    def __init__(self, traced_branch: torch.jit.ScriptModule):
        super().__init__()
        self.branch = traced_branch
        self.register_buffer(
            "zero_segmentations",
            torch.zeros(
                (1, SEGMENTATION_NUM_FRAMES, SEGMENTATION_NUM_SPEAKERS),
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "zero_masks",
            torch.zeros(
                (1, SEGMENTATION_NUM_SPEAKERS, SEGMENTATION_NUM_FRAMES),
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "false_speakers",
            torch.zeros((1, SEGMENTATION_NUM_SPEAKERS), dtype=torch.bool),
        )
        self.register_buffer(
            "true_speakers",
            torch.ones((1, SEGMENTATION_NUM_SPEAKERS), dtype=torch.bool),
        )

    def forward(
        self, window_valid: torch.Tensor, window_waveform: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if bool(window_valid[0]):
            return self.branch(window_waveform)
        return (
            self.zero_segmentations,
            self.zero_masks,
            self.false_speakers,
            self.true_speakers,
        )


class StreamingSegmentationPipelineONNX(torch.nn.Module):
    def __init__(self, segmentation: Community1PyanNet, warmup_hops: int):
        super().__init__()
        if warmup_hops < STREAM_WINDOW_HOPS:
            raise ValueError(
                f"warmup_hops ({warmup_hops}) must be >= STREAM_WINDOW_HOPS ({STREAM_WINDOW_HOPS})."
            )
        self.lstm_num_layers = int(segmentation.lstm.num_layers)
        self.warmup_hops = warmup_hops
        self.stream_hop_samples = STREAM_HOP_SAMPLES
        self.seg_num_samples = SEGMENTATION_NUM_SAMPLES
        self.fbank_tail_samples = FBANK_AUDIO_TAIL_SAMPLES
        self.max_stream_steps = MAX_STREAM_STEPS
        self.max_stream_steps_f32 = float(MAX_STREAM_STEPS)
        self.need_float_cast = IN_AUDIO_DTYPE != "F32"
        self.is_int16_input = IN_AUDIO_DTYPE == "INT16"
        self.wav_ring_samples = warmup_hops * STREAM_HOP_SAMPLES
        self.state_size = 1 + self.wav_ring_samples
        self.minimum_clean_frames = float(
            math.ceil(
                SEGMENTATION_NUM_FRAMES
                * EMBEDDING_MIN_NUM_SAMPLES
                / SEGMENTATION_NUM_SAMPLES
            )
        )
        self.active_min_frames = 0.2 * SEGMENTATION_NUM_FRAMES

        seg_table = torch.tensor(POWERSET_MAPPING, dtype=torch.float32)
        clean_table = seg_table * (
            seg_table.sum(dim=1, keepdim=True) < 2
        ).to(torch.float32)
        powerset_seg_3d = seg_table.unsqueeze(0).contiguous()
        powerset_both_t = (
            torch.cat([seg_table, clean_table], dim=1)
            .T.unsqueeze(0)
            .contiguous()
        )

        branch = _SegmentationWindowBranch(
            segmentation,
            powerset_seg_3d,
            powerset_both_t,
            self.minimum_clean_frames,
            self.active_min_frames,
        ).eval()
        with torch.inference_mode():
            traced_branch = torch.jit.trace(
                branch,
                (torch.zeros(1, 1, SEGMENTATION_NUM_SAMPLES, dtype=torch.float32),),
            )
        self.valid_gate = torch.jit.script(_SegmentationValidGate(traced_branch))

        self.register_buffer(
            "hop_positions",
            torch.arange(STREAM_HOP_SAMPLES, dtype=torch.int32).view(
                1, STREAM_HOP_SAMPLES
            ),
        )
        self.register_buffer("f32_zero", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer(
            "invalid_window_index", torch.tensor([-1], dtype=torch.int32)
        )

    def forward(
        self,
        waveform_hop: torch.Tensor,
        valid_samples: torch.Tensor,
        seg_state_in: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        step_f32, wav_ring_flat = torch.split(
            seg_state_in, [1, self.wav_ring_samples], dim=1
        )
        step = step_f32.to(torch.int32).reshape(())

        wav_2d = waveform_hop.reshape(1, self.stream_hop_samples)
        wav_f32 = wav_2d.float() if self.need_float_cast else wav_2d
        if self.is_int16_input:
            wav_f32 = wav_f32 * (1.0 / 32768.0)
        valid_clamped = torch.clamp(
            valid_samples.reshape(()), min=0, max=self.stream_hop_samples
        )
        wav_f32 = torch.where(
            self.hop_positions < valid_clamped, wav_f32, self.f32_zero
        )

        window_waveform = wav_ring_flat[:, : self.seg_num_samples].reshape(
            1, 1, self.seg_num_samples
        )
        waveform_with_tail = torch.cat(
            [wav_ring_flat[:, -self.fbank_tail_samples :], wav_f32], dim=1
        ).reshape(1, 1, self.fbank_tail_samples + self.stream_hop_samples)

        window_valid = (
            (step >= self.warmup_hops) & (step < self.max_stream_steps)
        ).view(1)
        win_k = step - self.warmup_hops
        window_index = torch.where(
            window_valid, win_k.view(1), self.invalid_window_index
        )

        segmentations, embedding_masks, active_gated, inactive = self.valid_gate(
            window_valid, window_waveform
        )

        seg_state_out = torch.cat(
            [
                torch.clamp(
                    step_f32 + 1.0, max=self.max_stream_steps_f32
                ).reshape(1, 1),
                wav_ring_flat[:, self.stream_hop_samples :],
                wav_f32,
            ],
            dim=1,
        )
        return (
            window_valid,
            window_index,
            waveform_with_tail,
            step.view(1),
            segmentations,
            embedding_masks,
            active_gated,
            inactive,
            seg_state_out,
        )


def build_sinc_filters(state: dict[str, torch.Tensor]) -> torch.Tensor:
    low_hz = state.pop("sincnet.conv1d.0.filterbank.low_hz_")
    band_hz = state.pop("sincnet.conv1d.0.filterbank.band_hz_")
    window = state.pop("sincnet.conv1d.0.filterbank.window_")
    time = state.pop("sincnet.conv1d.0.filterbank.n_")

    source = _SOURCE_SEGMENTATION.sincnet.conv1d[0].filterbank
    low = source.min_low_hz + torch.abs(low_hz)
    high = torch.clamp(
        low + source.min_band_hz + torch.abs(band_hz),
        source.min_low_hz,
        SAMPLE_RATE / 2,
    )
    band = (high - low)[:, 0]
    low_angle = torch.matmul(low, time)
    high_angle = torch.matmul(high, time)

    cosine_left = (
        (torch.sin(high_angle) - torch.sin(low_angle)) / (time / 2.0)
    ) * window
    cosine = torch.cat(
        [cosine_left, 2.0 * band[:, None], cosine_left.flip(1)], dim=1
    )

    sine_left = (
        (torch.cos(low_angle) - torch.cos(high_angle)) / (time / 2.0)
    ) * window
    sine = torch.cat(
        [sine_left, torch.zeros_like(band[:, None]), -sine_left.flip(1)], dim=1
    )
    scale = 2.0 * band[:, None]
    return torch.cat([cosine / scale, sine / scale], dim=0).unsqueeze(1)


def load_segmentation_model(checkpoint: Path) -> Community1PyanNet:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    package = load_checkpoint(checkpoint)
    hyperparameters = package.get("hyper_parameters", {})
    expected = _SEGMENTATION_PACKAGE["hyper_parameters"]
    for key, value in expected.items():
        if hyperparameters.get(key) != value:
            raise ValueError(
                f"Unsupported segmentation {key} configuration: "
                f"{hyperparameters.get(key)!r}."
            )

    state = dict(package["state_dict"])
    state["sincnet.conv1d.0.weight"] = build_sinc_filters(state)
    model = Community1PyanNet()
    model.load_state_dict(state, strict=True)
    model.sincnet.prepare_polyphase()
    model.fold_lstm_biases()
    return model.eval()


def statistics_variance_denominator(
    total: torch.Tensor, squared_weights: torch.Tensor
) -> torch.Tensor:
    denominator = total - squared_weights / total
    return torch.where(
        denominator > 0.0,
        denominator,
        denominator.new_tensor(1.0),
    )


class Community1ResNet34(torch.nn.Module):
    def __init__(self):
        super().__init__()
        source = _SOURCE_EMBEDDING.resnet
        for name in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "seg_1"):
            setattr(self, name, deepcopy(getattr(source, name)))


class Community1EmbeddingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = Community1ResNet34()


def load_embedding_model(checkpoint: Path) -> Community1EmbeddingModel:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    package = load_checkpoint(checkpoint)
    model = Community1EmbeddingModel()
    model.load_state_dict(package["state_dict"], strict=True)
    return model.eval()


def prepare_embedding_model_for_export(
    model: Community1EmbeddingModel,
) -> Community1EmbeddingModel:
    resnet = model.resnet
    resnet.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(
        resnet.conv1, resnet.bn1
    )
    resnet.bn1 = torch.nn.Identity()

    for layer in (resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4):
        for block in layer:
            block.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(
                block.conv1, block.bn1
            )
            block.bn1 = torch.nn.Identity()
            block.conv2 = torch.nn.utils.fusion.fuse_conv_bn_eval(
                block.conv2, block.bn2
            )
            block.bn2 = torch.nn.Identity()
            if len(block.shortcut) == 2:
                block.shortcut[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(
                    block.shortcut[0], block.shortcut[1]
                )
                block.shortcut[1] = torch.nn.Identity()
    return model


def resnet_temporal_geometry(resnet: Community1ResNet34) -> tuple[int, int]:
    """Derive cumulative temporal stride and right-context lookahead in fbank frames."""
    stride = int(resnet.conv1.stride[1])
    lookahead = (int(resnet.conv1.kernel_size[1]) - 1) // 2
    for layer in (resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4):
        for block in layer:
            lookahead += ((int(block.conv1.kernel_size[1]) - 1) // 2) * stride
            stride *= int(block.conv1.stride[1])
            lookahead += ((int(block.conv2.kernel_size[1]) - 1) // 2) * stride
            stride *= int(block.conv2.stride[1])
    return stride, lookahead


class KaldiFbankONNX(torch.nn.Module):
    """Fixed, ONNX-friendly equivalent of Community-1's Kaldi fbank frontend."""

    def __init__(self, normalized_float_input: bool = False):
        super().__init__()

        basis = create_stft_kernels(
            n_fft=FBANK_NFFT,
            win_length=FBANK_FRAME_LENGTH,
            window_type="hamming_sym",
            frame_length=FBANK_FRAME_LENGTH,
            dtype=torch.float64,
        )

        preemphasis = KALDI_FBANK_OPTIONS["preemphasis_coefficient"]
        coefficients = basis.clone()
        coefficients[:, :, 0] = (1.0 - preemphasis) * basis[:, :, 0]
        coefficients[:, :, :-1] -= preemphasis * basis[:, :, 1:]
        coefficients -= coefficients.mean(dim=2, keepdim=True)
        pcm_scale = (
            32768.0
            if normalized_float_input or IN_AUDIO_DTYPE != "INT16"
            else 1.0
        )
        self.register_buffer(
            "dft_kernel", (coefficients * pcm_scale).float().contiguous()
        )

        mel_bank, _ = kaldi.get_mel_banks(
            FBANK_NUM_MELS,
            FBANK_NFFT,
            SAMPLE_RATE,
            KALDI_FBANK_OPTIONS["low_freq"],
            KALDI_FBANK_OPTIONS["high_freq"],
            KALDI_FBANK_OPTIONS["vtln_low"],
            KALDI_FBANK_OPTIONS["vtln_high"],
            KALDI_FBANK_OPTIONS["vtln_warp"],
        )
        mel_bank = F.pad(mel_bank.float(), (0, 1))
        self.register_buffer("mel_kernel", mel_bank.unsqueeze(-1).contiguous())


class PLDAProjectionONNX(torch.nn.Module):
    def __init__(self, directory: Path, lda_dimension: int | None = None):
        super().__init__()
        transform_path = directory / "xvec_transform.npz"
        plda_path = directory / "plda.npz"
        if not transform_path.is_file() or not plda_path.is_file():
            raise FileNotFoundError(
                f"PLDA files not found under {directory}; expected "
                "xvec_transform.npz and plda.npz."
            )

        transform_data = np.load(transform_path)
        mean1 = transform_data["mean1"].astype(np.float32)
        mean2 = transform_data["mean2"].astype(np.float32)
        lda = transform_data["lda"].astype(np.float32)

        plda_data = np.load(plda_path)
        plda_mean = plda_data["mu"].astype(np.float32)
        if lda_dimension is None:
            lda_dimension = int(plda_mean.shape[0])
        if not 0 < lda_dimension <= plda_mean.shape[0]:
            raise ValueError("PLDA projection dimension is outside the checkpoint dimension.")
        plda_transform = plda_data["tr"]
        plda_psi = plda_data["psi"]
        within = np.linalg.inv(plda_transform.T @ plda_transform)
        between = np.linalg.inv(
            (plda_transform.T / plda_psi) @ plda_transform
        )
        covariance, whitening = eigh(between, within)
        self.psi = covariance[::-1][:lda_dimension].astype(np.float32)
        projection = whitening.T[::-1][:lda_dimension].astype(np.float32)

        lda_input_scale = math.sqrt(lda.shape[0])
        integer_scale = int(lda_input_scale)
        if (
            lda_input_scale != integer_scale
            or integer_scale <= 0
            or integer_scale & (integer_scale - 1)
        ):
            raise ValueError(
                "The PLDA LDA input scale must be an exact power of two."
            )
        lda *= np.float32(lda_input_scale)
        self.lda_output_scale = math.sqrt(lda.shape[1])

        projection_t_f64 = projection.astype(np.float64).T
        scaled_projection_t = (
            self.lda_output_scale * projection_t_f64
        ).astype(np.float32)
        plda_bias = (
            -(plda_mean.astype(np.float64) @ projection_t_f64)
        ).astype(np.float32)

        self.register_buffer("mean1", torch.from_numpy(mean1).contiguous())
        self.register_buffer(
            "neg_mean2", torch.from_numpy(-mean2).contiguous()
        )
        self.register_buffer("lda", torch.from_numpy(lda).contiguous())
        self.register_buffer(
            "scaled_projection_t",
            torch.from_numpy(scaled_projection_t).contiguous(),
        )
        self.register_buffer(
            "plda_bias", torch.from_numpy(plda_bias).contiguous()
        )

    @staticmethod
    def normalize(values: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
        return values / torch.where(norm > 0.0, norm, norm.new_tensor(1.0))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        centered = self.normalize(embeddings - self.mean1)
        lda_projected = self.normalize(
            torch.addmm(self.neg_mean2, centered, self.lda)
        )
        return torch.addmm(
            self.plda_bias, lda_projected, self.scaled_projection_t
        )


class ClusteringPreprocessONNX(torch.nn.Module):
    def forward(
        self, embeddings: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = torch.sum(embeddings - embeddings, dim=2) == 0.0
        training_indices = torch.nonzero(
            (active & valid).reshape(-1), as_tuple=False
        ).reshape(-1).to(torch.int32)
        train_embeddings = embeddings.reshape(
            -1, EMBEDDING_DIMENSION
        ).index_select(0, training_indices)
        normalized = PLDAProjectionONNX.normalize(train_embeddings)
        return train_embeddings, normalized


@torch.jit.script
def _vbx_early_exit_loop(
    max_iter_tensor: torch.Tensor,
    zero_i32: torch.Tensor,
    one_i32: torch.Tensor,
    neg_inf: torch.Tensor,
    scaled_rho: torch.Tensor,
    fa_rho_t: torch.Tensor,
    resp_t: torch.Tensor,
    priors: torch.Tensor,
    resp_sum: torch.Tensor,
    elbo_const: torch.Tensor,
    inv_num_obs: torch.Tensor,
    fa_over_fb_phi: torch.Tensor,
    neg_half_fa_phi: torch.Tensor,
    half_fb: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    previous_elbo = neg_inf
    iteration = zero_i32
    keep_going = bool(iteration < max_iter_tensor)
    while keep_going:
        inverse_precision = 1.0 / (1.0 + resp_sum * fa_over_fb_phi)
        alpha = inverse_precision * torch.matmul(resp_t, scaled_rho)
        inv_plus_alpha2 = inverse_precision + alpha.square()
        cluster_term = torch.log(priors + 1e-8) + torch.matmul(
            inv_plus_alpha2, neg_half_fa_phi
        )
        joint_t = torch.matmul(alpha, fa_rho_t) + cluster_term
        marginal = torch.logsumexp(joint_t, dim=0, keepdim=True)
        resp_t = torch.exp(joint_t - marginal)
        resp_sum = torch.sum(resp_t, dim=1, keepdim=True)
        priors = resp_sum * inv_num_obs
        elbo = (
            elbo_const
            + torch.sum(marginal)
            + half_fb
            * torch.sum(torch.log(inverse_precision) - inv_plus_alpha2)
        )
        iteration = iteration + one_i32
        keep_going = bool(
            ((iteration == one_i32) | ((elbo - previous_elbo) >= 1e-4))
            & (iteration < max_iter_tensor)
        )
        previous_elbo = elbo
    return resp_t, priors


class VBxClusteringONNX(torch.nn.Module):
    def __init__(
        self,
        phi: np.ndarray,
        fa: float = CLUSTERING_SETTINGS["Fa"],
        fb: float = CLUSTERING_SETTINGS["Fb"],
        max_iterations: int = 20,
    ):
        super().__init__()
        phi_f64 = phi.astype(np.float64)
        sqrt_phi = np.sqrt(phi_f64)
        self.fa = float(fa)
        self.fb = float(fb)
        self.half_fb = 0.5 * float(fb)
        self.fa_over_fb = float(fa / fb)
        self.max_iterations = max_iterations
        self.register_buffer(
            "scaled_sqrt_phi",
            torch.from_numpy(((fa / fb) * sqrt_phi).astype(np.float32)).unsqueeze(0),
        )
        self.register_buffer(
            "fa_sqrt_phi",
            torch.from_numpy((fa * sqrt_phi).astype(np.float32)).unsqueeze(0),
        )
        self.register_buffer(
            "fa_over_fb_phi",
            torch.from_numpy(((fa / fb) * phi_f64).astype(np.float32)).unsqueeze(0),
        )
        self.register_buffer(
            "neg_half_fa_phi",
            torch.from_numpy((-0.5 * fa * phi_f64).astype(np.float32)).unsqueeze(1),
        )
        self.register_buffer(
            "max_iter_tensor", torch.tensor(max_iterations, dtype=torch.int32)
        )
        self.register_buffer("zero_i32", torch.tensor(0, dtype=torch.int32))
        self.register_buffer("one_i32", torch.tensor(1, dtype=torch.int32))
        self.register_buffer(
            "neg_inf", torch.tensor(float("-inf"), dtype=torch.float32)
        )
        self.gaussian_dimension_term = float(
            np.float32(phi.shape[0]) * np.float32(math.log(2.0 * math.pi))
        )
        self.dimension_f32 = float(phi.shape[0])

    def forward(
        self,
        features: torch.Tensor,
        initial_clusters: torch.Tensor,
        initial_cluster_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        resp_t = torch.softmax(
            (
                initial_cluster_ids.unsqueeze(1)
                == initial_clusters.unsqueeze(0)
            ).to(features.dtype)
            * 7.0,
            dim=0,
        )
        num_obs_f = torch._shape_as_tensor(features)[0].to(features.dtype)
        num_clusters_f = torch._shape_as_tensor(initial_cluster_ids)[0].to(
            features.dtype
        )
        inv_num_obs = 1.0 / num_obs_f
        priors = torch.zeros_like(
            initial_cluster_ids, dtype=features.dtype
        ).unsqueeze(1) + (1.0 / num_clusters_f)
        resp_sum = torch.sum(resp_t, dim=1, keepdim=True)

        scaled_rho = features * self.scaled_sqrt_phi
        fa_rho_t = (features * self.fa_sqrt_phi).T
        elbo_const = (
            (-0.5 * self.fa)
            * (
                torch.sum(features.square())
                + num_obs_f * self.gaussian_dimension_term
            )
            + self.half_fb * num_clusters_f * self.dimension_f32
        )
        resp_t, priors = _vbx_early_exit_loop(
            self.max_iter_tensor,
            self.zero_i32,
            self.one_i32,
            self.neg_inf,
            scaled_rho,
            fa_rho_t,
            resp_t,
            priors,
            resp_sum,
            elbo_const,
            inv_num_obs,
            self.fa_over_fb_phi,
            self.neg_half_fa_phi,
            self.half_fb,
        )

        priors_1d = priors.reshape(-1)
        active_clusters = torch.nonzero(
            priors_1d > 1e-7, as_tuple=False
        ).reshape(-1).to(torch.int32)
        return resp_t.index_select(0, active_clusters).T, priors_1d


if SEGMENTATION_NUM_SPEAKERS == 3:
    @torch.jit.script
    def _constrained_assignment_gate(
        use_constrained: torch.Tensor,
        scores: torch.Tensor,
        inactive: torch.Tensor,
        num_clusters: torch.Tensor,
        max_local_speakers: torch.Tensor,
        unassigned_label: torch.Tensor,
        min_float32: torch.Tensor,
        num_speakers: int,
    ) -> torch.Tensor:
        if bool(use_constrained):
            option_count = num_clusters + 1
            options = torch.arange(
                option_count, dtype=torch.int32, device=scores.device
            )
            padded = F.pad(scores, (0, 1))
            c0 = options.reshape(-1, 1, 1)
            c1 = options.reshape(1, -1, 1)
            c2 = options.reshape(1, 1, -1)
            a0 = c0 < num_clusters
            a1 = c1 < num_clusters
            a2 = c2 < num_clusters
            assigned_count = (
                a0.to(torch.int32) + a1.to(torch.int32) + a2.to(torch.int32)
            )
            target_count = torch.minimum(num_clusters, max_local_speakers)
            valid = (
                (assigned_count == target_count)
                & ((c0 != c1) | (~a0))
                & ((c0 != c2) | (~a0))
                & ((c1 != c2) | (~a1))
            )
            s0, s1, s2 = torch.unbind(padded, dim=1)
            total_scores = (
                s0.unsqueeze(2).unsqueeze(3)
                + s1.unsqueeze(1).unsqueeze(3)
                + s2.unsqueeze(1).unsqueeze(2)
            )
            total_scores = torch.where(
                valid.unsqueeze(0), total_scores, min_float32
            )
            best = torch.argmax(
                torch.flatten(total_scores, start_dim=1), dim=1
            ).to(torch.int32)
            q0 = torch.div(best, option_count, rounding_mode="trunc")
            d2 = best - q0 * option_count
            q1 = torch.div(q0, option_count, rounding_mode="trunc")
            d1 = q0 - q1 * option_count
            q2 = torch.div(q1, option_count, rounding_mode="trunc")
            d0 = q1 - q2 * option_count
            raw = torch.stack([d0, d1, d2], dim=1)
            return torch.where(
                inactive | (raw == num_clusters), unassigned_label, raw
            )
        unconstrained = torch.argmax(scores, dim=2).to(torch.int32)
        return torch.where(inactive, unassigned_label, unconstrained)
else:
    @torch.jit.script
    def _constrained_assignment_gate(
        use_constrained: torch.Tensor,
        scores: torch.Tensor,
        inactive: torch.Tensor,
        num_clusters: torch.Tensor,
        max_local_speakers: torch.Tensor,
        unassigned_label: torch.Tensor,
        min_float32: torch.Tensor,
        num_speakers: int,
    ) -> torch.Tensor:
        if bool(use_constrained):
            option_count = num_clusters + 1
            padded = F.pad(scores, (0, 1))
            total_opts = int(torch.pow(option_count, num_speakers))
            flat_idx = torch.arange(
                total_opts, dtype=torch.int32, device=scores.device
            )
            exponents = torch.arange(
                num_speakers - 1, -1, -1, dtype=torch.int32, device=scores.device
            )
            divisors = torch.pow(option_count, exponents)
            digits = torch.remainder(
                torch.div(
                    flat_idx.unsqueeze(1),
                    divisors.unsqueeze(0),
                    rounding_mode="trunc",
                ),
                option_count,
            )
            assigned_mat = digits < num_clusters
            assigned_cnt = torch.sum(assigned_mat.to(torch.int32), dim=1)
            target_count = torch.minimum(num_clusters, max_local_speakers)
            eq_pairs = digits.unsqueeze(2) == digits.unsqueeze(1)
            both_asgn = assigned_mat.unsqueeze(2) & assigned_mat.unsqueeze(1)
            eye = torch.eye(
                num_speakers, dtype=torch.bool, device=scores.device
            ).unsqueeze(0)
            no_dup = ~torch.any(eq_pairs & both_asgn & (~eye), dim=(1, 2))
            valid_1d = (assigned_cnt == target_count) & no_dup
            gathered = torch.gather(
                padded.expand(-1, -1, option_count),
                2,
                digits.T.unsqueeze(0).expand(padded.shape[0], -1, -1),
            )
            totals_2d = torch.where(
                valid_1d.unsqueeze(0), torch.sum(gathered, dim=1), min_float32
            )
            best = torch.argmax(totals_2d, dim=1).to(torch.int32)
            raw = digits.index_select(0, best)
            return torch.where(
                inactive | (raw == num_clusters), unassigned_label, raw
            )
        unconstrained = torch.argmax(scores, dim=2).to(torch.int32)
        return torch.where(inactive, unassigned_label, unconstrained)


class ClusteringFinalizeONNX(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "max_local_speakers",
            torch.tensor(SEGMENTATION_NUM_SPEAKERS, dtype=torch.int32),
        )
        self.register_buffer(
            "unassigned_label", torch.tensor(-2, dtype=torch.int32),
        )
        self.register_buffer(
            "positive_inf", torch.tensor(float("inf"), dtype=torch.float32)
        )
        self.register_buffer(
            "fallback_inactive_score",
            torch.tensor(-1e6, dtype=torch.float32),
        )
        self.register_buffer(
            "min_float32",
            torch.tensor(torch.finfo(torch.float32).min, dtype=torch.float32),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        train_embeddings: torch.Tensor,
        inactive: torch.Tensor,
        centroid_weights: torch.Tensor,
        constrained: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight_sums = torch.sum(centroid_weights, dim=0).unsqueeze(1)
        centroids = torch.matmul(
            centroid_weights.T, train_embeddings
        ) / weight_sums

        cosine = torch.matmul(embeddings, centroids.T) / (
            torch.linalg.vector_norm(embeddings, dim=2, keepdim=True)
            * torch.linalg.vector_norm(centroids, dim=1, keepdim=True).T
        )
        scores = 1.0 + cosine
        finite_scores = (scores - scores) == 0.0
        finite_minimum = torch.amin(
            torch.where(finite_scores, scores, self.positive_inf)
        )
        inactive_score = torch.where(
            finite_minimum < self.positive_inf,
            finite_minimum - 1.0,
            self.fallback_inactive_score,
        )
        scores = torch.where(
            finite_scores & (~inactive.unsqueeze(2)), scores, inactive_score
        )
        num_clusters = torch._shape_as_tensor(centroid_weights)[1].to(
            torch.int32
        )
        assignments = _constrained_assignment_gate(
            constrained.reshape(()),
            scores,
            inactive,
            num_clusters,
            self.max_local_speakers,
            self.unassigned_label,
            self.min_float32,
            SEGMENTATION_NUM_SPEAKERS,
        )
        return assignments, centroids


class StreamingKaldiFbankONNX(torch.nn.Module):
    def __init__(self, num_frames: int):
        super().__init__()
        base = KaldiFbankONNX(normalized_float_input=True)
        self.num_frames = num_frames
        self.num_blocks = num_frames + FBANK_WARMUP_FRAMES
        self.full_blocks, self.rem_samples = divmod(
            FBANK_FRAME_LENGTH, FBANK_FRAME_SHIFT
        )
        mel_2d = base.mel_kernel.squeeze(-1)
        active_bins = torch.nonzero(
            mel_2d.abs().sum(dim=0) > 0.0, as_tuple=False
        ).reshape(-1)
        n_bins = FBANK_NFFT // 2 + 1
        real_k = base.dft_kernel[:n_bins].index_select(0, active_bins).squeeze(1)
        imag_k = base.dft_kernel[n_bins:].index_select(0, active_bins).squeeze(1)
        self.n_active_bins = int(active_bins.numel())
        self.register_buffer(
            "dft_weight_t",
            torch.cat([real_k, imag_k], dim=0).T.contiguous(),
        )
        self.register_buffer(
            "mel_weight_t",
            mel_2d.index_select(1, active_bins).T.contiguous(),
        )

    def forward(self, waveform_with_tail: torch.Tensor) -> torch.Tensor:
        blocks = waveform_with_tail.reshape(self.num_blocks, FBANK_FRAME_SHIFT)
        parts = [
            blocks[idx : idx + self.num_frames]
            for idx in range(self.full_blocks)
        ]
        if self.rem_samples > 0:
            parts.append(
                blocks[
                    self.full_blocks : self.full_blocks + self.num_frames,
                    : self.rem_samples,
                ]
            )
        frames = (
            parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        )
        power = (
            torch.matmul(frames, self.dft_weight_t)
            .square()
            .reshape(self.num_frames, 2, self.n_active_bins)
            .sum(dim=1)
        )
        features = torch.matmul(power, self.mel_weight_t)
        return torch.clamp(features, min=torch.finfo(torch.float32).eps).log()


class StreamingRollingCMNONNX(torch.nn.Module):
    def __init__(self, prev_hops: int):
        super().__init__()
        self.prev_hops = prev_hops

    def forward(
        self,
        raw_mel: torch.Tensor,
        mel_valid_col: torch.Tensor,
        prev_mel_sums: list[torch.Tensor] | None = None,
        prev_valid_sums: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cur_mel_sum = torch.matmul(mel_valid_col.T, raw_mel)
        cur_v_sum = mel_valid_col.sum(dim=0, keepdim=True)
        if (
            self.prev_hops > 0
            and prev_mel_sums is not None
            and prev_valid_sums is not None
        ):
            total_mel = cur_mel_sum
            for prev_m in prev_mel_sums:
                total_mel = total_mel + prev_m
            total_v = cur_v_sum
            for prev_v in prev_valid_sums:
                total_v = total_v + prev_v
            cmn_mean = total_mel / torch.clamp(total_v, min=1.0)
            next_state_parts = [
                *prev_mel_sums[1:],
                cur_mel_sum,
                *prev_valid_sums[1:],
                cur_v_sum,
            ]
        else:
            cmn_mean = cur_mel_sum / torch.clamp(cur_v_sum, min=1.0)
            next_state_parts = []
        return (raw_mel - cmn_mean) * mel_valid_col, next_state_parts


class StreamingStatsPoolONNX(torch.nn.Module):
    def __init__(self, seg_1: torch.nn.Linear):
        super().__init__()
        self.register_buffer(
            "seg_1_weight_t", seg_1.weight.detach().T.contiguous()
        )
        self.register_buffer("seg_1_bias", seg_1.bias.detach().clone())

    def forward(
        self, enc_win: torch.Tensor, weights_2d: torch.Tensor
    ) -> torch.Tensor:
        enc_2d = enc_win.squeeze(0)
        w_2d = weights_2d.squeeze(0)
        total = w_2d.sum(dim=1, keepdim=True) + 1e-8
        mean = torch.matmul(w_2d, enc_2d) / total
        var_rows = [
            torch.matmul(
                w_2d[spk : spk + 1],
                (enc_2d - mean[spk : spk + 1]).square(),
            )
            for spk in range(SEGMENTATION_NUM_SPEAKERS)
        ]
        sq_weights = w_2d.square().sum(dim=1, keepdim=True)
        variance = torch.cat(var_rows, dim=0) / statistics_variance_denominator(
            total, sq_weights
        )
        pooled = torch.cat([mean, torch.sqrt(variance)], dim=1)
        return torch.addmm(
            self.seg_1_bias, pooled, self.seg_1_weight_t
        ).unsqueeze(0)


if SEGMENTATION_NUM_SPEAKERS == 3:
    @torch.jit.script
    def _pool_stats_inner(
        enc_win: torch.Tensor,
        weights_2d: torch.Tensor,
        f32_one: torch.Tensor,
        num_speakers: int,
    ) -> torch.Tensor:
        enc_2d = enc_win.squeeze(0)
        w_2d = weights_2d.squeeze(0)
        total = w_2d.sum(dim=1, keepdim=True) + 1e-8
        mean = torch.matmul(w_2d, enc_2d) / total
        v0 = torch.matmul(w_2d[0:1], (enc_2d - mean[0:1]).square())
        v1 = torch.matmul(w_2d[1:2], (enc_2d - mean[1:2]).square())
        v2 = torch.matmul(w_2d[2:3], (enc_2d - mean[2:3]).square())
        num_var = torch.cat([v0, v1, v2], dim=0)
        sq_weights = w_2d.square().sum(dim=1, keepdim=True)
        denom = total - sq_weights / total
        safe_denom = torch.where(denom > 0.0, denom, f32_one)
        return torch.cat([mean, torch.sqrt(num_var / safe_denom)], dim=1)
else:
    @torch.jit.script
    def _pool_stats_inner(
        enc_win: torch.Tensor,
        weights_2d: torch.Tensor,
        f32_one: torch.Tensor,
        num_speakers: int,
    ) -> torch.Tensor:
        total = weights_2d.sum(dim=2, keepdim=True) + 1e-8
        mean3 = torch.matmul(weights_2d, enc_win) / total
        sq_diff = torch.square(enc_win.unsqueeze(1) - mean3.unsqueeze(2))
        sq_weights = torch.square(weights_2d).sum(dim=2, keepdim=True)
        denom = total - sq_weights / total
        safe_denom = torch.where(denom > 0.0, denom, f32_one)
        variance = (
            torch.matmul(weights_2d.unsqueeze(2), sq_diff).squeeze(2)
            / safe_denom
        )
        return torch.cat([mean3, torch.sqrt(variance)], dim=2).reshape(
            num_speakers, -1
        )


@torch.jit.script
def _pool_plda_if_gate(
    has_any_mask: torch.Tensor,
    retained_enc: torch.Tensor,
    enc_step_head: torch.Tensor,
    use_odd_mask: torch.Tensor,
    emb_num_frames: int,
    num_speakers: int,
    emb_dim: int,
    masks: torch.Tensor,
    active: torch.Tensor,
    mask_indices_even: torch.Tensor,
    mask_indices_odd: torch.Tensor,
    seg_1_weight_t: torch.Tensor,
    seg_1_bias: torch.Tensor,
    mean1: torch.Tensor,
    neg_mean2: torch.Tensor,
    lda: torch.Tensor,
    scaled_projection_t: torch.Tensor,
    plda_bias: torch.Tensor,
    f32_one: torch.Tensor,
    silent_embeddings: torch.Tensor,
    empty_train_embeddings: torch.Tensor,
    empty_train_features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if bool(has_any_mask):
        enc_win = torch.cat([retained_enc, enc_step_head], dim=1)[
            :, :emb_num_frames, :
        ]
        mask_idx = torch.where(
            use_odd_mask, mask_indices_odd, mask_indices_even
        )
        weights_2d = masks.index_select(2, mask_idx)
        pooled = _pool_stats_inner(enc_win, weights_2d, f32_one, num_speakers)
        embeddings = torch.addmm(seg_1_bias, pooled, seg_1_weight_t).unsqueeze(0)

        valid = torch.sum(embeddings - embeddings, dim=2) == 0.0
        training_indices = (
            torch.nonzero((active & valid).reshape(-1))
            .reshape(-1)
            .to(torch.int32)
        )
        train_embeddings = embeddings.reshape(-1, emb_dim).index_select(
            0, training_indices
        )
        norm_tr = torch.linalg.vector_norm(
            train_embeddings, dim=-1, keepdim=True
        )
        normalized = train_embeddings / torch.where(
            norm_tr > 0.0, norm_tr, f32_one
        )

        centered = train_embeddings - mean1
        norm_c = torch.linalg.vector_norm(centered, dim=-1, keepdim=True)
        centered_norm = centered / torch.where(
            norm_c > 0.0, norm_c, f32_one
        )
        lda_raw = torch.addmm(neg_mean2, centered_norm, lda)
        norm_lda = torch.linalg.vector_norm(lda_raw, dim=-1, keepdim=True)
        lda_projected = lda_raw / torch.where(
            norm_lda > 0.0, norm_lda, f32_one
        )
        train_features = torch.addmm(
            plda_bias, lda_projected, scaled_projection_t
        )
        return embeddings, train_embeddings, train_features, normalized
    return (
        silent_embeddings,
        empty_train_embeddings,
        empty_train_features,
        empty_train_embeddings,
    )


class StreamingEmbeddingPipelineONNX(torch.nn.Module):
    def __init__(
        self,
        embedding_model: Community1EmbeddingModel,
        plda_directory: Path,
    ):
        super().__init__()
        self.fbank = StreamingKaldiFbankONNX(HOP_FBANK_FRAMES)
        resnet = embedding_model.resnet
        self.cmn_prev_hops = max(0, STREAM_WINDOW_HOPS - 1)
        self.cmn = StreamingRollingCMNONNX(self.cmn_prev_hops)
        self.pool = StreamingStatsPoolONNX(resnet.seg_1)
        self.plda = PLDAProjectionONNX(plda_directory)
        self.clustering_preprocess = ClusteringPreprocessONNX()

        stride, lookahead_fbank = resnet_temporal_geometry(resnet)
        if lookahead_fbank % stride != 0:
            raise ValueError(
                f"ResNet lookahead ({lookahead_fbank}) must be divisible by stride ({stride})."
            )
        self.resnet_stride = stride
        self.lookahead_fbank = lookahead_fbank
        self.lookahead_frames = lookahead_fbank // stride
        self.flush_hops = math.ceil(lookahead_fbank / HOP_FBANK_FRAMES)
        self.warmup_hops = (STREAM_WINDOW_HOPS - 1) + self.flush_hops

        rem_even = (HOP_FBANK_FRAMES - FBANK_WARMUP_FRAMES) % stride
        rem_hop = HOP_FBANK_FRAMES % stride
        if (rem_even + 2 * rem_hop) % stride != rem_even:
            raise ValueError(
                f"Unsupported fbank hop remainder {rem_hop} for ResNet stride {stride}; "
                "expected 2-phase periodicity."
            )
        rem_odd = (rem_even + rem_hop) % stride
        self.fifo_capacity = max(rem_even, rem_odd, 1)
        self.consume_s0 = (
            (HOP_FBANK_FRAMES - FBANK_WARMUP_FRAMES) // stride
        ) * stride
        self.consume_odd = ((rem_even + HOP_FBANK_FRAMES) // stride) * stride
        self.consume_even = ((rem_odd + HOP_FBANK_FRAMES) // stride) * stride
        if min(self.consume_s0, self.consume_odd, self.consume_even) <= 0:
            raise ValueError("Streaming hop is too short for one ResNet stride.")

        start_s0 = self.fifo_capacity + FBANK_WARMUP_FRAMES
        start_odd = self.fifo_capacity - rem_even
        start_even = self.fifo_capacity - rem_odd

        self.enc_step_s0 = self.consume_s0 // stride
        self.enc_step_odd = self.consume_odd // stride
        self.enc_step_even = self.consume_even // stride
        self.min_enc_step = min(
            self.enc_step_s0, self.enc_step_odd, self.enc_step_even
        )
        self.max_enc_step = max(
            self.enc_step_s0, self.enc_step_odd, self.enc_step_even
        )
        emitted_at_warmup = (
            (self.warmup_hops + 1) * HOP_FBANK_FRAMES - FBANK_WARMUP_FRAMES
        ) // stride
        self.enc_ring_frames = emitted_at_warmup - self.lookahead_frames
        if self.enc_ring_frames < EMBEDDING_FEATURE_NUM_FRAMES:
            raise ValueError(
                "Encoded ring buffer is shorter than one embedding window."
            )
        self.enc_ring_state_frames = self.enc_ring_frames - self.min_enc_step

        def prepare_nctf_conv(
            conv: torch.nn.Conv2d,
        ) -> tuple[
            torch.Tensor, torch.Tensor, tuple[int, int], tuple[int, int]
        ]:
            weight = conv.weight.detach().transpose(2, 3).contiguous()
            bias = conv.bias.detach().clone()
            stride_tf = (int(conv.stride[1]), int(conv.stride[0]))
            if conv.bias is None or conv.dilation != (1, 1) or conv.groups != 1:
                raise ValueError("Streaming convolutions require fused bias, unit dilation and no groups.")
            pad_tf = (0, int(conv.padding[0]))
            return weight, bias, stride_tf, pad_tf

        if (
            resnet.conv1.kernel_size != (3, 3)
            or resnet.conv1.stride != (1, 1)
            or resnet.conv1.padding != (1, 1)
        ):
            raise ValueError("Streaming stem requires a centered stride-one 3x3 convolution.")
        c0_w, c0_b, self.c0_stride, self.c0_pad = prepare_nctf_conv(
            resnet.conv1
        )
        self.register_buffer("c0_weight", c0_w)
        self.register_buffer("c0_bias", c0_b)

        self.block_meta: list[
            tuple[
                str,
                str,
                tuple[int, int],
                tuple[int, int],
                tuple[int, int],
                tuple[int, int],
                bool,
                tuple[int, int],
                tuple[int, int],
                int,
                int,
                int,
            ]
        ] = []
        rn_specs: list[tuple[str, tuple[int, ...]]] = [
            ("v_hist", (1, 1, self.lookahead_fbank, 1)),
            ("rn_conv1", (1, 1, 2, FBANK_NUM_MELS)),
        ]
        freq = FBANK_NUM_MELS
        in_ch = int(resnet.conv1.out_channels)
        cumulative_stride = int(resnet.conv1.stride[1])
        cumulative_delay = (int(resnet.conv1.kernel_size[1]) - 1) // 2
        self.block_validity: dict[str, tuple[int, int, int]] = {}
        unique_strides: list[int] = [1]
        for lname, layer in (
            ("layer1", resnet.layer1),
            ("layer2", resnet.layer2),
            ("layer3", resnet.layer3),
            ("layer4", resnet.layer4),
        ):
            for block_idx, block in enumerate(layer):
                tag = f"{lname}_{block_idx}"
                s_b = int(block.conv1.stride[1])
                if (
                    block.conv1.kernel_size != (3, 3)
                    or block.conv2.kernel_size != (3, 3)
                    or block.conv1.padding != (1, 1)
                    or block.conv2.padding != (1, 1)
                    or s_b not in (1, 2)
                    or block.conv2.stride != (1, 1)
                ):
                    raise ValueError(f"Unsupported delay-line convolution geometry in {tag}.")
                if (cumulative_delay + 1) % s_b:
                    raise ValueError(f"Unsupported stride phase in {tag}: delay={cumulative_delay}, stride={s_b}.")
                cumulative_stride *= s_b
                if cumulative_stride not in unique_strides:
                    unique_strides.append(cumulative_stride)
                first_delay = (cumulative_delay + 1) // s_b
                cumulative_delay = first_delay + 1
                self.block_validity[tag] = (cumulative_stride, first_delay, cumulative_delay)
                out_ch = int(block.conv2.out_channels)
                out_freq = (
                    freq + 2 * block.conv1.padding[0] - block.conv1.kernel_size[0]
                ) // block.conv1.stride[0] + 1
                w1, b1, s1, p1 = prepare_nctf_conv(block.conv1)
                w2, b2, s2, p2 = prepare_nctf_conv(block.conv2)
                self.register_buffer(f"{tag}_w1", w1)
                self.register_buffer(f"{tag}_b1", b1)
                self.register_buffer(f"{tag}_w2", w2)
                self.register_buffer(f"{tag}_b2", b2)
                has_sc = len(block.shortcut) > 0
                if has_sc != (s_b == 2):
                    raise ValueError(f"Streaming shortcut in {tag} must match a stride-two transition.")
                if has_sc:
                    if (
                        block.shortcut[0].kernel_size != (1, 1)
                        or block.shortcut[0].padding != (0, 0)
                        or block.shortcut[0].stride != block.conv1.stride
                    ):
                        raise ValueError(f"Unsupported projection shortcut geometry in {tag}.")
                    ws, bs, ss, ps = prepare_nctf_conv(block.shortcut[0])
                    self.register_buffer(f"{tag}_ws", ws)
                    self.register_buffer(f"{tag}_bs", bs)
                else:
                    ss, ps = (1, 1), (0, 0)
                c1_frames = 3 if has_sc else 2
                c1_size = in_ch * c1_frames * freq
                c2_size = out_ch * 2 * out_freq
                rn_specs.append((f"rn_{tag}_c1", (1, in_ch, c1_frames, freq)))
                rn_specs.append((f"rn_{tag}_c2", (1, out_ch, 2, out_freq)))
                self.block_meta.append(
                    (
                        lname,
                        tag,
                        s1,
                        p1,
                        s2,
                        p2,
                        has_sc,
                        ss,
                        ps,
                        c1_frames,
                        c1_size,
                        c2_size,
                    )
                )
                in_ch = out_ch
                freq = out_freq
        self.unique_strides = tuple(unique_strides)

        if cumulative_delay * cumulative_stride != self.lookahead_fbank:
            raise ValueError("Derived streaming delay does not match the ResNet receptive field.")
        if freq * in_ch != EMBEDDING_POOL_CHANNELS:
            raise ValueError("Derived ResNet frequency/channels do not match the checkpoint statistics head.")
        idx_even = torch.div(
            torch.arange(EMBEDDING_FEATURE_NUM_FRAMES, dtype=torch.int32)
            * SEGMENTATION_NUM_FRAMES,
            EMBEDDING_FEATURE_NUM_FRAMES,
            rounding_mode="floor",
        )
        idx_odd = torch.clamp(
            torch.div(
                (
                    torch.arange(EMBEDDING_FEATURE_NUM_FRAMES, dtype=torch.int32)
                    * stride
                    - rem_hop
                )
                * SEGMENTATION_NUM_FRAMES,
                EMBEDDING_FEATURE_NUM_FRAMES * stride,
                rounding_mode="floor",
            ),
            min=0,
            max=SEGMENTATION_NUM_FRAMES - 1,
        )
        self.register_buffer("mask_indices_even", idx_even)
        self.register_buffer("mask_indices_odd", idx_odd)
        self.register_buffer(
            "silent_embeddings",
            self.pool.seg_1_bias.view(1, 1, EMBEDDING_DIMENSION)
            .expand(1, SEGMENTATION_NUM_SPEAKERS, EMBEDDING_DIMENSION)
            .contiguous(),
        )
        self.register_buffer(
            "empty_train_embeddings",
            torch.zeros((0, EMBEDDING_DIMENSION), dtype=torch.float32),
        )
        self.register_buffer(
            "empty_train_features",
            torch.zeros((0, PLDA_DIMENSION), dtype=torch.float32),
        )
        self.register_buffer("f32_one", torch.tensor(1.0, dtype=torch.float32))

        self.warmup_is_odd = bool(self.warmup_hops & 1)
        min_retained_frames = self.enc_ring_state_frames - (
            self.max_enc_step - self.min_enc_step
        )
        self.enc_head_needed = max(
            0, EMBEDDING_FEATURE_NUM_FRAMES - min_retained_frames
        )
        self.direct_enc_state_forwarding = (
            self.enc_ring_state_frames >= self.max_enc_step
        )

        end_s0 = start_s0 + self.consume_s0
        end_odd = start_odd + self.consume_odd
        end_even = start_even + self.consume_even
        self.same_s0_even_end = end_s0 == end_even
        drop_s0 = self.enc_step_s0 - self.min_enc_step
        drop_odd = self.enc_step_odd - self.min_enc_step
        drop_even = self.enc_step_even - self.min_enc_step
        self.same_s0_odd_drop = drop_s0 == drop_odd

        self.register_buffer(
            "frame_starts",
            (
                torch.arange(HOP_FBANK_FRAMES, dtype=torch.int32)
                * FBANK_FRAME_SHIFT
            ).view(HOP_FBANK_FRAMES, 1),
        )
        self.register_buffer(
            "frame_ends",
            (
                torch.arange(HOP_FBANK_FRAMES, dtype=torch.int32)
                * FBANK_FRAME_SHIFT
                + FBANK_FRAME_LENGTH
            ).view(HOP_FBANK_FRAMES, 1),
        )
        self.register_buffer("i32_zero", torch.tensor(0, dtype=torch.int32))
        self.register_buffer(
            "i32_tail", torch.tensor(FBANK_AUDIO_TAIL_SAMPLES, dtype=torch.int32)
        )
        self.register_buffer(
            "i64_start_s0", torch.tensor([start_s0], dtype=torch.int64)
        )
        self.register_buffer(
            "i64_start_odd", torch.tensor([start_odd], dtype=torch.int64)
        )
        self.register_buffer(
            "i64_start_even", torch.tensor([start_even], dtype=torch.int64)
        )
        self.register_buffer(
            "i64_end_s0", torch.tensor([end_s0], dtype=torch.int64)
        )
        self.register_buffer(
            "i64_end_odd", torch.tensor([end_odd], dtype=torch.int64)
        )
        self.register_buffer(
            "i64_end_even", torch.tensor([end_even], dtype=torch.int64)
        )
        self.register_buffer(
            "i64_drop_s0", torch.tensor(drop_s0, dtype=torch.int64)
        )
        self.register_buffer(
            "i64_drop_odd", torch.tensor(drop_odd, dtype=torch.int64)
        )
        self.register_buffer(
            "i64_drop_even", torch.tensor(drop_even, dtype=torch.int64)
        )
        self.register_buffer(
            "i64_min_enc_step",
            torch.tensor(self.min_enc_step, dtype=torch.int64),
        )

        prefix_specs: list[tuple[str, tuple[int, ...]]] = [
            ("audio_tail_valid", (1,)),
        ]
        for hop_idx in range(self.cmn_prev_hops):
            prefix_specs.append((f"cmn_mel_sum_{hop_idx}", (1, FBANK_NUM_MELS)))
        for hop_idx in range(self.cmn_prev_hops):
            prefix_specs.append((f"cmn_valid_sum_{hop_idx}", (1, 1)))
        prefix_specs.extend(
            [
                ("fbank_fifo", (1, 1, self.fifo_capacity, FBANK_NUM_MELS)),
                ("fbank_v_fifo", (1, 1, self.fifo_capacity, 1)),
                (
                    "enc_ring",
                    (1, self.enc_ring_state_frames, EMBEDDING_POOL_CHANNELS),
                ),
            ]
        )
        self.state_specs = prefix_specs + rn_specs
        self.state_sizes = [int(np.prod(shape)) for _, shape in self.state_specs]
        self.state_size = sum(self.state_sizes)

    def _run_streaming_resnet(
        self,
        x_in: torch.Tensor,
        v_in: torch.Tensor,
        st: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        v_r1 = torch.cat([st["v_hist"], v_in], dim=2)

        orig_r1 = self.lookahead_fbank
        rn_tails = [
            v_r1[:, :, -orig_r1:, :].reshape(1, orig_r1),
        ]

        v_stages = {
            s: (v_r1 if s == 1 else v_r1[:, :, ::s, :])
            for s in self.unique_strides
        }
        v_slices: dict[tuple[int, int], torch.Tensor] = {}

        def get_validity(stage_stride: int, delay: int) -> torch.Tensor:
            key = (stage_stride, delay)
            cached = v_slices.get(key)
            if cached is None:
                orig = orig_r1 // stage_stride
                cached = v_stages[stage_stride][:, :, orig - delay : -delay, :]
                v_slices[key] = cached
            return cached

        z = torch.cat([st["rn_conv1"], x_in], dim=2)
        rn_tails.append(x_in[:, :, -2:, :].reshape(1, 2 * FBANK_NUM_MELS))
        y = (
            F.relu(
                F.conv2d(
                    z,
                    self.c0_weight,
                    self.c0_bias,
                    stride=self.c0_stride,
                    padding=self.c0_pad,
                )
            )
            * get_validity(1, 1)
        )

        for (
            lname,
            tag,
            s1,
            p1,
            s2,
            p2,
            has_sc,
            ss,
            ps,
            c1_frames,
            c1_size,
            c2_size,
        ) in self.block_meta:
            stage_stride, first_delay, second_delay = self.block_validity[tag]
            w1 = getattr(self, f"{tag}_w1")
            b1 = getattr(self, f"{tag}_b1")
            w2 = getattr(self, f"{tag}_w2")
            b2 = getattr(self, f"{tag}_b2")
            c1 = st[f"rn_{tag}_c1"]
            c2 = st[f"rn_{tag}_c2"]

            z1 = torch.cat([c1, y], dim=2)
            rn_tails.append(y[:, :, -c1_frames:, :].reshape(1, c1_size))
            vu = get_validity(stage_stride, first_delay)
            vw = get_validity(stage_stride, second_delay)
            if has_sc:
                ws = getattr(self, f"{tag}_ws")
                bs = getattr(self, f"{tag}_bs")
                u = (
                    F.relu(
                        F.conv2d(
                            z1[:, :, 1:-1, :], w1, b1, stride=s1, padding=p1
                        )
                    )
                    * vu
                )
                z2 = torch.cat([c2, u], dim=2)
                rn_tails.append(u[:, :, -2:, :].reshape(1, c2_size))
                w = F.conv2d(z2, w2, b2, stride=s2, padding=p2)
                sc = F.conv2d(
                    z1[:, :, :-3, :], ws, bs, stride=ss, padding=ps
                )
                y = F.relu(w + sc) * vw
            else:
                u = F.relu(F.conv2d(z1, w1, b1, stride=s1, padding=p1)) * vu
                z2 = torch.cat([c2, u], dim=2)
                rn_tails.append(u[:, :, -2:, :].reshape(1, c2_size))
                w = F.conv2d(z2, w2, b2, stride=s2, padding=p2)
                y = F.relu(w + z1[:, :, :-2, :]) * vw

        enc_step = y.permute(0, 2, 1, 3).reshape(
            1, -1, EMBEDDING_POOL_CHANNELS
        )
        return enc_step, rn_tails

    def forward(
        self,
        waveform_with_tail: torch.Tensor,
        valid_samples: torch.Tensor,
        step_index: torch.Tensor,
        masks: torch.Tensor,
        active: torch.Tensor,
        emb_state_in: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        parts = torch.split(emb_state_in, self.state_sizes, dim=1)
        st = {
            name: part.reshape(shape)
            for (name, shape), part in zip(self.state_specs, parts)
        }

        step = step_index.reshape(())
        is_step0 = step == 0
        is_even_step = (step & 1) == 0
        is_even_ge2 = (step >= 2) & is_even_step
        valid_clamped = torch.clamp(
            valid_samples.reshape(()), min=0, max=STREAM_HOP_SAMPLES
        )

        raw_mel = self.fbank(waveform_with_tail)

        tail_valid = st["audio_tail_valid"].to(torch.int32).reshape(())
        start_sample = torch.where(
            is_step0 | (tail_valid < FBANK_AUDIO_TAIL_SAMPLES),
            self.i32_tail,
            self.i32_zero,
        )
        end_sample = FBANK_AUDIO_TAIL_SAMPLES + valid_clamped
        mel_valid_col = (
            (self.frame_starts >= start_sample)
            & (self.frame_ends <= end_sample)
        ).to(torch.float32)
        next_tail_valid = (
            torch.clamp(
                valid_clamped - (STREAM_HOP_SAMPLES - FBANK_AUDIO_TAIL_SAMPLES),
                min=0,
                max=FBANK_AUDIO_TAIL_SAMPLES,
            )
            .to(torch.float32)
            .reshape(1, 1)
        )

        state_out_parts = [next_tail_valid]
        if self.cmn_prev_hops > 0:
            prev_mel_sums = [
                st[f"cmn_mel_sum_{hop_idx}"]
                for hop_idx in range(self.cmn_prev_hops)
            ]
            prev_valid_sums = [
                st[f"cmn_valid_sum_{hop_idx}"]
                for hop_idx in range(self.cmn_prev_hops)
            ]
            norm_mel, cmn_next_parts = self.cmn(
                raw_mel,
                mel_valid_col,
                prev_mel_sums,
                prev_valid_sums,
            )
            state_out_parts.extend(cmn_next_parts)
        else:
            norm_mel, _ = self.cmn(raw_mel, mel_valid_col)

        mel_4d = norm_mel.reshape(1, 1, HOP_FBANK_FRAMES, FBANK_NUM_MELS)
        v_4d = mel_valid_col.reshape(1, 1, HOP_FBANK_FRAMES, 1)

        cat_x = torch.cat([st["fbank_fifo"], mel_4d], dim=2)
        cat_v = torch.cat([st["fbank_v_fifo"], v_4d], dim=2)
        slice_start = torch.where(
            is_step0,
            self.i64_start_s0,
            torch.where(is_even_ge2, self.i64_start_even, self.i64_start_odd),
        )
        if self.same_s0_even_end:
            slice_end = torch.where(
                is_step0 | is_even_ge2, self.i64_end_s0, self.i64_end_odd
            )
        else:
            slice_end = torch.where(
                is_step0,
                self.i64_end_s0,
                torch.where(is_even_ge2, self.i64_end_even, self.i64_end_odd),
            )
        x_in = cat_x[:, :, slice_start[0] : slice_end[0], :]
        v_in = cat_v[:, :, slice_start[0] : slice_end[0], :]
        next_fifo = norm_mel[-self.fifo_capacity :, :].reshape(
            1, self.fifo_capacity * FBANK_NUM_MELS
        )
        next_vfifo = mel_valid_col[-self.fifo_capacity :, :].reshape(
            1, self.fifo_capacity
        )

        enc_step, rn_tails = self._run_streaming_resnet(x_in, v_in, st)

        if self.max_enc_step == self.min_enc_step:
            drop = None
            retained_enc = st["enc_ring"]
        elif self.same_s0_odd_drop:
            drop = torch.where(
                is_even_ge2, self.i64_drop_even, self.i64_drop_odd
            )
            retained_enc = st["enc_ring"][:, drop:, :]
        else:
            drop = torch.where(
                is_step0,
                self.i64_drop_s0,
                torch.where(is_even_ge2, self.i64_drop_even, self.i64_drop_odd),
            )
            retained_enc = st["enc_ring"][:, drop:, :]

        has_any_mask = torch.amax(masks) > 0.0
        use_odd_mask = is_even_step if self.warmup_is_odd else (~is_even_step)
        enc_step_head = (
            enc_step[:, : self.enc_head_needed, :]
            if self.enc_head_needed > 0
            else enc_step[:, :0, :]
        )
        embeddings, train_embeddings, train_features, normalized = (
            _pool_plda_if_gate(
                has_any_mask,
                retained_enc,
                enc_step_head,
                use_odd_mask,
                EMBEDDING_FEATURE_NUM_FRAMES,
                SEGMENTATION_NUM_SPEAKERS,
                EMBEDDING_DIMENSION,
                masks,
                active,
                self.mask_indices_even,
                self.mask_indices_odd,
                self.pool.seg_1_weight_t,
                self.pool.seg_1_bias,
                self.plda.mean1,
                self.plda.neg_mean2,
                self.plda.lda,
                self.plda.scaled_projection_t,
                self.plda.plda_bias,
                self.f32_one,
                self.silent_embeddings,
                self.empty_train_embeddings,
                self.empty_train_features,
            )
        )

        if self.direct_enc_state_forwarding:
            state_start = (
                self.i64_min_enc_step
                if drop is None
                else (self.i64_min_enc_step + drop)
            )
            enc_state_parts = [
                st["enc_ring"][:, state_start:, :].reshape(1, -1),
                enc_step.reshape(1, -1),
            ]
        else:
            next_enc_ring = torch.cat([retained_enc, enc_step], dim=1)
            enc_state_parts = [
                next_enc_ring[:, self.min_enc_step :, :].reshape(
                    1, self.enc_ring_state_frames * EMBEDDING_POOL_CHANNELS
                )
            ]

        state_out_parts.extend(
            [
                next_fifo,
                next_vfifo,
                *enc_state_parts,
                *rn_tails,
            ]
        )
        emb_state_out = torch.cat(state_out_parts, dim=1)
        return (
            embeddings,
            train_embeddings,
            train_features,
            normalized,
            emb_state_out,
        )


class _ScatterNDAdd2D(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        data: torch.Tensor,
        indices_2d: torch.Tensor,
        updates: torch.Tensor,
    ) -> torch.Tensor:
        return data.index_add(0, indices_2d.squeeze(1), updates)

    @staticmethod
    def symbolic(g: Any, data: Any, indices_2d: Any, updates: Any) -> Any:
        return g.op("ScatterND", data, indices_2d, updates, reduction_s="add")


class ReconstructionPipelineONNX(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.chunk_duration_in_frames = (
            SEGMENTATION_WINDOW_DURATION / SEGMENTATION_RECEPTIVE_FIELD["step"]
        )
        self.chunk_step_in_frames = (
            SEGMENTATION_STEP / SEGMENTATION_RECEPTIVE_FIELD["step"]
        )
        self.frames_per_chunk = SEGMENTATION_NUM_FRAMES
        self.register_buffer(
            "frame_offsets",
            torch.arange(self.frames_per_chunk, dtype=torch.int64).unsqueeze(0),
        )
        self.register_buffer(
            "ranks",
            torch.arange(SEGMENTATION_NUM_SPEAKERS, dtype=torch.int32).reshape(
                1, -1
            ),
        )
        self.register_buffer("i32_zero", torch.tensor(0, dtype=torch.int32))

    def forward(
        self,
        segmentations: torch.Tensor,
        assignments: torch.Tensor,
        centroid_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_chunks = torch._shape_as_tensor(segmentations)[0]
        num_chunks_float = num_chunks.to(torch.float32)

        num_clusters = torch._shape_as_tensor(centroid_weights)[1].to(
            torch.int32
        )
        cluster_ids = torch.arange(
            num_clusters, dtype=torch.int32, device=segmentations.device
        )
        membership = (
            assignments.unsqueeze(2) == cluster_ids.reshape(1, 1, -1)
        ).to(segmentations.dtype)
        clustered = torch.clamp(
            torch.matmul(segmentations, membership), max=1.0
        )
        active_count = torch.sum(segmentations, dim=2, keepdim=True)
        ones_col = torch.ones_like(active_count)

        combined = torch.cat([active_count, ones_col, clustered], dim=2)
        total_cols = torch._shape_as_tensor(combined)[2]

        chunk_indices = torch.arange(
            num_chunks_float, dtype=torch.float32, device=segmentations.device
        )
        frame_starts = torch.round(
            chunk_indices * self.chunk_step_in_frames
        ).to(torch.int64)
        frame_indices = (
            frame_starts.unsqueeze(1) + self.frame_offsets
        ).reshape(-1, 1)
        num_output_frames = (
            torch.round(
                (num_chunks_float - 1.0) * self.chunk_step_in_frames
                + self.chunk_duration_in_frames
            ).to(torch.int32)
            + 1
        ).to(torch.int64)

        zeros_acc = segmentations.new_zeros((num_output_frames, total_cols))
        accumulated = _ScatterNDAdd2D.apply(
            zeros_acc, frame_indices, combined.reshape(-1, total_cols)
        )
        speaker_counts = torch.round(
            accumulated[:, 0:1] / torch.clamp(accumulated[:, 1:2], min=1e-12)
        ).to(torch.int32)
        activations = F.pad(accumulated[:, 2:], (0, SEGMENTATION_NUM_SPEAKERS))

        num_output_speakers_f = torch._shape_as_tensor(activations)[1].to(
            activations.dtype
        )
        speaker_indices = torch.arange(
            num_output_speakers_f,
            dtype=activations.dtype,
            device=activations.device,
        )
        tie_break_scores = (
            activations * (num_output_speakers_f + 1.0) - speaker_indices
        )
        top_speakers = torch.topk(
            tie_break_scores, SEGMENTATION_NUM_SPEAKERS, dim=1
        ).indices
        selected = (self.ranks < speaker_counts).to(activations.dtype)
        zeros_out = torch.zeros_like(activations)
        regular = zeros_out.scatter(1, top_speakers, selected)
        exclusive = zeros_out.scatter(
            1,
            top_speakers[:, :1],
            (speaker_counts > self.i32_zero).to(activations.dtype),
        )
        return regular, exclusive


def _iter_all_graphs(graph: onnx.GraphProto):
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from _iter_all_graphs(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    yield from _iter_all_graphs(child)


def stamp_metadata(path: Path, metadata: dict[str, Any]) -> None:
    model = onnx.load(path)
    model.producer_name = "Standalone Community-1 ONNX exporter"
    model.doc_string = (
        "Device-resident stage of pyannote/speaker-diarization-community-1. "
        "Only AHC initialization, optional forced KMeans, and result formatting "
        "run on the host."
    )
    del model.metadata_props[:]
    entry = model.metadata_props.add()
    entry.key = "pyannote.community1"
    entry.value = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    onnx.checker.check_model(model)
    onnx.save(model, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_statistics(path: Path) -> dict[str, Any]:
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


def audit_exported_graph(
    path: Path,
    expected_inputs: dict[str, int],
    expected_outputs: dict[str, int] | None = None,
    forbidden_operators: set[str] | None = None,
) -> None:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    onnx.checker.check_model(onnx.shape_inference.infer_shapes(model))

    actual_inputs = {
        value.name: value.type.tensor_type.elem_type for value in model.graph.input
    }
    if actual_inputs != expected_inputs:
        raise RuntimeError(
            f"Unexpected inputs for {path.name}: {actual_inputs} != {expected_inputs}."
        )

    actual_outputs = {
        value.name: value.type.tensor_type.elem_type for value in model.graph.output
    }
    for name, expected_dtype in (expected_outputs or {}).items():
        actual_dtype = actual_outputs.get(name)
        if actual_dtype != expected_dtype:
            raise RuntimeError(
                f"Unexpected {name!r} dtype for {path.name}: "
                f"{actual_dtype} != {expected_dtype}."
            )

    all_nodes = [
        node for g in _iter_all_graphs(model.graph) for node in g.node
    ]
    custom_nodes = [
        f"{node.domain or 'ai.onnx'}::{node.op_type}"
        for node in all_nodes
        if node.domain not in ("", "ai.onnx")
    ]
    if custom_nodes:
        raise RuntimeError(f"Unexpected custom ONNX nodes: {custom_nodes}")

    forbidden = forbidden_operators or set()
    present = sorted(
        forbidden.intersection(node.op_type for node in all_nodes)
    )
    if present:
        raise RuntimeError(f"Eliminated ONNX operators reappeared: {present}")


def export_segmentation(
    checkpoint: Path,
    output_path: Path,
    opset: int,
    warmup_hops: int,
    waveform_hop: torch.Tensor,
    valid_samples: torch.Tensor,
) -> dict[str, Any]:
    print(f"\nLoading segmentation: {checkpoint}")
    seg_model = load_segmentation_model(checkpoint)
    wrapper = StreamingSegmentationPipelineONNX(
        seg_model,
        warmup_hops=warmup_hops,
    ).eval()
    scripted_wrapper = torch.jit.script(wrapper)
    seg_state_in = torch.zeros(1, wrapper.state_size, dtype=torch.float32)
    seg_state_in[0, 0] = float(warmup_hops)
    input_names = ["waveform_hop", "valid_samples", "seg_state_in"]
    output_names = [
        "window_valid",
        "window_index",
        "waveform_with_tail",
        "step_index",
        "segmentations",
        "embedding_masks",
        "active_speakers",
        "inactive_speakers",
        "seg_state_out",
    ]
    torch.onnx.export(
        scripted_wrapper,
        (waveform_hop, valid_samples, seg_state_in),
        output_path,
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=False,
    )
    audit_exported_graph(
        output_path,
        {
            "waveform_hop": IN_ONNX_DTYPE,
            "valid_samples": onnx.TensorProto.INT32,
            "seg_state_in": onnx.TensorProto.FLOAT,
        },
        expected_outputs={
            "window_valid": onnx.TensorProto.BOOL,
            "window_index": onnx.TensorProto.INT32,
            "waveform_with_tail": onnx.TensorProto.FLOAT,
            "step_index": onnx.TensorProto.INT32,
            "active_speakers": onnx.TensorProto.BOOL,
            "inactive_speakers": onnx.TensorProto.BOOL,
            "seg_state_out": onnx.TensorProto.FLOAT,
        },
    )

    metadata = {
        "component": "segmentation",
        "pipeline_stage": 1,
        "format_version": 5,
        "model_id": "pyannote/speaker-diarization-community-1",
        "streaming": True,
        "dynamic_audio_length": False,
        "output_names": output_names,
        "sample_rate": SAMPLE_RATE,
        "chunk_duration": SEGMENTATION_WINDOW_DURATION,
        "training_chunk_duration": SEGMENTATION_DURATION,
        "chunk_step": SEGMENTATION_STEP,
        "hop_duration": SEGMENTATION_STEP,
        "hop_samples": STREAM_HOP_SAMPLES,
        "window_hops": STREAM_WINDOW_HOPS,
        "warmup_hops": warmup_hops,
        "max_stream_steps": MAX_STREAM_STEPS,
        "counter_exhausted_window_index": -1,
        "state_size": wrapper.state_size,
        "num_samples": SEGMENTATION_NUM_SAMPLES,
        "num_frames": SEGMENTATION_NUM_FRAMES,
        "num_powerset_classes": SEGMENTATION_NUM_POWERSET_CLASSES,
        "num_local_speakers": SEGMENTATION_NUM_SPEAKERS,
        "lstm_num_layers": wrapper.lstm_num_layers,
        "powerset_mapping": POWERSET_MAPPING,
        "receptive_field": SEGMENTATION_RECEPTIVE_FIELD,
        "input_dtype": IN_METADATA_DTYPE,
        "logical_integer_dtype": "int32",
    }
    metadata["graph"] = graph_statistics(output_path)
    stamp_metadata(output_path, metadata)
    print(f"Exported {output_path.name}")
    return metadata


def export_embedding(
    checkpoint: Path,
    output_path: Path,
    opset: int,
    waveform_with_tail: torch.Tensor,
    valid_samples: torch.Tensor,
    step_index: torch.Tensor,
    masks: torch.Tensor,
    active: torch.Tensor,
) -> dict[str, Any]:
    print(f"\nLoading embedding: {checkpoint}")
    model = load_embedding_model(checkpoint)
    wrapper = StreamingEmbeddingPipelineONNX(
        prepare_embedding_model_for_export(model),
        download_path / "plda",
    ).eval()
    emb_state_in = torch.zeros(1, wrapper.state_size, dtype=torch.float32)

    input_names = [
        "waveform_with_tail",
        "valid_samples",
        "step_index",
        "embedding_masks",
        "active_speakers",
        "emb_state_in",
    ]
    output_names = [
        "embeddings",
        "train_embeddings",
        "train_features",
        "normalized_train_embeddings",
        "emb_state_out",
    ]
    dynamic_axes = {
        "train_embeddings": {0: "num_training_embeddings"},
        "train_features": {0: "num_training_embeddings"},
        "normalized_train_embeddings": {0: "num_training_embeddings"},
    }
    torch.onnx.export(
        wrapper,
        (
            waveform_with_tail,
            valid_samples,
            step_index,
            masks,
            active,
            emb_state_in,
        ),
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=False,
    )
    audit_exported_graph(
        output_path,
        {
            "waveform_with_tail": onnx.TensorProto.FLOAT,
            "valid_samples": onnx.TensorProto.INT32,
            "step_index": onnx.TensorProto.INT32,
            "embedding_masks": onnx.TensorProto.FLOAT,
            "active_speakers": onnx.TensorProto.BOOL,
            "emb_state_in": onnx.TensorProto.FLOAT,
        },
        expected_outputs={"emb_state_out": onnx.TensorProto.FLOAT},
        forbidden_operators={
            "BatchNormalization",
            "Resize",
            "Loop",
            "SequenceConstruct",
        },
    )
    exported_model = onnx.load(output_path, load_external_data=False)
    all_initializers = [
        init
        for g in _iter_all_graphs(exported_model.graph)
        for init in g.initializer
    ]
    for suffix in ("mask_indices_even", "mask_indices_odd"):
        matches = [
            value
            for value in all_initializers
            if value.name.endswith(suffix)
        ]
        if (
            len(matches) != 1
            or matches[0].data_type != onnx.TensorProto.INT32
            or list(matches[0].dims) != [EMBEDDING_FEATURE_NUM_FRAMES]
        ):
            raise RuntimeError(
                f"Expected one int32[{EMBEDDING_FEATURE_NUM_FRAMES}] "
                f"{suffix!r} initializer."
            )

    metadata = {
        "component": "embedding",
        "pipeline_stage": 2,
        "format_version": 5,
        "model_id": "pyannote/speaker-diarization-community-1",
        "streaming": True,
        "dynamic_chunk_count": False,
        "output_names": output_names,
        "sample_rate": SAMPLE_RATE,
        "training_chunk_duration": SEGMENTATION_DURATION,
        "hop_samples": STREAM_HOP_SAMPLES,
        "audio_tail_samples": FBANK_AUDIO_TAIL_SAMPLES,
        "warmup_hops": wrapper.warmup_hops,
        "flush_hops": wrapper.flush_hops,
        "lookahead_fbank": wrapper.lookahead_fbank,
        "resnet_stride": wrapper.resnet_stride,
        "enc_ring_state_frames": wrapper.enc_ring_state_frames,
        "state_size": wrapper.state_size,
        "num_samples": SEGMENTATION_NUM_SAMPLES,
        "mask_num_frames": SEGMENTATION_NUM_FRAMES,
        "fbank_num_frames": FBANK_NUM_FRAMES,
        "hop_fbank_frames": HOP_FBANK_FRAMES,
        "fbank_num_mels": FBANK_NUM_MELS,
        "num_local_speakers": SEGMENTATION_NUM_SPEAKERS,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "min_num_samples": EMBEDDING_MIN_NUM_SAMPLES,
        "input_dtype": IN_METADATA_DTYPE,
        "plda_dimension": int(wrapper.plda.psi.shape[0]),
        "plda_psi": wrapper.plda.psi.tolist(),
    }
    metadata["graph"] = graph_statistics(output_path)
    stamp_metadata(output_path, metadata)
    print(f"Exported {output_path.name}")
    return metadata


def export_vbx(
    output_path: Path,
    opset: int,
    phi: np.ndarray,
    train_features: torch.Tensor,
    initial_clusters: torch.Tensor,
    initial_cluster_ids: torch.Tensor,
) -> dict[str, Any]:
    print("\nExporting device-side VBx clustering")
    wrapper = VBxClusteringONNX(phi).eval()
    output_names = ["centroid_weights", "speaker_priors"]
    dynamic_axes = {
        "train_features": {0: "num_training_embeddings"},
        "initial_clusters": {0: "num_training_embeddings"},
        "initial_cluster_ids": {0: "num_initial_clusters"},
        "centroid_weights": {
            0: "num_training_embeddings",
            1: "num_active_clusters",
        },
        "speaker_priors": {0: "num_initial_clusters"},
    }
    torch.onnx.export(
        wrapper,
        (train_features, initial_clusters, initial_cluster_ids),
        output_path,
        input_names=[
            "train_features",
            "initial_clusters",
            "initial_cluster_ids",
        ],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=False,
    )
    audit_exported_graph(
        output_path,
        {
            "train_features": onnx.TensorProto.FLOAT,
            "initial_clusters": onnx.TensorProto.INT32,
            "initial_cluster_ids": onnx.TensorProto.INT32,
        },
    )
    metadata = {
        "component": "vbx",
        "pipeline_stage": 3,
        "format_version": 5,
        "model_id": "pyannote/speaker-diarization-community-1",
        "dynamic_training_count": True,
        "dynamic_cluster_count": True,
        "output_names": output_names,
        "plda_dimension": int(phi.shape[0]),
        "fa": wrapper.fa,
        "fb": wrapper.fb,
        "ahc_threshold": AHC_THRESHOLD,
        "max_iterations": wrapper.max_iterations,
        "prior_threshold": 1e-7,
        "logical_integer_dtype": "int32",
    }
    metadata["graph"] = graph_statistics(output_path)
    stamp_metadata(output_path, metadata)
    print(f"Exported {output_path.name}")
    return metadata


def export_clustering(
    output_path: Path,
    opset: int,
    embeddings: torch.Tensor,
    train_embeddings: torch.Tensor,
    inactive: torch.Tensor,
    centroid_weights: torch.Tensor,
    constrained: torch.Tensor,
) -> dict[str, Any]:
    print("\nExporting device-side clustering finalization")
    wrapper = ClusteringFinalizeONNX().eval()
    output_names = ["assignments", "centroids"]
    dynamic_axes = {
        "embeddings": {0: "num_chunks"},
        "train_embeddings": {0: "num_training_embeddings"},
        "inactive_speakers": {0: "num_chunks"},
        "centroid_weights": {
            0: "num_training_embeddings",
            1: "num_clusters",
        },
        "assignments": {0: "num_chunks"},
        "centroids": {0: "num_clusters"},
    }
    torch.onnx.export(
        wrapper,
        (
            embeddings,
            train_embeddings,
            inactive,
            centroid_weights,
            constrained,
        ),
        output_path,
        input_names=[
            "embeddings",
            "train_embeddings",
            "inactive_speakers",
            "centroid_weights",
            "constrained",
        ],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=False,
    )
    audit_exported_graph(
        output_path,
        {
            "embeddings": onnx.TensorProto.FLOAT,
            "train_embeddings": onnx.TensorProto.FLOAT,
            "inactive_speakers": onnx.TensorProto.BOOL,
            "centroid_weights": onnx.TensorProto.FLOAT,
            "constrained": onnx.TensorProto.BOOL,
        },
        expected_outputs={"assignments": onnx.TensorProto.INT32},
    )
    metadata = {
        "component": "clustering",
        "pipeline_stage": 4,
        "format_version": 5,
        "model_id": "pyannote/speaker-diarization-community-1",
        "dynamic_chunk_count": True,
        "dynamic_training_count": True,
        "dynamic_cluster_count": True,
        "output_names": output_names,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "num_local_speakers": SEGMENTATION_NUM_SPEAKERS,
        "logical_integer_dtype": "int32",
    }
    metadata["graph"] = graph_statistics(output_path)
    stamp_metadata(output_path, metadata)
    print(f"Exported {output_path.name}")
    return metadata


def export_reconstruction(
    output_path: Path,
    opset: int,
    segmentations: torch.Tensor,
    assignments: torch.Tensor,
    centroid_weights: torch.Tensor,
) -> dict[str, Any]:
    print("\nExporting device-side diarization reconstruction")
    wrapper = ReconstructionPipelineONNX().eval()
    output_names = ["regular_diarization", "exclusive_diarization"]
    dynamic_axes = {
        "segmentations": {0: "num_chunks"},
        "assignments": {0: "num_chunks"},
        "centroid_weights": {
            0: "num_training_embeddings",
            1: "num_clusters",
        },
        "regular_diarization": {
            0: "num_diarization_frames",
            1: "num_output_speakers",
        },
        "exclusive_diarization": {
            0: "num_diarization_frames",
            1: "num_output_speakers",
        },
    }
    torch.onnx.export(
        wrapper,
        (segmentations, assignments, centroid_weights),
        output_path,
        input_names=[
            "segmentations",
            "assignments",
            "centroid_weights",
        ],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        export_params=True,
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=False,
    )
    audit_exported_graph(
        output_path,
        {
            "segmentations": onnx.TensorProto.FLOAT,
            "assignments": onnx.TensorProto.INT32,
            "centroid_weights": onnx.TensorProto.FLOAT,
        },
    )
    metadata = {
        "component": "reconstruction",
        "pipeline_stage": 5,
        "format_version": 5,
        "model_id": "pyannote/speaker-diarization-community-1",
        "dynamic_chunk_count": True,
        "dynamic_speaker_count": True,
        "output_names": output_names,
        "chunk_duration": SEGMENTATION_WINDOW_DURATION,
        "chunk_step": SEGMENTATION_STEP,
        "num_frames": SEGMENTATION_NUM_FRAMES,
        "num_local_speakers": SEGMENTATION_NUM_SPEAKERS,
        "receptive_field": SEGMENTATION_RECEPTIVE_FIELD,
        "logical_integer_dtype": "int32",
    }
    metadata["graph"] = graph_statistics(output_path)
    stamp_metadata(output_path, metadata)
    print(f"Exported {output_path.name}")
    return metadata


def main(skip_demo: bool = False) -> None:
    export_folder.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(9527)
    waveform_hop = torch.ones(
        1, 1, STREAM_HOP_SAMPLES, dtype=IN_TORCH_DTYPE
    )
    valid_samples = torch.tensor([STREAM_HOP_SAMPLES], dtype=torch.int32)
    waveform_with_tail = torch.ones(
        1,
        1,
        FBANK_AUDIO_TAIL_SAMPLES + STREAM_HOP_SAMPLES,
        dtype=torch.float32,
    )
    step_index = torch.tensor([2], dtype=torch.int32)
    masks = (
        torch.rand(1, SEGMENTATION_NUM_SPEAKERS, SEGMENTATION_NUM_FRAMES)
        > 0.35
    ).float()
    active = (torch.arange(SEGMENTATION_NUM_SPEAKERS) % 2 == 0).unsqueeze(0)
    observations = 2 * SEGMENTATION_NUM_SPEAKERS + 1
    train_embeddings = torch.randn(observations, EMBEDDING_DIMENSION)
    train_features = torch.randn(observations, PLDA_DIMENSION)
    initial_clusters = torch.arange(observations, dtype=torch.int32) % SEGMENTATION_NUM_SPEAKERS
    initial_cluster_ids = torch.arange(SEGMENTATION_NUM_SPEAKERS, dtype=torch.int32)
    clustering_embeddings = torch.randn(
        2, SEGMENTATION_NUM_SPEAKERS, EMBEDDING_DIMENSION
    )
    inactive = torch.rand(2, SEGMENTATION_NUM_SPEAKERS) > 0.7
    centroid_weights = torch.rand(observations, SEGMENTATION_NUM_SPEAKERS)
    constrained = torch.tensor([True], dtype=torch.bool)
    segmentations = (
        torch.rand(2, SEGMENTATION_NUM_FRAMES, SEGMENTATION_NUM_SPEAKERS)
        > 0.5
    ).float()
    assignments = torch.arange(SEGMENTATION_NUM_SPEAKERS, dtype=torch.int32).repeat(2, 1)

    with torch.inference_mode():
        embedding_metadata = export_embedding(
            find_embedding_checkpoint(download_path),
            onnx_model_embedding,
            OPSET,
            waveform_with_tail,
            valid_samples,
            step_index,
            masks,
            active,
        )
        export_segmentation(
            model_path_segmentation,
            onnx_model_segmentation,
            OPSET,
            int(embedding_metadata["warmup_hops"]),
            waveform_hop,
            valid_samples,
        )
        print("\nExporting device-side centroid-linkage AHC initial clustering")
        export_ahc_initial_clustering(
            onnx_model_ahc,
            opset=OPSET,
            embedding_dimension=EMBEDDING_DIMENSION,
            ahc_threshold=AHC_THRESHOLD,
        )
        print(f"Exported {onnx_model_ahc.name}")
        plda = PLDAProjectionONNX(download_path / "plda")
        export_vbx(
            onnx_model_vbx,
            OPSET,
            plda.psi,
            train_features,
            initial_clusters,
            initial_cluster_ids,
        )
        export_clustering(
            onnx_model_clustering,
            OPSET,
            clustering_embeddings,
            train_embeddings,
            inactive,
            centroid_weights,
            constrained,
        )
        export_reconstruction(
            onnx_model_reconstruction,
            OPSET,
            segmentations,
            assignments,
            centroid_weights,
        )

    print("\nMerging the device stages (frontend, AHC, backend)")
    merged_models = build_merged_models(export_folder)
    removed_constituents = remove_split_models(export_folder)
    host_stages = (
        ["optional_forced_kmeans"]
        if "ahc" in merged_models
        else ["ahc_initialization", "optional_forced_kmeans"]
    )

    manifest = {
        "format_version": 5,
        "model_id": "pyannote/speaker-diarization-community-1",
        "opset": OPSET,
        "device_pipeline": True,
        "merged_pipeline": True,
        "streaming_frontend": True,
        "onnx_stage_count": len(merged_models),
        "host_stages": host_stages,
        "input_dtype": IN_METADATA_DTYPE,
        "logical_integer_dtype": "int32",
        "models": {
            component: {
                "file": details["path"].name,
                "sha256": sha256(details["path"]),
                **details["metadata"],
            }
            for component, details in merged_models.items()
        },
    }
    if removed_constituents:
        manifest["absorbed_constituents"] = removed_constituents
    metadata_path = community1_metadata_path(export_folder)
    export_community1_metadata_carrier(
        metadata_path,
        manifest,
        producer="Export_Pyannote_Community1.py",
    )
    (export_folder / "community1_onnx.json").unlink(missing_ok=True)
    print(f"\nExport complete: {export_folder}")
    print(f"Metadata: {metadata_path}")
    for component, details in merged_models.items():
        print(f"{component.title()}: {details['path']}")
    if removed_constituents:
        print(f"Removed absorbed constituents: {removed_constituents}")

    if not skip_demo:
        inference_script = script_dir / "Inference_Pyannote_Community1_ONNX.py"
        print(
            f"\nStarting inference demo with {inference_script.name} using: "
            f"{export_folder.resolve()}"
        )
        subprocess.run(
            [sys.executable, str(inference_script), str(export_folder.resolve())],
            cwd=script_dir,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-demo", action="store_true")
    main(skip_demo=parser.parse_args().skip_demo)

