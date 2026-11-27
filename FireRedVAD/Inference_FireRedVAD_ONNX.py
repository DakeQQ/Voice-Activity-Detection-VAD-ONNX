import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
import onnx
import onnxruntime
from datetime import timedelta
from pydub import AudioSegment

for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "vad_onnx_metadata.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
from vad_onnx_metadata import (
    MetadataReader,
    REQUIRED_VAD_METADATA_KEYS,
    read_source_metadata,
    validate_vad_metadata,
)
from Example_Audio import model_audio_path


# ─── Model Paths & Default Settings ───────────────────────────────────────────
_TASK_TO_MODEL_KEY = {
    'voice_activity_detection': 'vad',
    'audio_event_detection': 'aed',
    'streaming_voice_activity_detection': 'stream_vad',
    'lookahead_streaming_voice_activity_detection': 'lookahead_stream_vad',
}

DEFAULT_MODEL_DIR               = Path(__file__).resolve().parent / "FireRedVAD_Optimized"
test_vad_audio                  = model_audio_path("firered_vad")                             # The VAD test audio path.
test_aed_audio                  = model_audio_path("firered_aed")                             # The AED test audio path.
test_stream_vad_audio           = model_audio_path("firered_stream_vad")                      # The Stream-VAD test audio path.
test_lookahead_stream_vad_audio = model_audio_path("firered_vad")                             # The Lookahead-Stream-VAD test audio path.
save_timestamps_second          = "./timestamps_second.txt"                                   # The saved path.
save_timestamps_indices         = "./timestamps_indices.txt"                                  # The saved path.


# ─── Inference Settings ───────────────────────────────────────────────────────
RUN_VAD = True                          # Run the VAD model inference.
RUN_AED = True                          # Run the AED model inference.
RUN_STREAM_VAD = True                   # Run the Stream-VAD model inference.
RUN_LOOKAHEAD_STREAM_VAD = True         # Run the new Lookahead-Stream-VAD model inference.
RUN_LOOKAHEAD_PYTORCH_PARITY = False    # Set via --pytorch-parity; needs torch and the FireRedVAD checkpoint used by Export_FireRedVAD.py.


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Run FireRedVAD inference with exported ONNX models.'
    )
    parser.add_argument(
        'model_path',
        nargs='?',
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=(
            'Directory containing FireRedVAD.onnx, FireRedAED.onnx, '
            'FireRedStreamVAD.onnx, and/or FireRedLookaheadStreamVAD.onnx, '
            'or a direct path to a single FireRed .onnx model file.'
        ),
    )
    parser.add_argument(
        '--pytorch-parity',
        action='store_true',
        help='Verify Lookahead-Stream-VAD outputs against the PyTorch FireRedVAD reference.',
    )
    return parser.parse_args(argv)


def resolve_cli_targets(
    model_path,
    *,
    run_vad=RUN_VAD,
    run_aed=RUN_AED,
    run_stream_vad=RUN_STREAM_VAD,
    run_lookahead_stream_vad=RUN_LOOKAHEAD_STREAM_VAD,
    pytorch_parity=False,
):
    cli_target = Path(model_path).expanduser().resolve()
    onnx_model_dir = cli_target.parent if cli_target.is_file() else cli_target
    model_paths = {
        'vad': str(onnx_model_dir / "FireRedVAD.onnx"),
        'aed': str(onnx_model_dir / "FireRedAED.onnx"),
        'stream_vad': str(onnx_model_dir / "FireRedStreamVAD.onnx"),
        'lookahead_stream_vad': str(onnx_model_dir / "FireRedLookaheadStreamVAD.onnx"),
    }
    if cli_target.is_file():
        single_meta = read_source_metadata(cli_target)
        single_task = single_meta.get('task')
        single_key = _TASK_TO_MODEL_KEY.get(single_task)
        if single_key is None:
            raise ValueError(
                f"Unsupported or missing FireRed metadata task {single_task!r} in {cli_target}."
            )
        if pytorch_parity and single_key != 'lookahead_stream_vad':
            raise ValueError(
                f"--pytorch-parity requires a lookahead_streaming_voice_activity_detection "
                f"model, got task {single_task!r} in {cli_target}."
            )
        enabled = {key: (key == single_key) for key in model_paths}
        model_paths[single_key] = str(cli_target)
    elif cli_target.is_dir():
        available = {key: Path(path).is_file() for key, path in model_paths.items()}
        requested = {
            'vad': bool(run_vad),
            'aed': bool(run_aed),
            'stream_vad': bool(run_stream_vad),
            'lookahead_stream_vad': bool(run_lookahead_stream_vad),
        }
        enabled = {key: requested[key] and available[key] for key in model_paths}
        if pytorch_parity and not available['lookahead_stream_vad']:
            raise FileNotFoundError(
                f"--pytorch-parity requires FireRedLookaheadStreamVAD.onnx in {cli_target}."
            )
        if not any(enabled.values()) and not pytorch_parity:
            raise FileNotFoundError(
                f"No enabled FireRed ONNX models were found in {cli_target}."
            )
    else:
        raise FileNotFoundError(f"Model path was not found: {cli_target}")
    return model_paths, enabled


NORMALIZE_AUDIO = False                 # True applies RMS normalization before inference.
NORMALIZE_TARGET_RMS = 4096.0           # Target PCM16 RMS; used only when normalization is enabled.
MAX_DYNAMIC_AUDIO_SECONDS = 3600        # Maximum window size for a dynamic-length offline model.
STREAM_CHUNK_MS = 200                   # Audio processed per legacy Stream-VAD call, in milliseconds.
LOOKAHEAD_STREAM_CHUNK_MS = 200         # Audio processed per Lookahead-Stream-VAD call, in milliseconds.
STREAM_PAD_START_FRAME = 5              # History frames used to warm up streaming decisions.
EVENT_THRESHOLDS = {
    'speech': 0.4,                       # Minimum probability for a speech event.
    'singing': 0.5,                      # Minimum probability for a singing event.
    'music': 0.5,                        # Minimum probability for a music event.
}
COMMON_POSTPROCESS_CONFIG = {
    'SMOOTH_WINDOW_SIZE': 5,             # Frames averaged before thresholding.
    'MAX_SPEECH_FRAME': 2000,            # Split speech segments longer than this many frames.
    'MIN_SILENCE_FRAME': 20,             # Silence frames required to close a segment.
    'EXTEND_SPEECH_FRAME': 0,            # Segment padding in frames per side; 0 disables it.
}
POSTPROCESS_CONFIGS = {
    'vad': {
        **COMMON_POSTPROCESS_CONFIG,
        'SPEAKING_SCORE': 0.4,            # Minimum smoothed score classified as speech.
        'MIN_SPEECH_FRAME': 20,           # Drop shorter speech segments.
        'MERGE_SILENCE_FRAME': 5,         # Merge across shorter silence gaps.
    },
    'aed': {
        **COMMON_POSTPROCESS_CONFIG,
        'SPEAKING_SCORE': 0.4,            # Minimum smoothed event score.
        'MIN_SPEECH_FRAME': 20,           # Drop shorter event segments.
        'MERGE_SILENCE_FRAME': 5,         # Merge across shorter inactive gaps.
    },
    'stream_vad': {
        **COMMON_POSTPROCESS_CONFIG,
        'SPEAKING_SCORE': 0.4,            # Minimum smoothed score classified as speech.
        'MIN_SPEECH_FRAME': 8,            # Drop shorter streaming speech segments.
        'MERGE_SILENCE_FRAME': 0,         # Silence-gap merging; 0 disables it.
    },
}
ORT_ACCELERATE_PROVIDERS = []           # e.g. ['CUDAExecutionProvider', 'TensorrtExecutionProvider', 'CoreMLExecutionProvider', 'DmlExecutionProvider', 'OpenVINOExecutionProvider', 'MIGraphXExecutionProvider']
MAX_THREADS = 1                         # Real-time 1-thread DSP policy (SessionPolicy::FIRERED); set 0 for ORT default.
CPU_DISABLE_NCHWC = True                # SessionPolicy::FIRERED disables only NchwcTransformer so NhwcFusedConv stays active.
CPU_DISABLE_MATMUL_ADD_FUSION = False
CPU_EXTRA_DISABLED_OPTIMIZERS = []
DEVICE_ID = 0                           # Accelerator device index for the selected provider.

def _provider_name(provider):
    return provider[0] if isinstance(provider, (tuple, list)) else str(provider)


_PROVIDER_NAMES = tuple(_provider_name(p) for p in ORT_ACCELERATE_PROVIDERS)

if any(provider in _PROVIDER_NAMES for provider in (
        'CUDAExecutionProvider', 'TensorrtExecutionProvider')):
    onnxruntime.preload_dlls(cuda=False, cudnn=True, directory="")

if any(provider in _PROVIDER_NAMES for provider in (
        'CUDAExecutionProvider', 'TensorrtExecutionProvider')):
    ORT_BUFFER_DEVICE = 'cuda'
elif 'DmlExecutionProvider' in _PROVIDER_NAMES:
    ORT_BUFFER_DEVICE = 'dml'
else:
    ORT_BUFFER_DEVICE = 'cpu'


# ═══════════════════════════════════════════════════════════════════════════════
# ONNX Runtime Inference Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def numpy_dtype_from_onnx_type(type_name):
    tensor_dtypes = {
        'tensor(bool)': np.bool_,
        'tensor(float16)': np.float16,
        'tensor(float)': np.float32,
        'tensor(int16)': np.int16,
        'tensor(int32)': np.int32,
        'tensor(int64)': np.int64,
    }
    try:
        return tensor_dtypes[type_name]
    except KeyError as error:
        raise TypeError(f'Unsupported ONNX tensor type: {type_name}') from error


def ort_zeros(shape, dtype):
    return onnxruntime.OrtValue.ortvalue_from_numpy(
        np.zeros(shape, dtype=dtype),
        ORT_BUFFER_DEVICE,
        DEVICE_ID,
    )


def alloc_io_buffer(shape, dtype):
    """Allocate a zero-copy host-aliased CPU OrtValue or device OrtValue."""
    if ORT_BUFFER_DEVICE == 'cpu':
        host = np.zeros(shape, dtype=dtype)
        ort_val = onnxruntime.OrtValue.ortvalue_from_numpy(host)
        if ort_val.data_ptr() != host.ctypes.data:
            raise RuntimeError("CPU OrtValue failed zero-copy pointer aliasing.")
        return ort_val, host
    return ort_zeros(shape, dtype), None


def update_ortvalue(ort_value, array):
    array = np.ascontiguousarray(array)
    if hasattr(ort_value, 'update_inplace'):
        ort_value.update_inplace(array)
    else:
        np.copyto(ort_value.numpy(), array)


def run_iobinding(session, binding):
    session.run_with_iobinding(binding, run_options=run_options)


def resolve_tensor_shape(node_arg, dynamic_extents=None):
    dynamic_extents = dynamic_extents or {}
    rank = len(node_arg.shape)
    normalized_extents = {
        axis if axis >= 0 else rank + axis: int(extent)
        for axis, extent in dynamic_extents.items()
    }
    dynamic_axes = {
        axis
        for axis, dimension in enumerate(node_arg.shape)
        if not isinstance(dimension, int)
    }
    if dynamic_axes != set(normalized_extents):
        raise ValueError(
            f'Tensor {node_arg.name!r} has dynamic axes {sorted(dynamic_axes)} '
            f'in shape {node_arg.shape}, but extents were supplied for '
            f'{sorted(normalized_extents)}.'
        )
    return tuple(
        dimension if isinstance(dimension, int) else normalized_extents[axis]
        for axis, dimension in enumerate(node_arg.shape)
    )


def normalise_audio(audio: np.ndarray, input_dtype, target_rms) -> np.ndarray:
    if input_dtype == np.int16 and not NORMALIZE_AUDIO:
        return audio

    prepared = audio.astype(np.float32)
    if NORMALIZE_AUDIO:
        rms = np.sqrt(np.mean(prepared * prepared, dtype=np.float32), dtype=np.float32)
        if rms > 0.0:
            prepared *= target_rms / (rms + 1e-7)
        np.clip(prepared, -32768.0, 32767.0, out=prepared)

    if input_dtype == np.int16:
        return prepared.astype(np.int16)

    prepared *= np.float32(1.0 / 32768.0)
    return prepared.astype(input_dtype, copy=False)


def valid_frame_count(num_samples, input_sample_rate, model_sample_rate,
                      window_length, hop_length):
    """Return the number of valid frames for snip_edges=True fbank extraction."""
    resampled_samples = int(num_samples * model_sample_rate / input_sample_rate)
    if resampled_samples < window_length:
        return 0
    return 1 + (resampled_samples - window_length) // hop_length


# ═══════════════════════════════════════════════════════════════════════════════
# VAD Post-processing (Optimized: pre-allocated numpy, fused ops, C++ portable)
# ═══════════════════════════════════════════════════════════════════════════════

_VAD_SILENCE = 0
_VAD_POSSIBLE_SPEECH = 1
_VAD_SPEECH = 2
_VAD_POSSIBLE_SILENCE = 3


def _smooth_probs_f32(window_buf, prefix_len, n, ws, inv_ws):
    """Exact float32 causal moving average over window_buf[0 : prefix_len + n].

    Produces identical float32 outputs for offline and chunked online execution
    with zero cumulative-sum drift over arbitrarily long streams.
    """
    if ws <= 1 or n == 0:
        return window_buf[prefix_len:prefix_len + n]

    smoothed = np.empty(n, dtype=np.float32)
    # Warmup frames where fewer than ws total frames exist (global index < ws - 1).
    warmup_count = max(0, min(n, ws - 1 - prefix_len))
    if warmup_count > 0:
        running = np.float32(0.0)
        for k in range(prefix_len):
            running = np.float32(running + window_buf[k])
        for i in range(warmup_count):
            running = np.float32(running + window_buf[prefix_len + i])
            smoothed[i] = np.float32(running / np.float32(prefix_len + i + 1))

    steady_count = n - warmup_count
    if steady_count > 0:
        # First steady frame starts at window_buf index (prefix_len + warmup_count - (ws - 1)).
        base = prefix_len + warmup_count - (ws - 1)
        if ws <= 16:
            acc = window_buf[base:base + steady_count].copy()
            for k in range(1, ws):
                acc += window_buf[base + k:base + k + steady_count]
            acc *= inv_ws
            smoothed[warmup_count:] = acc
        else:
            csum = np.empty(steady_count + ws, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(window_buf[base:base + steady_count + ws - 1], dtype=np.float64, out=csum[1:])
            smoothed[warmup_count:] = ((csum[ws:] - csum[:steady_count]) * float(inv_ws)).astype(np.float32)
    return smoothed


class VadPostprocessor:
    __slots__ = ('smooth_window_size', 'prob_threshold', 'min_speech_frame',
                 'max_speech_frame', 'min_silence_frame', 'merge_silence_frame',
                 'extend_speech_frame', 'frame_shift', 'frame_length',
                 '_inv_ws', '_half_max')

    def __init__(self, smooth_window_size, prob_threshold, min_speech_frame,
                 max_speech_frame, min_silence_frame, merge_silence_frame,
                 extend_speech_frame, frame_shift, frame_length):
        self.smooth_window_size = max(1, smooth_window_size)
        self.prob_threshold = np.float32(prob_threshold)
        self.min_speech_frame = min_speech_frame
        self.max_speech_frame = max_speech_frame
        self.min_silence_frame = min_silence_frame
        self.merge_silence_frame = merge_silence_frame
        self.extend_speech_frame = extend_speech_frame
        self.frame_shift = np.float32(frame_shift)
        self.frame_length = np.float32(frame_length)
        self._inv_ws = np.float32(1.0 / self.smooth_window_size)
        self._half_max = max_speech_frame >> 1

    def process(self, raw_probs):
        """Process raw probabilities into binary speech decisions (numpy int8 array)."""
        if isinstance(raw_probs, np.ndarray):
            n = raw_probs.shape[0]
            if n == 0:
                return np.empty(0, dtype=np.int8)
            probs = raw_probs.astype(np.float32, copy=False)
        else:
            n = len(raw_probs)
            if n == 0:
                return np.empty(0, dtype=np.int8)
            probs = np.asarray(raw_probs, dtype=np.float32)

        decisions = self._smooth_threshold_state_machine(probs, n)
        self._fix_starts_inplace(decisions, n)

        if self.merge_silence_frame > 0:
            self._merge_silence_inplace(decisions, n)

        if self.extend_speech_frame > 0:
            self._extend_inplace(decisions, n)

        self._split_long_inplace(decisions, probs, n)

        return decisions

    def decision_to_segment(self, decisions, wav_dur=None):
        """Extract (start_sec, end_sec) segments from binary decision array."""
        if isinstance(decisions, np.ndarray):
            dec = decisions
            n = dec.shape[0]
        else:
            dec = np.asarray(decisions, dtype=np.int8)
            n = dec.shape[0]
        if n == 0:
            return []

        padded = np.empty(n + 2, dtype=np.int8)
        padded[0] = 0
        padded[n + 1] = 0
        padded[1:n + 1] = dec
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1).astype(np.float32)
        ends = np.flatnonzero(diff == -1).astype(np.float32)

        num_segs = starts.shape[0]
        if num_segs == 0:
            return []

        segments = np.empty((num_segs, 2), dtype=np.float32)
        segments[:, 0] = starts * self.frame_shift
        segments[:, 1] = ends * self.frame_shift

        if dec[n - 1] != 0:
            end_time = np.float32(n) * self.frame_shift + self.frame_length
            if wav_dur is not None:
                wav_dur_f32 = np.float32(wav_dur)
                if wav_dur_f32 < end_time:
                    end_time = wav_dur_f32
            segments[-1, 1] = end_time

        return [(round(s, 3), round(e, 3)) for s, e in segments.tolist()]

    def _smooth_threshold_state_machine(self, probs, n):
        """Fused: vectorized moving average -> threshold -> state machine -> int8 array."""
        ws = self.smooth_window_size
        threshold = self.prob_threshold
        min_sp = self.min_speech_frame
        min_si = self.min_silence_frame

        smoothed = _smooth_probs_f32(probs, 0, n, ws, self._inv_ws)
        is_speech_arr = smoothed >= threshold

        if min_sp <= 0 and min_si <= 0:
            return is_speech_arr.astype(np.int8)

        decisions = np.zeros(n, dtype=np.int8)
        if not np.any(is_speech_arr):
            return decisions

        is_speech_list = is_speech_arr.tolist()
        state = _VAD_SILENCE
        speech_start = 0
        silence_start = 0
        for t, is_speech in enumerate(is_speech_list):
            if state == _VAD_SILENCE:
                if is_speech:
                    state = _VAD_POSSIBLE_SPEECH
                    speech_start = t
            elif state == _VAD_POSSIBLE_SPEECH:
                if is_speech:
                    if t - speech_start >= min_sp:
                        state = _VAD_SPEECH
                        decisions[speech_start:t + 1] = 1
                else:
                    state = _VAD_SILENCE
            elif state == _VAD_SPEECH:
                if not is_speech:
                    state = _VAD_POSSIBLE_SILENCE
                    silence_start = t
                decisions[t] = 1
            else:  # _VAD_POSSIBLE_SILENCE
                if not is_speech:
                    if t - silence_start >= min_si:
                        state = _VAD_SILENCE
                    else:
                        decisions[t] = 1
                else:
                    state = _VAD_SPEECH
                    decisions[t] = 1

        return decisions

    def _fix_starts_inplace(self, decisions, n):
        """Expand each rising edge leftward by smooth_window_size (in-place)."""
        ws = self.smooth_window_size
        if ws <= 1 or n <= 1:
            return
        rising = np.flatnonzero((decisions[1:] == 1) & (decisions[:-1] == 0)) + 1
        for t in rising.tolist():
            start = t - ws if t >= ws else 0
            decisions[start:t] = 1

    def _merge_silence_inplace(self, decisions, n):
        """Fill silence gaps shorter than merge_silence_frame (in-place)."""
        if n <= 2:
            return
        merge_thr = self.merge_silence_frame
        falling = np.flatnonzero((decisions[:-1] == 1) & (decisions[1:] == 0)) + 1
        if falling.size == 0:
            return
        rising = np.flatnonzero((decisions[:-1] == 0) & (decisions[1:] == 1)) + 1
        if rising.size == 0:
            return
        # Pair each falling edge with the first rising edge after it.
        if rising[0] < falling[0]:
            rising = rising[1:]
        pairs = min(falling.size, rising.size)
        for idx in range(pairs):
            gap_start = int(falling[idx])
            gap_end = int(rising[idx])
            if gap_end - gap_start < merge_thr:
                decisions[gap_start:gap_end] = 1

    def _extend_inplace(self, decisions, n):
        """Morphological dilation using vectorized edge detection (in-place)."""
        ext = self.extend_speech_frame
        if ext <= 0 or n == 0:
            return
        padded = np.empty(n + 2, dtype=np.int8)
        padded[0] = 0
        padded[n + 1] = 0
        padded[1:n + 1] = decisions
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1).tolist()
        ends = np.flatnonzero(diff == -1).tolist()
        for s, e in zip(starts, ends):
            left = s - ext if s > ext else 0
            right = e + ext if e + ext < n else n
            decisions[left:s] = 1
            decisions[e:right] = 1

    def _split_long_inplace(self, decisions, probs, n):
        """Split speech segments exceeding max_speech_frame at lowest-prob points."""
        if n == 0:
            return
        max_sf = self.max_speech_frame
        half_max = self._half_max
        padded = np.empty(n + 2, dtype=np.int8)
        padded[0] = 0
        padded[n + 1] = 0
        padded[1:n + 1] = decisions
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        long_mask = (ends - starts) > max_sf
        if not np.any(long_mask):
            return
        for seg_start, seg_end in zip(starts[long_mask].tolist(), ends[long_mask].tolist()):
            pos = seg_start
            while pos + max_sf < seg_end:
                w_start = pos + half_max
                w_end = pos + max_sf
                if w_end > seg_end:
                    w_end = seg_end
                if w_start >= w_end:
                    break
                min_idx = w_start + int(np.argmin(probs[w_start:w_end]))
                decisions[min_idx] = 0
                pos = min_idx + 1


class StreamVadPostprocessor:
    """Streaming VAD postprocessor with vectorized causal smoothing."""
    __slots__ = ('smooth_window_size', 'speech_threshold', 'pad_start_frame',
                 'min_speech_frame', 'max_speech_frame', 'min_silence_frame',
                 '_window_buf', '_window_count', '_inv_ws',
                 'frame_cnt', 'state', 'speech_cnt', 'silence_cnt',
                 'hit_max_speech', 'last_speech_start_frame', 'last_speech_end_frame',
                 'frame_shift')

    def __init__(self, smooth_window_size, speech_threshold, pad_start_frame,
                 min_speech_frame, max_speech_frame, min_silence_frame,
                 frame_shift):
        self.smooth_window_size = max(1, smooth_window_size)
        self.speech_threshold = np.float32(speech_threshold)
        self.pad_start_frame = max(self.smooth_window_size, pad_start_frame)
        self.min_speech_frame = min_speech_frame
        self.max_speech_frame = max_speech_frame
        self.min_silence_frame = min_silence_frame
        self._window_buf = np.zeros(max(0, self.smooth_window_size - 1), dtype=np.float32)
        self._window_count = 0
        self._inv_ws = np.float32(1.0 / self.smooth_window_size)
        self.frame_cnt = 0
        self.state = _VAD_SILENCE
        self.speech_cnt = 0
        self.silence_cnt = 0
        self.hit_max_speech = False
        self.last_speech_start_frame = -1
        self.last_speech_end_frame = -1
        self.frame_shift = frame_shift

    def reset(self):
        self.frame_cnt = 0
        if self._window_buf.size:
            self._window_buf.fill(0.0)
        self._window_count = 0
        self.state = _VAD_SILENCE
        self.speech_cnt = 0
        self.silence_cnt = 0
        self.hit_max_speech = False
        self.last_speech_start_frame = -1
        self.last_speech_end_frame = -1

    def process_batch(self, raw_probs):
        """Process all frame probabilities and return timestamps directly."""
        if isinstance(raw_probs, np.ndarray):
            probs = raw_probs.astype(np.float32, copy=False)
            n = probs.shape[0]
        else:
            probs = np.asarray(raw_probs, dtype=np.float32)
            n = probs.shape[0]
        if n == 0:
            return []

        ws = self.smooth_window_size
        if ws <= 1:
            smoothed = probs
        else:
            prefix_len = self._window_count
            if prefix_len > 0:
                windowed = np.empty(prefix_len + n, dtype=np.float32)
                windowed[:prefix_len] = self._window_buf[:prefix_len]
                windowed[prefix_len:] = probs
            else:
                windowed = probs
            smoothed = _smooth_probs_f32(windowed, prefix_len, n, ws, self._inv_ws)
            keep = min(ws - 1, prefix_len + n)
            if keep > 0:
                self._window_buf[:keep] = windowed[prefix_len + n - keep:prefix_len + n]
            self._window_count = keep

        is_speech_list = (smoothed >= self.speech_threshold).tolist()

        frame_shift = self.frame_shift
        timestamps = []
        min_sp = self.min_speech_frame
        max_sp = self.max_speech_frame
        min_si = self.min_silence_frame
        pad_start = self.pad_start_frame

        frame_cnt = self.frame_cnt
        state = self.state
        speech_cnt = self.speech_cnt
        silence_cnt = self.silence_cnt
        hit_max = self.hit_max_speech
        last_start = self.last_speech_start_frame
        last_end = self.last_speech_end_frame

        for is_speech in is_speech_list:
            frame_cnt += 1

            seg_start_out = -1
            seg_end_out = -1

            if hit_max:
                seg_start_out = frame_cnt
                last_start = frame_cnt
                hit_max = False

            if state == _VAD_SILENCE:
                if is_speech:
                    state = _VAD_POSSIBLE_SPEECH
                    speech_cnt = 1
                else:
                    silence_cnt += 1
                    speech_cnt = 0

            elif state == _VAD_POSSIBLE_SPEECH:
                if is_speech:
                    speech_cnt += 1
                    if speech_cnt >= min_sp:
                        state = _VAD_SPEECH
                        seg_start_out = max(
                            1,
                            frame_cnt - speech_cnt + 1 - pad_start,
                            last_end + 1
                        )
                        last_start = seg_start_out
                        silence_cnt = 0
                else:
                    state = _VAD_SILENCE
                    silence_cnt = 1
                    speech_cnt = 0

            elif state == _VAD_SPEECH:
                speech_cnt += 1
                if is_speech:
                    silence_cnt = 0
                    if speech_cnt >= max_sp:
                        hit_max = True
                        speech_cnt = 0
                        seg_end_out = frame_cnt
                        seg_start_out = last_start
                        last_start = -1
                        last_end = frame_cnt
                else:
                    state = _VAD_POSSIBLE_SILENCE
                    silence_cnt = 1

            else:  # _VAD_POSSIBLE_SILENCE
                speech_cnt += 1
                if is_speech:
                    state = _VAD_SPEECH
                    silence_cnt = 0
                    if speech_cnt >= max_sp:
                        hit_max = True
                        speech_cnt = 0
                        seg_end_out = frame_cnt
                        seg_start_out = last_start
                        last_start = -1
                        last_end = frame_cnt
                else:
                    silence_cnt += 1
                    if silence_cnt >= min_si:
                        state = _VAD_SILENCE
                        seg_end_out = frame_cnt
                        seg_start_out = last_start
                        last_end = frame_cnt
                        last_start = -1
                        speech_cnt = 0

            if seg_end_out > 0 and seg_start_out > 0:
                s_frame = max(0, seg_start_out - 1)
                e_frame = max(0, seg_end_out - 1)
                timestamps.append((s_frame * frame_shift, e_frame * frame_shift))

        # Handle unterminated segment at end of stream
        if last_start > 0:
            s_frame = max(0, last_start - 1)
            e_frame = frame_cnt - 1
            timestamps.append((s_frame * frame_shift, e_frame * frame_shift))

        # Write back state for continued streaming
        self.frame_cnt = frame_cnt
        self.state = state
        self.speech_cnt = speech_cnt
        self.silence_cnt = silence_cnt
        self.hit_max_speech = hit_max
        self.last_speech_start_frame = last_start
        self.last_speech_end_frame = last_end

        return timestamps


def format_time(seconds):
    """Convert seconds to VTT time format 'hh:mm:ss.mmm'."""
    td = timedelta(seconds=seconds)
    td_sec = td.total_seconds()
    total_seconds = int(td_sec)
    milliseconds = int((td_sec - total_seconds) * 1000)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02}:{minutes:02}:{seconds:02}.{milliseconds:03}"


# ═══════════════════════════════════════════════════════════════════════════════
# Run VAD Inference with ONNX Runtime
# ═══════════════════════════════════════════════════════════════════════════════

# ONNX Runtime settings (aligned with SessionPolicy::FIRERED)
_CPU_EP_ONLY = not _PROVIDER_NAMES or set(_PROVIDER_NAMES) == {"CPUExecutionProvider"}
disabled_opts = []
if _CPU_EP_ONLY and CPU_DISABLE_NCHWC:
    disabled_opts.append("NchwcTransformer")
if _CPU_EP_ONLY and CPU_DISABLE_MATMUL_ADD_FUSION:
    disabled_opts.append("MatMulAddFusion")
if _CPU_EP_ONLY:
    disabled_opts.extend(CPU_EXTRA_DISABLED_OPTIMIZERS)
if "CUDAExecutionProvider" in _PROVIDER_NAMES:
    disabled_opts.extend(("ConvAddFusion", "ConvAddActivationFusion"))
disabled_opts = list(dict.fromkeys(disabled_opts))

session_opts = onnxruntime.SessionOptions()
session_opts.log_severity_level = 4
session_opts.log_verbosity_level = 4
session_opts.inter_op_num_threads = 1
session_opts.intra_op_num_threads = MAX_THREADS
session_opts.enable_cpu_mem_arena = True
session_opts.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
session_opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
for _cfg_key, _cfg_value in {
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
    "optimization.disable_specified_optimizers": ";".join(disabled_opts),
}.items():
    session_opts.add_session_config_entry(_cfg_key, _cfg_value)

run_options = onnxruntime.RunOptions()
run_options.log_severity_level = 4
run_options.log_verbosity_level = 4
run_options.add_run_config_entry(
    "disable_synchronize_execution_providers",
    "1" if (_CPU_EP_ONLY and MAX_THREADS == 1) else "0",
)


_cuda_model_cache = {}


def cuda_compatible_model(model_path):
    if "CUDAExecutionProvider" not in _PROVIDER_NAMES:
        return str(model_path)

    resolved_path = str(Path(model_path).resolve())
    cached_model = _cuda_model_cache.get(resolved_path)
    if cached_model is not None:
        return cached_model

    model = onnx.load(resolved_path, load_external_data=True)
    tensor_names = {
        name
        for node in model.graph.node
        for name in (*node.input, *node.output)
        if name
    }
    node_names = {node.name for node in model.graph.node if node.name}

    def unique_name(existing_names, base_name):
        candidate = base_name
        suffix = 2
        while candidate in existing_names:
            candidate = f"{base_name}_{suffix}"
            suffix += 1
        existing_names.add(candidate)
        return candidate

    rewritten_nodes = []
    for node in model.graph.node:
        if node.domain != "com.microsoft" or node.op_type != "FusedConv":
            rewritten_nodes.append(node)
            continue

        node_attributes = {
            attribute.name: onnx.helper.get_attribute_value(attribute)
            for attribute in node.attribute
        }
        activation = node_attributes.pop("activation", None)
        activation_params = node_attributes.pop("activation_params", None)
        if isinstance(activation, bytes):
            activation = activation.decode("utf-8")
        if activation not in (None, "Relu", "Sigmoid") or activation_params:
            raise ValueError(
                f"Unsupported CUDA FusedConv activation at {node.name!r}: "
                f"{activation!r}, params={activation_params!r}"
            )

        residual_input = node.input[3] if len(node.input) > 3 else ""
        has_post_op = bool(residual_input or activation)
        conv_output = (
            unique_name(tensor_names, f"{node.output[0]}_cuda_conv")
            if has_post_op
            else node.output[0]
        )
        conv_inputs = list(node.input[:3])
        while conv_inputs and not conv_inputs[-1]:
            conv_inputs.pop()
        rewritten_nodes.append(
            onnx.helper.make_node(
                "Conv",
                conv_inputs,
                [conv_output],
                name=unique_name(node_names, f"{node.name}_CUDAConv"),
                **node_attributes,
            )
        )

        post_output = conv_output
        if residual_input:
            add_output = (
                unique_name(tensor_names, f"{node.output[0]}_cuda_add")
                if activation
                else node.output[0]
            )
            rewritten_nodes.append(
                onnx.helper.make_node(
                    "Add",
                    [post_output, residual_input],
                    [add_output],
                    name=unique_name(node_names, f"{node.name}_CUDAAdd"),
                )
            )
            post_output = add_output
        if activation:
            rewritten_nodes.append(
                onnx.helper.make_node(
                    activation,
                    [post_output],
                    list(node.output),
                    name=unique_name(node_names, f"{node.name}_CUDA{activation}"),
                )
            )

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)
    onnx.checker.check_model(model, check_custom_domain=False)
    serialized_model = model.SerializeToString()
    _cuda_model_cache[resolved_path] = serialized_model
    return serialized_model


def make_session(model_path):
    return onnxruntime.InferenceSession(
        cuda_compatible_model(model_path),
        sess_options=session_opts,
        providers=ORT_ACCELERATE_PROVIDERS or ["CPUExecutionProvider"],
    )


def load_firered_runtime(
    model_path, expected_task, expected_inputs, expected_outputs,
    postprocess_config):
    session = make_session(model_path)
    metadata = MetadataReader(session.get_modelmeta().custom_metadata_map)
    for key in REQUIRED_VAD_METADATA_KEYS:
        metadata.string(key, required=True)
    validate_vad_metadata(
        metadata,
        session,
        expected_inputs=expected_inputs,
        expected_outputs=expected_outputs,
    )
    actual_task = metadata.string('task', required=True)
    if actual_task != expected_task:
        raise ValueError(
            f'Expected metadata task {expected_task!r}, got {actual_task!r} for {model_path}.'
        )
    config = {
        'IN_SAMPLE_RATE': metadata.required_int('input_sample_rate'),
        'MODEL_SAMPLE_RATE': metadata.required_int('model_sample_rate'),
        'MAX_DYNAMIC_AUDIO_SECONDS': MAX_DYNAMIC_AUDIO_SECONDS,
        'NORMALIZE_TARGET_RMS': NORMALIZE_TARGET_RMS,
        'OUTPUT_FRAME_SHIFT_S': metadata.required_float('output_frame_shift_seconds'),
        'OUTPUT_FRAME_LENGTH_S': metadata.required_float('output_frame_length_seconds'),
        'WINDOW_LENGTH': metadata.required_int('window_length_samples'),
        'HOP_LENGTH': metadata.required_int('hop_length_samples'),
        **postprocess_config,
    }
    return session, metadata, config


def _run_windowed_offline_model(session, audio_path, config, input_dtype, output_channels):
    """Run a single-input/single-output offline FireRed model with host-aliased IOBinding."""
    in_arg = session.get_inputs()[0]
    out_arg = session.get_outputs()[0]
    in_name = in_arg.name
    out_name = out_arg.name
    output_dtype = numpy_dtype_from_onnx_type(out_arg.type)

    print(f"\nTest Input Audio: {audio_path}")
    audio = np.array(
        AudioSegment.from_file(audio_path)
        .set_channels(1)
        .set_frame_rate(config['IN_SAMPLE_RATE'])
        .get_array_of_samples(),
        dtype=np.int16,
    )
    audio = normalise_audio(audio, input_dtype, config['NORMALIZE_TARGET_RMS'])
    audio_len = len(audio)
    shape_value_in = in_arg.shape[-1]
    if not isinstance(shape_value_in, int):
        window_len = min(
            config['IN_SAMPLE_RATE'] * config['MAX_DYNAMIC_AUDIO_SECONDS'],
            audio_len,
        )
    else:
        window_len = shape_value_in

    input_shape = resolve_tensor_shape(
        in_arg,
        {-1: window_len} if not isinstance(shape_value_in, int) else {},
    )
    num_windows = max(1, (audio_len + window_len - 1) // window_len)
    output_frames = valid_frame_count(
        window_len,
        config['IN_SAMPLE_RATE'],
        config['MODEL_SAMPLE_RATE'],
        config['WINDOW_LENGTH'],
        config['HOP_LENGTH'],
    )
    output_shape = resolve_tensor_shape(
        out_arg,
        {-1: output_frames} if not isinstance(out_arg.shape[-1], int) else {},
    )
    input_ort, input_host = alloc_io_buffer(input_shape, input_dtype)
    output_ort, output_host = alloc_io_buffer(output_shape, output_dtype)
    input_host_1d = input_host.reshape(-1) if input_host is not None else None
    output_host_2d = (
        output_host.reshape(output_channels, -1) if output_host is not None else None
    )

    binding = session.io_binding()
    binding.bind_ortvalue_input(in_name, input_ort)
    binding.bind_ortvalue_output(out_name, output_ort)

    valid_frames = valid_frame_count(
        audio_len,
        config['IN_SAMPLE_RATE'],
        config['MODEL_SAMPLE_RATE'],
        config['WINDOW_LENGTH'],
        config['HOP_LENGTH'],
    )
    total_out_frames = num_windows * output_frames
    all_probs = np.empty((output_channels, total_out_frames), dtype=output_dtype)

    start_time = time.time()
    write_pos = 0
    for win_idx in range(num_windows):
        slice_start = win_idx * window_len
        chunk = audio[slice_start:slice_start + window_len]
        chunk_len = chunk.shape[0]
        if input_host_1d is not None:
            input_host_1d[:chunk_len] = chunk
            if chunk_len < window_len:
                input_host_1d[chunk_len:] = 0
        else:
            if chunk_len < window_len:
                padded = np.zeros(window_len, dtype=input_dtype)
                padded[:chunk_len] = chunk
                chunk = padded
            update_ortvalue(input_ort, chunk.reshape(input_shape))
        run_iobinding(session, binding)
        out_view = (
            output_host_2d
            if output_host_2d is not None
            else output_ort.numpy().reshape(output_channels, -1)
        )
        all_probs[:, write_pos:write_pos + output_frames] = out_view
        write_pos += output_frames
    end_time = time.time()

    return (
        all_probs[:, :valid_frames],
        audio_len,
        window_len,
        end_time - start_time,
    )


def run_vad(model_path, audio_path=test_vad_audio):
    print('\n\nStart to run FireRedVAD by ONNX Runtime.\n\nNow, loading the model...')

    ort_session_A, _model_metadata_A, config_A = load_firered_runtime(
        model_path,
        expected_task='voice_activity_detection',
        expected_inputs=1,
        expected_outputs=1,
        postprocess_config=POSTPROCESS_CONFIGS['vad'],
    )
    print(f"\nUsable Providers: {ort_session_A.get_providers()}")
    input_dtype_A = numpy_dtype_from_onnx_type(ort_session_A.get_inputs()[0].type)

    print("\nRunning the FireRedVAD by ONNX Runtime.")
    probs_2d, audio_len, window_len, elapsed = _run_windowed_offline_model(
        ort_session_A, audio_path, config_A, input_dtype_A, output_channels=1
    )
    all_vad_probs = probs_2d[0]

    vad_postprocessor = VadPostprocessor(
        config_A['SMOOTH_WINDOW_SIZE'],
        config_A['SPEAKING_SCORE'],
        config_A['MIN_SPEECH_FRAME'],
        config_A['MAX_SPEECH_FRAME'],
        config_A['MIN_SILENCE_FRAME'],
        config_A['MERGE_SILENCE_FRAME'],
        config_A['EXTEND_SPEECH_FRAME'],
        config_A['OUTPUT_FRAME_SHIFT_S'],
        config_A['OUTPUT_FRAME_LENGTH_S'],
    )
    vad_decisions = vad_postprocessor.process(all_vad_probs)
    timestamps = vad_postprocessor.decision_to_segment(
        vad_decisions,
        audio_len / config_A['IN_SAMPLE_RATE'],
    )
    print("Complete: 100.00%")

    with open(save_timestamps_second, "w", encoding='UTF-8') as file:
        print("\nTimestamps in Second:")
        for start, end in timestamps:
            s_time = format_time(start)
            e_time = format_time(end)
            line = f"{s_time} --> {e_time}\n"
            file.write(line)
            print(line.replace("\n", ""))

    with open(save_timestamps_indices, "w", encoding='UTF-8') as file:
        print("\nTimestamps in Indices:")
        for start, end in timestamps:
            line = f"{int(start * config_A['IN_SAMPLE_RATE'])} --> {int(end * config_A['IN_SAMPLE_RATE'])}\n"
            file.write(line)
            print(line.replace("\n", ""))

    vad_rtf = elapsed / (audio_len / config_A['IN_SAMPLE_RATE'])
    print(f"\nVAD Process Complete.\n\nTime Cost: {elapsed:.3f} Seconds")
    print(f"RTF: {vad_rtf:.4f}")
    return all_vad_probs, audio_len, window_len


def run_aed(model_path, audio_path=test_aed_audio):
    print('\n\n' + '=' * 70)
    print('Start to run FireRedAED by ONNX Runtime.\n\nNow, loading the model...')

    ort_session_B, model_metadata_B, config_B = load_firered_runtime(
        model_path,
        expected_task='audio_event_detection',
        expected_inputs=1,
        expected_outputs=1,
        postprocess_config=POSTPROCESS_CONFIGS['aed'],
    )
    print(f"\nUsable Providers: {ort_session_B.get_providers()}")
    in_name_B = ort_session_B.get_inputs()
    out_name_B = ort_session_B.get_outputs()
    input_dtype_B = numpy_dtype_from_onnx_type(in_name_B[0].type)

    event_labels = model_metadata_B.string('event_labels', required=True).split(',')
    if set(event_labels) != EVENT_THRESHOLDS.keys():
        raise ValueError(
            'AED metadata event_labels must match the configured EVENT_THRESHOLDS.'
        )
    output_channels = out_name_B[0].shape[1]
    if not isinstance(output_channels, int):
        raise ValueError(
            f'AED output channel axis must be static, got {out_name_B[0].shape}.'
        )
    if output_channels != len(event_labels):
        raise ValueError(
            f'AED output has {output_channels} channels, but metadata defines '
            f'{len(event_labels)} event labels.'
        )
    idx2event = dict(enumerate(event_labels))

    print("\nRunning the FireRedAED by ONNX Runtime.")
    all_probs, audio_aed_len, _window_len, elapsed = _run_windowed_offline_model(
        ort_session_B, audio_path, config_B, input_dtype_B, output_channels=output_channels
    )
    audio_aed_dur = audio_aed_len / config_B['IN_SAMPLE_RATE']

    event2timestamps = {}
    event2ratio = {}
    for idx, event in idx2event.items():
        threshold = EVENT_THRESHOLDS[event]
        postprocessor = VadPostprocessor(
            config_B['SMOOTH_WINDOW_SIZE'],
            threshold,
            config_B['MIN_SPEECH_FRAME'],
            config_B['MAX_SPEECH_FRAME'],
            config_B['MIN_SILENCE_FRAME'],
            config_B['MERGE_SILENCE_FRAME'],
            config_B['EXTEND_SPEECH_FRAME'],
            config_B['OUTPUT_FRAME_SHIFT_S'],
            config_B['OUTPUT_FRAME_LENGTH_S'],
        )
        event_probs = all_probs[idx]
        decisions = postprocessor.process(event_probs)
        event2timestamps[event] = postprocessor.decision_to_segment(decisions, audio_aed_dur)
        raw_ratio = float(np.mean(event_probs >= threshold)) if len(event_probs) > 0 else 0.0
        event2ratio[event] = round(raw_ratio, 3)

    print("Complete: 100.00%")
    print("\nAED Results:")
    print(f"  Audio duration: {audio_aed_dur:.3f}s")
    print(f"  Event ratios: {event2ratio}")
    for event, ts_list in event2timestamps.items():
        print(f"\n  [{event}] segments ({len(ts_list)}):")
        for start_s, end_s in ts_list:
            print(f"    {format_time(start_s)} --> {format_time(end_s)}")

    aed_rtf = elapsed / audio_aed_dur
    print(f"\nAED Process Complete.\n\nTime Cost: {elapsed:.3f} Seconds")
    print(f"RTF: {aed_rtf:.4f}")


def run_stream_vad(model_path, audio_path=test_stream_vad_audio):
    print('\n\n' + '=' * 70)
    print('Start to run FireRedStreamVAD by ONNX Runtime.\n\nNow, loading the model...')

    ort_session_C, model_metadata_C, config_C = load_firered_runtime(
        model_path,
        expected_task='streaming_voice_activity_detection',
        expected_inputs=2,
        expected_outputs=2,
        postprocess_config=POSTPROCESS_CONFIGS['stream_vad'],
    )
    in_name_C = ort_session_C.get_inputs()
    out_name_C = ort_session_C.get_outputs()
    if model_metadata_C.required_bool('dynamic_axes'):
        stream_chunk_ms = STREAM_CHUNK_MS
        stream_chunk_samples = int(
            round(config_C['IN_SAMPLE_RATE'] * stream_chunk_ms / 1000.0)
        )
    else:
        stream_chunk_samples = model_metadata_C.required_int('input_audio_length')
        stream_chunk_ms = 1000.0 * stream_chunk_samples / config_C['IN_SAMPLE_RATE']
    pad_start_frame = STREAM_PAD_START_FRAME
    print(f"\nUsable Providers: {ort_session_C.get_providers()}")
    in_name_C0 = in_name_C[0].name
    in_name_C1 = in_name_C[1].name
    out_name_C0 = out_name_C[0].name
    out_name_C1 = out_name_C[1].name
    input_dtype_C = numpy_dtype_from_onnx_type(in_name_C[0].type)
    probs_dtype_C = numpy_dtype_from_onnx_type(out_name_C[0].type)

    cache_shape = resolve_tensor_shape(in_name_C[1])
    output_cache_shape = resolve_tensor_shape(
        out_name_C[1],
        {
            axis: cache_shape[axis]
            for axis, dimension in enumerate(out_name_C[1].shape)
            if not isinstance(dimension, int)
        },
    )
    if cache_shape != output_cache_shape:
        raise ValueError(
            f'Stream-VAD cache input/output shapes must match, got '
            f'{cache_shape} and {output_cache_shape}.'
        )
    print(f"  Cache shape: {list(cache_shape)}")

    print(f"\nTest Input Audio: {audio_path}")
    audio_stream = np.array(
        AudioSegment.from_file(audio_path)
        .set_channels(1)
        .set_frame_rate(config_C['IN_SAMPLE_RATE'])
        .get_array_of_samples(),
        dtype=np.int16,
    )
    audio_stream = normalise_audio(
        audio_stream,
        input_dtype_C,
        config_C['NORMALIZE_TARGET_RMS'],
    )
    audio_stream_len = len(audio_stream)
    audio_stream_dur = audio_stream_len / config_C['IN_SAMPLE_RATE']

    cache_dtype_C = numpy_dtype_from_onnx_type(in_name_C[1].type)
    output_cache_dtype_C = numpy_dtype_from_onnx_type(out_name_C[1].type)
    if cache_dtype_C != output_cache_dtype_C:
        raise TypeError('Stream-VAD cache input and output dtypes must match.')

    cache_ort_0, _cache_host_0 = alloc_io_buffer(cache_shape, cache_dtype_C)
    cache_ort_1, _cache_host_1 = alloc_io_buffer(cache_shape, cache_dtype_C)
    cache_buffers_C = [cache_ort_0, cache_ort_1]
    stream_io_by_length = {}

    def stream_io_for_length(input_length):
        if input_length not in stream_io_by_length:
            output_frames = valid_frame_count(
                input_length,
                config_C['IN_SAMPLE_RATE'],
                config_C['MODEL_SAMPLE_RATE'],
                config_C['WINDOW_LENGTH'],
                config_C['HOP_LENGTH'],
            )
            audio_ort, audio_host = alloc_io_buffer(
                resolve_tensor_shape(
                    in_name_C[0],
                    {-1: input_length}
                    if not isinstance(in_name_C[0].shape[-1], int)
                    else {},
                ),
                input_dtype_C,
            )
            probs_ort, probs_host = alloc_io_buffer(
                resolve_tensor_shape(
                    out_name_C[0],
                    {-1: output_frames}
                    if not isinstance(out_name_C[0].shape[-1], int)
                    else {},
                ),
                probs_dtype_C,
            )
            bindings = []
            for cache_idx in range(2):
                binding = ort_session_C.io_binding()
                binding.bind_ortvalue_input(in_name_C0, audio_ort)
                binding.bind_ortvalue_input(in_name_C1, cache_buffers_C[cache_idx])
                binding.bind_ortvalue_output(out_name_C0, probs_ort)
                binding.bind_ortvalue_output(out_name_C1, cache_buffers_C[1 - cache_idx])
                bindings.append(binding)
            stream_io_by_length[input_length] = (
                audio_ort,
                probs_ort,
                audio_host.reshape(-1) if audio_host is not None else None,
                probs_host.reshape(-1) if probs_host is not None else None,
                bindings,
                output_frames,
            )
        return stream_io_by_length[input_length]

    stream_static_input = not model_metadata_C.required_bool('dynamic_axes')
    stream_io_for_length(stream_chunk_samples)
    final_chunk_samples = audio_stream_len % stream_chunk_samples
    if final_chunk_samples and not stream_static_input:
        stream_io_for_length(max(final_chunk_samples, config_C['WINDOW_LENGTH']))

    valid_stream_frames = valid_frame_count(
        audio_stream_len,
        config_C['IN_SAMPLE_RATE'],
        config_C['MODEL_SAMPLE_RATE'],
        config_C['WINDOW_LENGTH'],
        config_C['HOP_LENGTH'],
    )
    all_stream_probs = np.empty(max(valid_stream_frames, 1), dtype=probs_dtype_C)
    write_pos = 0

    print("\nRunning the FireRedStreamVAD by ONNX Runtime.")
    print(f"  Audio duration: {audio_stream_dur:.3f}s")
    print(f"  Chunk size: {stream_chunk_ms}ms ({stream_chunk_samples} samples)")
    start_time = time.time()

    pos = 0
    cache_index = 0
    min_chunk_len = stream_chunk_samples if stream_static_input else config_C['WINDOW_LENGTH']
    while pos < audio_stream_len:
        chunk_end = min(pos + stream_chunk_samples, audio_stream_len)
        chunk = audio_stream[pos:chunk_end]
        raw_len = chunk.shape[0]
        target_len = raw_len if raw_len >= min_chunk_len else min_chunk_len

        audio_ort_C, probs_ort_C, audio_host_1d, probs_host_1d, bindings_C, out_frames = (
            stream_io_for_length(target_len)
        )
        if audio_host_1d is not None:
            audio_host_1d[:raw_len] = chunk
            if raw_len < target_len:
                audio_host_1d[raw_len:] = 0
        else:
            if raw_len < target_len:
                padded = np.zeros(target_len, dtype=input_dtype_C)
                padded[:raw_len] = chunk
                chunk = padded
            update_ortvalue(audio_ort_C, chunk.reshape(audio_ort_C.shape()))

        run_iobinding(ort_session_C, bindings_C[cache_index])
        out_1d = probs_host_1d if probs_host_1d is not None else probs_ort_C.numpy().reshape(-1)
        if write_pos + out_frames > all_stream_probs.shape[0]:
            grown = np.empty(max(all_stream_probs.shape[0] * 2, write_pos + out_frames), dtype=probs_dtype_C)
            grown[:write_pos] = all_stream_probs[:write_pos]
            all_stream_probs = grown
        all_stream_probs[write_pos:write_pos + out_frames] = out_1d
        write_pos += out_frames
        cache_index = 1 - cache_index
        pos = chunk_end

    end_time = time.time()

    all_stream_probs = all_stream_probs[:min(write_pos, valid_stream_frames)]

    stream_postprocessor = StreamVadPostprocessor(
        config_C['SMOOTH_WINDOW_SIZE'],
        config_C['SPEAKING_SCORE'],
        pad_start_frame,
        config_C['MIN_SPEECH_FRAME'],
        config_C['MAX_SPEECH_FRAME'],
        config_C['MIN_SILENCE_FRAME'],
        config_C['OUTPUT_FRAME_SHIFT_S'],
    )
    total_frames = len(all_stream_probs)
    stream_timestamps = stream_postprocessor.process_batch(all_stream_probs)

    print("Complete: 100.00%")
    print("\nStream-VAD Results:")
    print(f"  Audio duration: {audio_stream_dur:.3f}s")
    print(f"  Total frames: {total_frames}")
    print(f"  Segments detected: {len(stream_timestamps)}")
    print("\n  Timestamps in Second:")
    for start_s, end_s in stream_timestamps:
        print(f"    {format_time(start_s)} --> {format_time(end_s)}")

    stream_vad_rtf = (end_time - start_time) / audio_stream_dur
    print(f"\nStream-VAD Process Complete.\n\nTime Cost: {end_time - start_time:.3f} Seconds")
    print(f"RTF: {stream_vad_rtf:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# Appended: Lookahead + Lookback Streaming VAD Inference with Zero-Copy IOBinding
# ═══════════════════════════════════════════════════════════════════════════════


def lookahead_chunk_output_frames(
    num_samples,
    input_sample_rate,
    model_sample_rate,
    audio_cache_samples,
    window_length,
    hop_length,
):
    """Exact frame count emitted by FireRedLookaheadStreamFrontend for one chunk."""
    resampled_samples = int(num_samples * model_sample_rate / input_sample_rate)
    effective_samples = audio_cache_samples + resampled_samples
    kernel_samples = window_length + 1
    if effective_samples < kernel_samples:
        return 0
    return 1 + (effective_samples - kernel_samples) // hop_length


class OnlineLookaheadVadPostprocessor:
    """
    Incremental online equivalent of VadPostprocessor.

    Processes finalized frame probabilities chunk-by-chunk as they emerge from
    the lookahead streaming model, emitting immutable speech segments online
    once later frames can no longer merge with or extend them, and matching
    offline VadPostprocessor timestamps identically over the full stream.
    """

    __slots__ = (
        'smooth_window_size', 'prob_threshold', 'min_speech_frame',
        'max_speech_frame', 'min_silence_frame', 'merge_silence_frame',
        'extend_speech_frame', 'frame_shift', 'frame_length',
        '_inv_ws', '_half_max', '_fix_left', '_direct', '_safe_gap',
        '_frame_idx', '_state', '_speech_start', '_silence_start',
        '_raw_open', '_has_group', '_group_start', '_group_raw_end',
        '_split_pos', '_prob_ring', '_prob_base', '_prob_len',
    )

    def __init__(
        self,
        smooth_window_size,
        prob_threshold,
        min_speech_frame,
        max_speech_frame,
        min_silence_frame,
        merge_silence_frame,
        extend_speech_frame,
        frame_shift,
        frame_length,
    ):
        self.smooth_window_size = max(1, int(smooth_window_size))
        self.prob_threshold = np.float32(prob_threshold)
        self.min_speech_frame = int(min_speech_frame)
        self.max_speech_frame = max(1, int(max_speech_frame))
        self.min_silence_frame = int(min_silence_frame)
        self.merge_silence_frame = int(merge_silence_frame)
        self.extend_speech_frame = int(extend_speech_frame)
        self.frame_shift = np.float32(frame_shift)
        self.frame_length = np.float32(frame_length)
        self._inv_ws = np.float32(1.0 / self.smooth_window_size)
        self._half_max = self.max_speech_frame >> 1
        self._fix_left = self.smooth_window_size if self.smooth_window_size > 1 else 0
        self._direct = self.min_speech_frame <= 0 and self.min_silence_frame <= 0
        self._safe_gap = max(1, self.merge_silence_frame, 2 * self.extend_speech_frame + 1)
        init_cap = max(
            1024,
            2 * self.max_speech_frame,
            2 * (self.min_speech_frame + self._fix_left + self.extend_speech_frame + 4),
        )
        self._prob_ring = np.zeros(init_cap, dtype=np.float32)
        self.reset()

    def reset(self):
        self._frame_idx = 0
        self._state = _VAD_SILENCE
        self._speech_start = 0
        self._silence_start = 0
        self._raw_open = False
        self._has_group = False
        self._group_start = 0
        self._group_raw_end = 0
        self._split_pos = 0
        self._prob_base = 0
        self._prob_len = 0

    def _earliest_future_raw_start(self):
        if self._state == _VAD_POSSIBLE_SPEECH:
            return self._speech_start
        return self._frame_idx

    def _retain_from_frame(self):
        smooth_floor = max(0, self._frame_idx - (self.smooth_window_size - 1))
        if self._has_group:
            return max(self._prob_base, min(self._split_pos + self._half_max, smooth_floor))
        frontier = self._earliest_future_raw_start() - self._fix_left - self.extend_speech_frame
        return max(self._prob_base, min(frontier, smooth_floor))

    def _append_probs_bulk(self, probs_f32):
        n = probs_f32.shape[0]
        if self._prob_len + n > self._prob_ring.shape[0]:
            drop = self._retain_from_frame() - self._prob_base
            if drop > 0:
                rem = self._prob_len - drop
                self._prob_ring[:rem] = self._prob_ring[drop:self._prob_len]
                self._prob_len = rem
                self._prob_base += drop
            if self._prob_len + n > self._prob_ring.shape[0]:
                new_cap = max(self._prob_ring.shape[0] * 2, self._prob_len + n)
                resized = np.empty(new_cap, dtype=np.float32)
                resized[:self._prob_len] = self._prob_ring[:self._prob_len]
                self._prob_ring = resized
        start_rel = self._prob_len
        self._prob_ring[start_rel:start_rel + n] = probs_f32
        self._prob_len = start_rel + n
        return start_rel

    def _format_segment(self, start_frame, end_frame, total_frames=None, wav_dur=None):
        s_sec = float(np.float32(start_frame) * self.frame_shift)
        if total_frames is not None and end_frame >= total_frames:
            end_time = np.float32(total_frames) * self.frame_shift + self.frame_length
            if wav_dur is not None:
                wav_dur_f32 = np.float32(wav_dur)
                if wav_dur_f32 < end_time:
                    end_time = wav_dur_f32
            e_sec = float(end_time)
        else:
            e_sec = float(np.float32(end_frame) * self.frame_shift)
        return (round(s_sec, 3), round(e_sec, 3))

    def _emit_splits_up_to(self, known_end, emitted):
        while self._split_pos + self.max_speech_frame < known_end:
            w_start = self._split_pos + self._half_max
            w_end = self._split_pos + self.max_speech_frame
            s_rel = w_start - self._prob_base
            e_rel = w_end - self._prob_base
            min_idx = w_start + int(np.argmin(self._prob_ring[s_rel:e_rel]))
            if min_idx > self._split_pos:
                emitted.append(self._format_segment(self._split_pos, min_idx))
            self._split_pos = min_idx + 1

    def _open_raw_run(self, raw_start, emitted):
        fixed_start = max(0, raw_start - self._fix_left) if raw_start > 0 else 0
        if not self._has_group:
            ext_start = max(0, fixed_start - self.extend_speech_frame)
            self._has_group = True
            self._group_start = ext_start
            self._split_pos = ext_start
        else:
            gap = fixed_start - self._group_raw_end
            if gap >= self._safe_gap:
                # Finalize previous group before starting the new group
                prev_end = self._group_raw_end + self.extend_speech_frame
                self._emit_splits_up_to(prev_end, emitted)
                if prev_end > self._split_pos:
                    emitted.append(self._format_segment(self._split_pos, prev_end))
                ext_start = max(0, fixed_start - self.extend_speech_frame)
                self._group_start = ext_start
                self._split_pos = ext_start
        self._raw_open = True

    def accept_probs(self, probs_array):
        """Feed a 1-D numpy view/array of finalized probabilities; returns newly finalized segments."""
        n = int(probs_array.shape[0])
        if n == 0:
            return []

        probs_f32 = probs_array.astype(np.float32, copy=False)
        start_rel = self._append_probs_bulk(probs_f32)
        ws = self.smooth_window_size
        if ws <= 1:
            smoothed = probs_f32
        else:
            prefix_len = min(ws - 1, start_rel)
            win_view = self._prob_ring[start_rel - prefix_len:start_rel + n]
            smoothed = _smooth_probs_f32(win_view, prefix_len, n, ws, self._inv_ws)

        is_speech_arr = smoothed >= self.prob_threshold
        t_start = self._frame_idx
        if self._state == _VAD_SILENCE and not self._has_group and not np.any(is_speech_arr):
            self._frame_idx = t_start + n
            return []

        emitted = []
        is_speech_list = is_speech_arr.tolist()
        direct = self._direct
        min_sp = self.min_speech_frame
        min_si = self.min_silence_frame
        fix_left = self._fix_left
        ext_sf = self.extend_speech_frame
        safe_gap = self._safe_gap
        max_sf = self.max_speech_frame

        for offset, is_speech in enumerate(is_speech_list):
            t = t_start + offset
            self._frame_idx = t + 1

            if direct:
                if is_speech and not self._raw_open:
                    self._open_raw_run(t, emitted)
                elif not is_speech and self._raw_open:
                    self._raw_open = False
                    self._group_raw_end = t
            else:
                state = self._state
                if state == _VAD_SILENCE:
                    if is_speech:
                        self._state = _VAD_POSSIBLE_SPEECH
                        self._speech_start = t
                elif state == _VAD_POSSIBLE_SPEECH:
                    if is_speech:
                        if t - self._speech_start >= min_sp:
                            self._state = _VAD_SPEECH
                            self._open_raw_run(self._speech_start, emitted)
                    else:
                        self._state = _VAD_SILENCE
                elif state == _VAD_SPEECH:
                    if not is_speech:
                        self._state = _VAD_POSSIBLE_SILENCE
                        self._silence_start = t
                else:  # _VAD_POSSIBLE_SILENCE
                    if not is_speech:
                        if t - self._silence_start >= min_si:
                            self._state = _VAD_SILENCE
                            self._raw_open = False
                            self._group_raw_end = t
                    else:
                        self._state = _VAD_SPEECH

            if self._raw_open:
                if self._split_pos + max_sf < t + 1:
                    self._emit_splits_up_to(t + 1, emitted)
            elif self._has_group:
                earliest_next_fixed = (
                    (self._speech_start if self._state == _VAD_POSSIBLE_SPEECH else t + 1)
                    - fix_left
                )
                ext_end = self._group_raw_end + ext_sf
                if (
                    earliest_next_fixed - self._group_raw_end >= self._safe_gap
                    and self._frame_idx > ext_end
                ):
                    self._emit_splits_up_to(ext_end, emitted)
                    if ext_end > self._split_pos:
                        emitted.append(self._format_segment(self._split_pos, ext_end))
                    self._has_group = False

        return emitted

    def finalize(self, wav_dur=None):
        """Flush any open or pending speech group at end-of-stream."""
        emitted = []
        total_frames = self._frame_idx
        if total_frames == 0 or not self._has_group:
            return emitted

        if self._raw_open:
            final_end = total_frames
        else:
            final_end = min(total_frames, self._group_raw_end + self.extend_speech_frame)

        self._emit_splits_up_to(final_end, emitted)
        if final_end > self._split_pos:
            emitted.append(
                self._format_segment(
                    self._split_pos,
                    final_end,
                    total_frames=total_frames,
                    wav_dur=wav_dur,
                )
            )
        self._has_group = False
        self._raw_open = False
        return emitted


class LookaheadStreamVadZeroCopySession:
    """
    Zero-copy ONNX Runtime IOBinding streaming runner for FireRedLookaheadStreamVAD.

    Zero-copy mechanics:
      - Two persistent OrtValue state buffers (`state_buffers[0]`, `state_buffers[1]`)
        are allocated once on ORT_BUFFER_DEVICE. Two persistent IoBinding objects
        per chunk length bind `caches_in -> state_buffers[idx]` and
        `caches_out -> state_buffers[1 - idx]`. Toggling `state_index ^= 1` after
        each call feeds the full recurrent state back to the next inference step
        with zero host/device copy and zero memory allocation.
      - On CPUExecutionProvider (`ORT_BUFFER_DEVICE == 'cpu'`), input/output
        OrtValues directly alias persistent contiguous NumPy buffers via
        `OrtValue.ortvalue_from_numpy`, verified by C-pointer identity
        (`ort_value.data_ptr() == host_array.ctypes.data`).
    """

    def __init__(self, session, metadata, config):
        self.session = session
        self.metadata = metadata
        self.config = config

        inputs = session.get_inputs()
        outputs = session.get_outputs()
        self.audio_name = inputs[0].name
        self.caches_in_name = inputs[1].name
        self.flush_name = inputs[2].name
        self.probs_name = outputs[0].name
        self.caches_out_name = outputs[1].name
        self.valid_mask_name = outputs[2].name

        self.audio_input_arg = inputs[0]
        self.probs_output_arg = outputs[0]
        self.valid_output_arg = outputs[2]

        self.input_dtype = numpy_dtype_from_onnx_type(inputs[0].type)
        self.cache_dtype = numpy_dtype_from_onnx_type(inputs[1].type)
        self.flush_dtype = numpy_dtype_from_onnx_type(inputs[2].type)
        self.probs_dtype = numpy_dtype_from_onnx_type(outputs[0].type)
        self.valid_dtype = numpy_dtype_from_onnx_type(outputs[2].type)

        self.cache_shape = resolve_tensor_shape(inputs[1])
        out_cache_shape = resolve_tensor_shape(outputs[1])
        if self.cache_shape != out_cache_shape:
            raise ValueError(
                f"Lookahead-Stream-VAD cache shapes must match: "
                f"{self.cache_shape} vs {out_cache_shape}"
            )

        self.audio_cache_samples = metadata.required_int('audio_cache_samples')
        self.total_lookahead_frames = metadata.required_int('total_lookahead_frames')
        self.pipeline_delay_frames = metadata.required_int('pipeline_delay_frames')
        self.in_sample_rate = config['IN_SAMPLE_RATE']
        self.model_sample_rate = config['MODEL_SAMPLE_RATE']
        self.window_length = config['WINDOW_LENGTH']
        self.hop_length = config['HOP_LENGTH']

        min_model_samples = self.window_length + 1 - self.audio_cache_samples
        self.window_in_samples = max(
            1,
            int(np.ceil(self.window_length * self.in_sample_rate / self.model_sample_rate)),
        )
        self.min_chunk_samples = max(
            1,
            int(np.ceil(min_model_samples * self.in_sample_rate / self.model_sample_rate)),
        )

        self._cpu_zero_copy = (ORT_BUFFER_DEVICE == 'cpu')
        self._flush_zero_host = np.zeros((1,), dtype=self.flush_dtype)
        self._flush_one_host = np.ones((1,), dtype=self.flush_dtype)
        if self._cpu_zero_copy:
            self._state_host = [
                np.zeros(self.cache_shape, dtype=self.cache_dtype),
                np.zeros(self.cache_shape, dtype=self.cache_dtype),
            ]
            self.state_buffers = [
                onnxruntime.OrtValue.ortvalue_from_numpy(buf)
                for buf in self._state_host
            ]
            self._flush_zero_ort = onnxruntime.OrtValue.ortvalue_from_numpy(self._flush_zero_host)
            self._flush_one_ort = onnxruntime.OrtValue.ortvalue_from_numpy(self._flush_one_host)
            for host_arr, ort_val in (
                (self._state_host[0], self.state_buffers[0]),
                (self._state_host[1], self.state_buffers[1]),
                (self._flush_zero_host, self._flush_zero_ort),
                (self._flush_one_host, self._flush_one_ort),
            ):
                if ort_val.data_ptr() != host_arr.ctypes.data:
                    raise RuntimeError("CPU OrtValue failed zero-copy pointer aliasing.")
        else:
            self._state_host = None
            self.state_buffers = [
                ort_zeros(self.cache_shape, self.cache_dtype),
                ort_zeros(self.cache_shape, self.cache_dtype),
            ]
            self._flush_zero_ort = onnxruntime.OrtValue.ortvalue_from_numpy(
                self._flush_zero_host, ORT_BUFFER_DEVICE, DEVICE_ID
            )
            self._flush_one_ort = onnxruntime.OrtValue.ortvalue_from_numpy(
                self._flush_one_host, ORT_BUFFER_DEVICE, DEVICE_ID
            )

        if self.state_buffers[0].data_ptr() == self.state_buffers[1].data_ptr():
            raise RuntimeError("Ping-pong state buffers must have distinct memory addresses.")

        self.state_index = 0
        # Bounded zero-rebinding slots: steady live pair, dedicated immutable flush pair, and reusable tail slot.
        self._steady_length = None
        self._steady_entry = None
        self._flush_length = None
        self._flush_entry = None
        self._tail_length = None
        self._tail_entry = None
        self._tail_audio_cap = None
        self._tail_probs_cap = None
        self._tail_valid_cap = None

    def min_tail_samples(self, full_blocks: int) -> int:
        """Minimum EOF tail length required to emit at least one valid frame."""
        return self.window_in_samples if full_blocks == 0 else self.min_chunk_samples

    def reset(self):
        self.state_index = 0
        if self._cpu_zero_copy:
            self._state_host[0].fill(0)
            self._state_host[1].fill(0)
        else:
            zero_cache = np.zeros(self.cache_shape, dtype=self.cache_dtype)
            update_ortvalue(self.state_buffers[0], zero_cache)
            update_ortvalue(self.state_buffers[1], zero_cache)

    def _build_io_entry(
        self,
        input_length: int,
        *,
        reuse_tail_pool: bool,
        is_flush: bool = False,
    ):
        out_frames = lookahead_chunk_output_frames(
            input_length,
            self.in_sample_rate,
            self.model_sample_rate,
            self.audio_cache_samples,
            self.window_length,
            self.hop_length,
        )
        if out_frames <= 0:
            raise ValueError(
                f"Chunk length {input_length} produces 0 frames "
                f"(minimum {self.min_chunk_samples} samples)."
            )

        audio_shape = resolve_tensor_shape(
            self.audio_input_arg,
            {-1: input_length}
            if not isinstance(self.audio_input_arg.shape[-1], int)
            else {},
        )
        probs_shape = resolve_tensor_shape(
            self.probs_output_arg,
            {-1: out_frames}
            if not isinstance(self.probs_output_arg.shape[-1], int)
            else {},
        )
        valid_shape = resolve_tensor_shape(
            self.valid_output_arg,
            {-1: out_frames}
            if not isinstance(self.valid_output_arg.shape[-1], int)
            else {},
        )

        if self._cpu_zero_copy:
            if reuse_tail_pool:
                if (
                    self._tail_audio_cap is None
                    or self._tail_audio_cap.shape[-1] < input_length
                ):
                    cap_audio_shape = (*audio_shape[:-1], max(input_length, self._steady_length or input_length))
                    self._tail_audio_cap = np.zeros(cap_audio_shape, dtype=self.input_dtype)
                if (
                    self._tail_probs_cap is None
                    or self._tail_probs_cap.shape[-1] < out_frames
                ):
                    cap_frames = max(out_frames, self._steady_entry[7] if self._steady_entry is not None else out_frames)
                    self._tail_probs_cap = np.zeros((*probs_shape[:-1], cap_frames), dtype=self.probs_dtype)
                    self._tail_valid_cap = np.zeros((*valid_shape[:-1], cap_frames), dtype=self.valid_dtype)
                audio_host = self._tail_audio_cap[..., :input_length]
                probs_host = self._tail_probs_cap[..., :out_frames]
                valid_host = self._tail_valid_cap[..., :out_frames]
            else:
                audio_host = np.zeros(audio_shape, dtype=self.input_dtype)
                probs_host = np.zeros(probs_shape, dtype=self.probs_dtype)
                valid_host = np.zeros(valid_shape, dtype=self.valid_dtype)
            audio_ort = onnxruntime.OrtValue.ortvalue_from_numpy(audio_host)
            probs_ort = onnxruntime.OrtValue.ortvalue_from_numpy(probs_host)
            valid_ort = onnxruntime.OrtValue.ortvalue_from_numpy(valid_host)
            if (
                audio_ort.data_ptr() != audio_host.ctypes.data
                or probs_ort.data_ptr() != probs_host.ctypes.data
                or valid_ort.data_ptr() != valid_host.ctypes.data
            ):
                raise RuntimeError("CPU IOBinding buffers are not zero-copy aliased.")
            audio_host_1d = audio_host.reshape(-1)
            probs_host_1d = probs_host.reshape(-1)
            valid_host_1d = valid_host.reshape(-1)
        else:
            audio_host_1d = None
            probs_host_1d = None
            valid_host_1d = None
            audio_ort = ort_zeros(audio_shape, self.input_dtype)
            probs_ort = ort_zeros(probs_shape, self.probs_dtype)
            valid_ort = ort_zeros(valid_shape, self.valid_dtype)

        flush_ort = self._flush_one_ort if is_flush else self._flush_zero_ort
        bindings = []
        for idx in range(2):
            binding = self.session.io_binding()
            binding.bind_ortvalue_input(self.audio_name, audio_ort)
            binding.bind_ortvalue_input(self.caches_in_name, self.state_buffers[idx])
            binding.bind_ortvalue_input(self.flush_name, flush_ort)
            binding.bind_ortvalue_output(self.probs_name, probs_ort)
            binding.bind_ortvalue_output(
                self.caches_out_name, self.state_buffers[1 - idx]
            )
            binding.bind_ortvalue_output(self.valid_mask_name, valid_ort)
            bindings.append(binding)

        return (
            audio_ort,
            probs_ort,
            valid_ort,
            audio_host_1d,
            probs_host_1d,
            valid_host_1d,
            bindings,
            out_frames,
        )

    def prepare_steady(self, steady_length: int):
        """Pre-bind the persistent steady-state live ping-pong slot."""
        if self._steady_length != steady_length or self._steady_entry is None:
            self._steady_entry = self._build_io_entry(
                steady_length, reuse_tail_pool=False, is_flush=False
            )
            self._steady_length = steady_length
        return self._steady_entry

    def prepare_flush(self, flush_length: int):
        """Pre-bind a dedicated immutable zero-audio flush slot without touching steady buffers."""
        if self._flush_length != flush_length or self._flush_entry is None:
            self._flush_entry = self._build_io_entry(
                flush_length, reuse_tail_pool=False, is_flush=True
            )
            self._flush_length = flush_length
        return self._flush_entry

    def steady_audio_buffer(self, steady_length: int):
        """Return the writable 1-D CPU buffer for direct zero-copy steady-state writes."""
        entry = self.prepare_steady(steady_length)
        return entry[3]

    def io_for_length(self, input_length: int):
        if self._steady_entry is None:
            return self.prepare_steady(input_length)
        if input_length == self._steady_length:
            return self._steady_entry
        if input_length != self._tail_length or self._tail_entry is None:
            self._tail_entry = self._build_io_entry(
                input_length, reuse_tail_pool=True, is_flush=False
            )
            self._tail_length = input_length
        return self._tail_entry

    def step_chunk(self, chunk_1d: np.ndarray):
        """Run one live audio chunk and return a zero-copy 1-D view of valid probabilities."""
        chunk_len = int(chunk_1d.shape[0])
        (
            audio_ort,
            probs_ort,
            valid_ort,
            audio_host_1d,
            probs_host_1d,
            valid_host_1d,
            bindings,
            _out_frames,
        ) = self.io_for_length(chunk_len)

        if chunk_1d.dtype != self.input_dtype:
            chunk_1d = chunk_1d.astype(self.input_dtype, copy=False)

        if self._cpu_zero_copy:
            if chunk_1d.ctypes.data != audio_host_1d.ctypes.data:
                np.copyto(audio_host_1d, chunk_1d, casting='no')
        else:
            update_ortvalue(audio_ort, chunk_1d.reshape(audio_ort.shape()))

        run_iobinding(self.session, bindings[self.state_index])
        self.state_index = 1 - self.state_index

        probs_1d = probs_host_1d if self._cpu_zero_copy else probs_ort.numpy().reshape(-1)
        valid_1d = valid_host_1d if self._cpu_zero_copy else valid_ort.numpy().reshape(-1)
        return self._slice_valid(probs_1d, valid_1d)

    def _iter_flush_lookahead(self, chunk_samples: int):
        """Yield zero-copy valid probability views across lookahead flush steps."""
        (
            _audio_ort,
            probs_ort,
            valid_ort,
            _audio_host_1d,
            probs_host_1d,
            valid_host_1d,
            bindings,
            chunk_frames,
        ) = self.prepare_flush(chunk_samples)

        flush_steps = (self.total_lookahead_frames + chunk_frames - 1) // chunk_frames
        for _ in range(flush_steps):
            run_iobinding(self.session, bindings[self.state_index])
            self.state_index = 1 - self.state_index
            probs_1d = probs_host_1d if self._cpu_zero_copy else probs_ort.numpy().reshape(-1)
            valid_1d = valid_host_1d if self._cpu_zero_copy else valid_ort.numpy().reshape(-1)
            valid_slice = self._slice_valid(probs_1d, valid_1d)
            if valid_slice.shape[0] > 0:
                yield valid_slice

    def flush_lookahead(self, chunk_samples: int):
        """Flush buffered lookahead frames and return non-aliased copies of valid probabilities."""
        return [view.copy() for view in self._iter_flush_lookahead(chunk_samples)]

    @staticmethod
    def _slice_valid(probs_1d: np.ndarray, valid_1d: np.ndarray) -> np.ndarray:
        """Return a contiguous zero-copy slice when valid frames form a contiguous span."""
        n = valid_1d.shape[0]
        if n == 0:
            return probs_1d[0:0]
        if valid_1d[0] > 0.5 and valid_1d[n - 1] > 0.5:
            return probs_1d
        valid_list = valid_1d.tolist()
        first = 0
        while first < n and valid_list[first] <= 0.5:
            first += 1
        if first == n:
            return probs_1d[0:0]
        last = n
        while last > first and valid_list[last - 1] <= 0.5:
            last -= 1
        return probs_1d[first:last]

    def stream_utterance(
        self,
        audio_1d: np.ndarray,
        chunk_samples,
        *,
        postprocessor=None,
        collect_probs: bool = True,
        reset_state: bool = True,
    ):
        """Stream an utterance of arbitrary length/packet schedule with exact EOF alignment."""
        audio_len = int(audio_1d.shape[0])
        audio_dur = audio_len / self.in_sample_rate
        if postprocessor is None:
            postprocessor = OnlineLookaheadVadPostprocessor(
                self.config['SMOOTH_WINDOW_SIZE'],
                self.config['SPEAKING_SCORE'],
                self.config['MIN_SPEECH_FRAME'],
                self.config['MAX_SPEECH_FRAME'],
                self.config['MIN_SILENCE_FRAME'],
                self.config['MERGE_SILENCE_FRAME'],
                self.config['EXTEND_SPEECH_FRAME'],
                self.config['OUTPUT_FRAME_SHIFT_S'],
                self.config['OUTPUT_FRAME_LENGTH_S'],
            )
        else:
            postprocessor.reset()
        if reset_state:
            self.reset()

        if audio_len < self.window_in_samples:
            return {
                'probs': np.zeros((0,), dtype=self.probs_dtype) if collect_probs else None,
                'segments': [],
            }

        hop_in = max(
            1,
            int(round(self.hop_length * self.in_sample_rate / self.model_sample_rate)),
        )
        expected_frames = valid_frame_count(
            audio_len,
            self.in_sample_rate,
            self.model_sample_rate,
            self.window_length,
            self.hop_length,
        )
        out_probs = np.empty(expected_frames, dtype=self.probs_dtype) if collect_probs else None
        write_pos = 0
        segments = []

        def _consume(view):
            nonlocal out_probs, write_pos
            k = int(view.shape[0])
            if k == 0:
                return
            emitted = postprocessor.accept_probs(view)
            if emitted:
                segments.extend(emitted)
            if collect_probs:
                if write_pos + k > out_probs.shape[0]:
                    grown = np.empty(max(out_probs.shape[0] * 2, write_pos + k), dtype=self.probs_dtype)
                    grown[:write_pos] = out_probs[:write_pos]
                    out_probs = grown
                out_probs[write_pos:write_pos + k] = view
                write_pos += k

        if not isinstance(chunk_samples, (list, tuple)):
            steady_len = int(chunk_samples)
            if steady_len <= 0 or steady_len % hop_in != 0:
                raise ValueError(
                    f"Steady chunk size ({steady_len} samples) must be a positive "
                    f"multiple of hop size ({hop_in} samples)."
                )
            self.prepare_steady(steady_len)
            full_blocks = audio_len // steady_len
            for block_idx in range(full_blocks):
                start = block_idx * steady_len
                _consume(self.step_chunk(audio_1d[start:start + steady_len]))

            rem = audio_len % steady_len
            if rem >= self.min_tail_samples(full_blocks):
                _consume(self.step_chunk(audio_1d[full_blocks * steady_len:]))
            flush_len = steady_len
        else:
            schedule = [int(p) for p in chunk_samples]
            if not schedule or any(p <= 0 for p in schedule):
                raise ValueError(f"Packet schedule must be non-empty positive ints, got {chunk_samples!r}.")
            pending = np.empty((0,), dtype=self.input_dtype)
            pos = 0
            step_idx = 0
            emitted_blocks = 0
            while pos < audio_len:
                pkt_len = schedule[step_idx % len(schedule)]
                step_idx += 1
                end = min(pos + pkt_len, audio_len)
                seg = audio_1d[pos:end]
                if pending.shape[0] > 0:
                    seg = np.concatenate([pending, seg], axis=0)
                if end == audio_len:
                    pending = seg
                    break
                aligned_len = (seg.shape[0] // hop_in) * hop_in
                if aligned_len >= self.min_chunk_samples:
                    _consume(self.step_chunk(seg[:aligned_len]))
                    emitted_blocks += 1
                    pending = seg[aligned_len:]
                else:
                    pending = seg
                pos = end

            if pending.shape[0] >= self.min_tail_samples(emitted_blocks):
                _consume(self.step_chunk(pending))

            flush_len = max(hop_in, (max(schedule) // hop_in) * hop_in)

        for flushed in self._iter_flush_lookahead(flush_len):
            _consume(flushed)
        tail_segments = postprocessor.finalize(audio_dur)
        if tail_segments:
            segments.extend(tail_segments)
        return {
            'probs': out_probs[:write_pos] if collect_probs else None,
            'segments': segments,
        }


def run_lookahead_stream_vad(
    model_path,
    audio_path=test_lookahead_stream_vad_audio,
    *,
    offline_vad_result=None,
):
    print('\n\n' + '=' * 70)
    print(
        'Start to run FireRedLookaheadStreamVAD (Lookahead + Lookback, '
        'Zero-Copy IOBinding) by ONNX Runtime.\n\nNow, loading the model...'
    )

    ort_session_D, model_metadata_D, config_D = load_firered_runtime(
        model_path,
        expected_task='lookahead_streaming_voice_activity_detection',
        expected_inputs=3,
        expected_outputs=3,
        postprocess_config=POSTPROCESS_CONFIGS['vad'],
    )
    print(f"\nUsable Providers: {ort_session_D.get_providers()}")

    lookahead_runner = LookaheadStreamVadZeroCopySession(
        ort_session_D,
        model_metadata_D,
        config_D,
    )
    if model_metadata_D.required_bool('dynamic_axes'):
        lookahead_chunk_ms = LOOKAHEAD_STREAM_CHUNK_MS
        lookahead_chunk_samples = int(
            round(config_D['IN_SAMPLE_RATE'] * lookahead_chunk_ms / 1000.0)
        )
    else:
        raise ValueError(
            'Lookahead-Stream-VAD needs variable-length tail chunks; '
            're-export it with a dynamic audio axis.'
        )
    hop_in_samples = int(
        round(config_D['HOP_LENGTH'] * config_D['IN_SAMPLE_RATE'] / config_D['MODEL_SAMPLE_RATE'])
    )
    if lookahead_chunk_samples <= 0 or lookahead_chunk_samples % hop_in_samples != 0:
        raise ValueError(
            f"Streaming chunk size ({lookahead_chunk_samples} samples) must be a positive "
            f"multiple of the hop size ({hop_in_samples} samples)."
        )

    print(f"  Unified cache shape: {list(lookahead_runner.cache_shape)} (zero-copy ping-pong)")
    print(
        f"  Receptive field: {model_metadata_D.required_int('total_lookback_frames')} "
        f"look-back frames + {lookahead_runner.total_lookahead_frames} look-ahead frames"
    )

    print(f"\nTest Input Audio: {audio_path}")
    audio_lh = np.array(
        AudioSegment.from_file(audio_path)
        .set_channels(1)
        .set_frame_rate(config_D['IN_SAMPLE_RATE'])
        .get_array_of_samples(),
        dtype=np.int16,
    )
    audio_lh = normalise_audio(
        audio_lh,
        lookahead_runner.input_dtype,
        config_D['NORMALIZE_TARGET_RMS'],
    )
    audio_lh_len = len(audio_lh)
    audio_lh_dur = audio_lh_len / config_D['IN_SAMPLE_RATE']
    expected_lh_frames = valid_frame_count(
        audio_lh_len,
        config_D['IN_SAMPLE_RATE'],
        config_D['MODEL_SAMPLE_RATE'],
        config_D['WINDOW_LENGTH'],
        config_D['HOP_LENGTH'],
    )

    # Pre-bind steady, flush, and optional EOF tail slots before timing
    lookahead_runner.reset()
    lookahead_runner.prepare_steady(lookahead_chunk_samples)
    lookahead_runner.prepare_flush(lookahead_chunk_samples)
    full_lh_blocks = audio_lh_len // lookahead_chunk_samples
    tail_lh_samples = audio_lh_len % lookahead_chunk_samples
    if (
        audio_lh_len >= lookahead_runner.window_in_samples
        and tail_lh_samples >= lookahead_runner.min_tail_samples(full_lh_blocks)
    ):
        lookahead_runner.io_for_length(tail_lh_samples)

    online_postprocessor = OnlineLookaheadVadPostprocessor(
        config_D['SMOOTH_WINDOW_SIZE'],
        config_D['SPEAKING_SCORE'],
        config_D['MIN_SPEECH_FRAME'],
        config_D['MAX_SPEECH_FRAME'],
        config_D['MIN_SILENCE_FRAME'],
        config_D['MERGE_SILENCE_FRAME'],
        config_D['EXTEND_SPEECH_FRAME'],
        config_D['OUTPUT_FRAME_SHIFT_S'],
        config_D['OUTPUT_FRAME_LENGTH_S'],
    )

    print("\nRunning FireRedLookaheadStreamVAD by ONNX Runtime (Zero-Copy IOBinding).")
    print(f"  Audio duration: {audio_lh_dur:.3f}s")
    print(f"  Chunk size: {lookahead_chunk_ms}ms ({lookahead_chunk_samples} samples)")

    start_time = time.time()
    stream_result = lookahead_runner.stream_utterance(
        audio_lh,
        lookahead_chunk_samples,
        postprocessor=online_postprocessor,
        collect_probs=True,
        reset_state=False,
    )
    end_time = time.time()

    all_lh_probs = stream_result['probs']
    lookahead_timestamps = stream_result['segments']

    print("Complete: 100.00%")
    print("\nLookahead-Stream-VAD Results:")
    print(f"  Audio duration: {audio_lh_dur:.3f}s")
    print(f"  Total frames: {len(all_lh_probs)} (expected: {expected_lh_frames})")
    if offline_vad_result is not None:
        all_vad_probs, vad_audio_len, vad_window_len = offline_vad_result
        if vad_audio_len <= vad_window_len and len(all_lh_probs) == len(all_vad_probs):
            max_prob_diff = (
                float(
                    np.max(
                        np.abs(
                            all_lh_probs.astype(np.float32, copy=False)
                            - all_vad_probs.astype(np.float32, copy=False)
                        )
                    )
                )
                if len(all_lh_probs)
                else 0.0
            )
            print(f"  Max abs probability diff vs non-streaming FireRedVAD: {max_prob_diff:.3e}")
    print(f"  Segments detected: {len(lookahead_timestamps)}")
    print("\n  Timestamps in Second:")
    for start_s, end_s in lookahead_timestamps:
        print(f"    {format_time(start_s)} --> {format_time(end_s)}")

    lookahead_vad_rtf = (end_time - start_time) / audio_lh_dur
    print(f"\nLookahead-Stream-VAD Process Complete.\n\nTime Cost: {end_time - start_time:.3f} Seconds")
    print(f"RTF: {lookahead_vad_rtf:.4f}")
    return lookahead_runner, lookahead_chunk_samples


# ═══════════════════════════════════════════════════════════════════════════════
# Lookahead-Stream-VAD parity against the PyTorch reference
# ═══════════════════════════════════════════════════════════════════════════════

def onnx_model_has_fp16_initializers(model_path):
    model = onnx.load(str(model_path), load_external_data=False)
    return any(
        item.data_type == onnx.TensorProto.FLOAT16 for item in model.graph.initializer
    )


def verify_lookahead_stream_pytorch_parity(runner, chunk_samples, model_path):
    """Check streamed Lookahead-Stream-VAD probabilities against the non-streaming PyTorch model."""
    import torch
    from Export_FireRedVAD import (
        DetectModel, FireRedVAD_ONNX, HOP_LENGTH, IN_SAMPLE_RATE, N_MELS, NFFT,
        PRE_EMPHASIZE, SAMPLE_RATE, WINDOW_LENGTH, WINDOW_TYPE, load_cmvn,
        model_path_lookahead_stream_vad,
    )

    if IN_SAMPLE_RATE != runner.in_sample_rate:
        raise ValueError(
            f'Exporter sample rate {IN_SAMPLE_RATE} differs from the ONNX model '
            f'sample rate {runner.in_sample_rate}.'
        )

    with torch.inference_mode():
        cmvn_means, cmvn_inv_std = load_cmvn(
            os.path.join(model_path_lookahead_stream_vad, "cmvn.ark")
        )
        detect_model = DetectModel.from_pretrained(
            model_path_lookahead_stream_vad, cmvn_means, cmvn_inv_std
        )
        reference_model = FireRedVAD_ONNX(
            detect_model=detect_model,
            nfft=NFFT,
            hop_length=HOP_LENGTH,
            win_length=WINDOW_LENGTH,
            n_mels=N_MELS,
            sample_rate=SAMPLE_RATE,
            pre_emphasis=PRE_EMPHASIZE,
            window_type=WINDOW_TYPE,
            in_sample_rate=IN_SAMPLE_RATE,
        ).eval()

        generator = np.random.default_rng(20261114)
        tolerance = 5e-2 if onnx_model_has_fp16_initializers(model_path) else 5e-5
        test_lengths = (
            runner.window_in_samples - 1,
            runner.window_in_samples,
            chunk_samples,
            chunk_samples + runner.min_chunk_samples - 1,
            chunk_samples + runner.min_chunk_samples,
            chunk_samples * 14 + int(round(IN_SAMPLE_RATE * 0.055)),
        )
        worst_diff = 0.0
        verified_frames = 0
        for test_len in test_lengths:
            if runner.input_dtype == np.int16:
                test_audio = generator.integers(-16384, 16384, size=(test_len,), dtype=np.int16)
            else:
                test_audio = generator.uniform(-0.5, 0.5, size=(test_len,)).astype(runner.input_dtype)
            stream_probs = runner.stream_utterance(test_audio, chunk_samples)['probs']
            if test_len < runner.window_in_samples:
                if stream_probs.shape != (0,):
                    raise RuntimeError(
                        f'Short audio len={test_len} expected 0 frames, got {stream_probs.shape}'
                    )
                continue
            reference_probs = (
                reference_model(torch.from_numpy(test_audio).view(1, 1, -1))
                .reshape(-1)
                .cpu()
                .numpy()
            )
            if stream_probs.shape != reference_probs.shape:
                raise RuntimeError(
                    f'Lookahead streaming frame count {stream_probs.shape} != '
                    f'non-streaming reference {reference_probs.shape} for len={test_len}'
                )
            max_diff = float(
                np.max(np.abs(stream_probs.astype(np.float32, copy=False) - reference_probs))
            )
            if max_diff > tolerance:
                raise RuntimeError(
                    f'Lookahead streaming PyTorch parity exceeded tolerance for len={test_len}: '
                    f'max_abs={max_diff:.3e} > {tolerance:.3e}'
                )
            worst_diff = max(worst_diff, max_diff)
            verified_frames += len(stream_probs)
    print(
        f'  Verified Lookahead-Stream-VAD parity vs PyTorch FireRedVAD across '
        f'{len(test_lengths)} EOF lengths: total_frames={verified_frames}, '
        f'worst_max_abs_diff={worst_diff:.3e}'
    )


def main(argv=None):
    arguments = parse_args(argv)
    pytorch_parity = bool(arguments.pytorch_parity or RUN_LOOKAHEAD_PYTORCH_PARITY)
    model_paths, enabled = resolve_cli_targets(
        arguments.model_path,
        run_vad=RUN_VAD,
        run_aed=RUN_AED,
        run_stream_vad=RUN_STREAM_VAD,
        run_lookahead_stream_vad=RUN_LOOKAHEAD_STREAM_VAD,
        pytorch_parity=pytorch_parity,
    )

    offline_vad_result = None
    if enabled['vad']:
        offline_vad_result = run_vad(model_paths['vad'], test_vad_audio)

    if enabled['aed']:
        run_aed(model_paths['aed'], test_aed_audio)

    if enabled['stream_vad']:
        run_stream_vad(model_paths['stream_vad'], test_stream_vad_audio)

    lookahead_runner = None
    lookahead_chunk_samples = None
    if enabled['lookahead_stream_vad']:
        lookahead_runner, lookahead_chunk_samples = run_lookahead_stream_vad(
            model_paths['lookahead_stream_vad'],
            test_lookahead_stream_vad_audio,
            offline_vad_result=offline_vad_result,
        )

    if pytorch_parity:
        print('\n\n' + '=' * 70)
        print('Start to verify FireRedLookaheadStreamVAD against PyTorch.')
        if lookahead_runner is None:
            ort_session_D, model_metadata_D, config_D = load_firered_runtime(
                model_paths['lookahead_stream_vad'],
                expected_task='lookahead_streaming_voice_activity_detection',
                expected_inputs=3,
                expected_outputs=3,
                postprocess_config=POSTPROCESS_CONFIGS['vad'],
            )
            lookahead_runner = LookaheadStreamVadZeroCopySession(
                ort_session_D, model_metadata_D, config_D
            )
            lookahead_chunk_samples = int(
                round(config_D['IN_SAMPLE_RATE'] * LOOKAHEAD_STREAM_CHUNK_MS / 1000.0)
            )
        verify_lookahead_stream_pytorch_parity(
            lookahead_runner,
            lookahead_chunk_samples,
            model_paths['lookahead_stream_vad'],
        )


if __name__ == '__main__':
    main()

