import gc
import math
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import onnx
from STFT_Process import STFT_Process

for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "vad_onnx_metadata.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
from vad_onnx_metadata import write_onnx_metadata


script_dir                      = Path(__file__).resolve().parent
download_path                   = Path.home() / "Downloads" / "FireRedVAD"                          # The FireRedVAD directory
model_path_vad                  = download_path / "VAD"                                               # The FireRedVAD VAD model directory (contains model.pth.tar and cmvn.ark).
model_path_aed                  = download_path / "AED"                                               # The FireRedVAD AED model directory (contains model.pth.tar and cmvn.ark).
model_path_stream_vad           = download_path / "Stream-VAD"                                        # The FireRedVAD Stream-VAD model directory (contains model.pth.tar and cmvn.ark).
model_path_lookahead_stream_vad = download_path / "VAD"                                               # The non-streaming VAD directory used to build Lookahead-Stream-VAD.
export_folder                   = script_dir / "FireRedVAD_ONNX"
onnx_model_vad                  = export_folder / "FireRedVAD.onnx"                                  # The exported VAD onnx model path.
onnx_model_aed                  = export_folder / "FireRedAED.onnx"                                  # The exported AED onnx model path.
onnx_model_stream_vad           = export_folder / "FireRedStreamVAD.onnx"                            # The exported Stream-VAD onnx model path.
onnx_model_lookahead_stream_vad = export_folder / "FireRedLookaheadStreamVAD.onnx"                  # The exported Lookahead-Stream-VAD onnx model path (distinct file, never overwrites old models).


# ─── ONNX Export Settings ─────────────────────────────────────────────────────
EXPORT_VAD = True                       # Export the non-streaming VAD model.
EXPORT_AED = True                       # Export the non-streaming AED model.
EXPORT_STREAM_VAD = True                # Export the legacy Stream-VAD model.
EXPORT_LOOKAHEAD_STREAM_VAD = True      # Export the Lookahead-Stream-VAD model (look-ahead + look-back).
DYNAMIC_AXES = False                     # Dynamic audio length; False exports a static INPUT_AUDIO_LENGTH graph.
OPSET = 20                              # ONNX opset version.
IN_AUDIO_DTYPE = 'F32'                  # ['F16', 'F32', 'INT16']; float inputs use normalized PCM in [-1, 1].

_INPUT_AUDIO_DTYPES = {
    'F16': (torch.float16, 'tensor(float16)'),
    'F32': (torch.float32, 'tensor(float)'),
    'INT16': (torch.int16, 'tensor(int16)'),
}
IN_AUDIO_DTYPE = IN_AUDIO_DTYPE.upper()
if IN_AUDIO_DTYPE not in _INPUT_AUDIO_DTYPES:
    raise ValueError(
        f"Unsupported IN_AUDIO_DTYPE={IN_AUDIO_DTYPE!r}; "
        f"expected one of {tuple(_INPUT_AUDIO_DTYPES)}."
    )
IN_TORCH_DTYPE, IN_ONNX_DTYPE = _INPUT_AUDIO_DTYPES[IN_AUDIO_DTYPE]
IN_METADATA_DTYPE = IN_ONNX_DTYPE.removeprefix('tensor(').removesuffix(')')


IN_SAMPLE_RATE = 16000                  # [8000, 16000, 22500, 24000, 44000, 48000]; It accepts various sample rates as input.
if IN_SAMPLE_RATE <= 0:
    raise ValueError('IN_SAMPLE_RATE must be positive.')

# ─── Audio & STFT Parameters (do not edit) ────────────────────────────────────
SAMPLE_RATE = 16000                     # The model native rate, do not edit the value.
N_MELS = 80                             # Mel filterbank bands.
NFFT = 400                              # FFT size (frame_length_ms * sample_rate / 1000).
HOP_LENGTH = 160                        # Samples between frames (frame_shift_ms * sample_rate / 1000).
WINDOW_LENGTH = 400                     # Window length in samples (frame_length_ms * sample_rate / 1000).
WINDOW_TYPE = 'povey'                   # Kaldi window: 'povey' = hann^0.85.
PRE_EMPHASIZE = 0.97                    # Pre-emphasis coefficient (Kaldi default).
INPUT_AUDIO_LENGTH = 16000              # Fixed input segment length for static export.

# ─── Stream-VAD Fixed Chunk ──────────────────────────────────────────────────
STREAM_CHUNK_MS = 200                   # [80, 160, 200] Fixed streaming chunk size (ms) for legacy Stream-VAD.
STREAM_CHUNK_SAMPLES = int(IN_SAMPLE_RATE * STREAM_CHUNK_MS / 1000)  # 3200 samples at 16 kHz (IN_SAMPLE_RATE).
LOOKAHEAD_STREAM_CHUNK_MS = 200         # [80, 160, 200] Default streaming chunk size (ms) for Lookahead-Stream-VAD.
LOOKAHEAD_STREAM_CHUNK_SAMPLES = int(IN_SAMPLE_RATE * LOOKAHEAD_STREAM_CHUNK_MS / 1000)

# ═══════════════════════════════════════════════════════════════════════════════
# CMVN Loader (reads Kaldi-format cmvn.ark)
# ═══════════════════════════════════════════════════════════════════════════════

def load_cmvn(cmvn_file):
    """
    Load Kaldi CMVN statistics from an ark file.
    Returns: (means, inverse_std_variances) as torch tensors of shape (dim,).
    """
    import kaldiio
    stats = torch.from_numpy(np.array(kaldiio.load_mat(cmvn_file), copy=True)).float()
    assert stats.shape[0] == 2
    dim = stats.shape[-1] - 1
    count = stats[0, dim]
    assert count >= 1
    floor = 1e-20
    means = torch.zeros(dim, dtype=torch.float32)
    inv_std = torch.zeros(dim, dtype=torch.float32)
    for d in range(dim):
        mean = stats[0, d] / count
        means[d] = mean
        variance = (stats[1, d] / count) - mean * mean
        if variance < floor:
            variance = floor
        inv_std[d] = 1.0 / math.sqrt(variance.item())
    return means, inv_std


def build_kaldi_mel_filterbank(n_fft, n_mels, sample_rate, low_freq=20.0, high_freq=0.0):
    """
    Build a Kaldi-compatible mel filterbank matrix.
    Kaldi mel scale: linear below 1000 Hz, logarithmic above.
    Returns: torch.Tensor of shape [n_mels, n_fft//2+1]
    """
    if high_freq <= 0:
        high_freq = sample_rate / 2.0 + high_freq

    def mel(f):
        """Kaldi mel scale (not HTK)."""
        if f < 1000.0:
            return f
        else:
            return 1000.0 + 1000.0 * math.log(f / 1000.0) / math.log(2.0)

    def inv_mel(m):
        """Inverse Kaldi mel scale."""
        if m < 1000.0:
            return m
        else:
            return 1000.0 * math.exp((m - 1000.0) * math.log(2.0) / 1000.0)

    num_fft_bins = n_fft // 2 + 1
    mel_low = mel(low_freq)
    mel_high = mel(high_freq)

    # Center frequencies of mel bins
    mel_centers = torch.linspace(mel_low, mel_high, n_mels + 2)
    hz_centers = torch.tensor([inv_mel(m.item()) for m in mel_centers], dtype=torch.float32)

    # FFT bin frequencies
    fft_freqs = torch.linspace(0, sample_rate / 2.0, num_fft_bins)

    # Build triangular filterbank
    filterbank = torch.zeros(n_mels, num_fft_bins, dtype=torch.float32)
    for i in range(n_mels):
        lower = hz_centers[i]
        center = hz_centers[i + 1]
        upper = hz_centers[i + 2]
        for j in range(num_fft_bins):
            freq = fft_freqs[j]
            if lower <= freq <= center and center > lower:
                filterbank[i, j] = (freq - lower) / (center - lower)
            elif center < freq <= upper and upper > center:
                filterbank[i, j] = (upper - freq) / (upper - center)

    return filterbank


# ═══════════════════════════════════════════════════════════════════════════════
# Optimized FSMN / DFSMN Model Components (Channel-First Conv1d Architecture)
#
# Optimizations applied:
#   - All Linear layers replaced with Conv1d(kernel_size=1) to keep data in
#     channel-first [N, C, T] format throughout, eliminating all internal permutes.
#   - Lookback filter uses left-only padding (F.pad + Conv1d(padding=0)) to
#     eliminate the post-conv slice operation.
#   - CMVN normalization fused into the first Conv1d layer weights at load time.
#   - Pre-emphasis computed via fixed Conv1d kernel (Pad + Conv = 2 ops total).
#   - Mel features stay in [N, n_mels, T] channel-first format (no permute needed).
#   - Single permute at the output only ([N, odim, T] -> [N, T, odim]).
# ═══════════════════════════════════════════════════════════════════════════════
def pack_fsmn_memory_kernel(lookback_weight, lookahead_weight, n1, s1, n2=0, s2=0):
    """Pack lookback, identity (+1), and lookahead taps into a minimal depthwise kernel."""
    left_context = (n1 - 1) * s1
    right_context = n2 * s2 if (lookahead_weight is not None and n2 > 0 and s2 > 0) else 0
    kernel_size = left_context + right_context + 1
    center = left_context
    packed = lookback_weight.new_zeros(lookback_weight.shape[0], 1, kernel_size)

    for tap in range(n1):
        offset = -left_context + tap * s1
        packed[:, :, center + offset] = lookback_weight[:, :, tap]

    packed[:, :, center] += 1.0
    if lookahead_weight is not None and n2 > 0 and s2 > 0:
        for tap in range(n2):
            offset = (tap + 1) * s2
            packed[:, :, center + offset] = lookahead_weight[:, :, tap]

    return packed


def _fuse_cmvn_into_first_conv(state_dict, cmvn_means, cmvn_inv_std):
    """Fuse CMVN shift/scale directly into dfsmn.fc1.0 Conv1d weights and bias."""
    if cmvn_means is None or cmvn_inv_std is None:
        return
    fc1_w_key = 'dfsmn.fc1.0.weight'  # [H, D, 1]
    fc1_b_key = 'dfsmn.fc1.0.bias'    # [H]
    W = state_dict[fc1_w_key]
    b = state_dict[fc1_b_key]
    means_scaled = cmvn_means * cmvn_inv_std
    state_dict[fc1_w_key] = W * cmvn_inv_std.view(1, -1, 1)
    state_dict[fc1_b_key] = b - torch.mv(W.squeeze(-1), means_scaled)


class FSMN(torch.nn.Module):
    """
    Channel-first FSMN layer. Input/output: [N, P, T].
    Uses minimal kernel size (left_context + right_context + 1) with explicit
    asymmetric padding folded into Conv1d pads=[left_context, right_context].
    """
    def __init__(self, P, N1, S1, N2=0, S2=0):
        super().__init__()
        self.N1 = N1
        self.S1 = S1
        self.N2 = N2
        self.S2 = S2
        self.left_context = (N1 - 1) * S1
        self.right_context = N2 * S2 if (N2 > 0 and S2 > 0) else 0
        kernel_size = self.left_context + self.right_context + 1
        self.memory_filter = torch.nn.Conv1d(
            in_channels=P, out_channels=P,
            kernel_size=kernel_size, stride=1,
            padding=0,
            groups=P, bias=False
        )

    def forward(self, x):
        """
        Args:
            x: [N, P, T] - channel-first
        Returns:
            memory: [N, P, T]
        """
        if self.left_context or self.right_context:
            x = torch.nn.functional.pad(x, (self.left_context, self.right_context))
        return self.memory_filter(x)


class DFSMNBlock(torch.nn.Module):
    """
    Channel-first DFSMN Block. All ops in [N, C, T] format (no permutes).
    Conv1d(kernel=1) replaces Linear for channel-first processing.
    """
    def __init__(self, H, P, N1, S1, N2=0, S2=0):
        super().__init__()
        self.fc1 = torch.nn.Sequential(
            torch.nn.Conv1d(P, H, 1, bias=True),
            torch.nn.ReLU()
        )
        self.fc2 = torch.nn.Conv1d(H, P, 1, bias=False)
        self.fsmn = FSMN(P, N1, S1, N2, S2)

    def forward(self, inputs):
        """
        Args:
            inputs: [N, P, T]
        Returns:
            output: [N, P, T]
        """
        h = self.fc1(inputs)
        p = self.fc2(h)
        memory = self.fsmn(p)
        return memory + inputs


class DFSMN(torch.nn.Module):
    """
    Channel-first DFSMN. All processing in [N, C, T] format.
    Conv1d(kernel=1) replaces Linear; no internal permutes.
    """
    def __init__(self, D, R, M, H, P, N1, S1, N2=0, S2=0):
        super().__init__()
        self.fc1 = torch.nn.Sequential(
            torch.nn.Conv1d(D, H, 1, bias=True),
            torch.nn.ReLU()
        )
        self.fc2 = torch.nn.Sequential(
            torch.nn.Conv1d(H, P, 1, bias=True),
            torch.nn.ReLU()
        )
        self.fsmn1 = FSMN(P, N1, S1, N2, S2)
        self.fsmns = torch.nn.ModuleList([
            DFSMNBlock(H, P, N1, S1, N2, S2) for _ in range(R - 1)
        ])
        dnn = [torch.nn.Conv1d(P, H, 1, bias=True), torch.nn.ReLU()]
        for _ in range(M - 1):
            dnn += [torch.nn.Conv1d(H, H, 1, bias=True), torch.nn.ReLU()]
        self.dnns = torch.nn.Sequential(*dnn)

    def forward(self, inputs):
        """
        Args:
            inputs: [N, D, T] - channel-first
        Returns:
            output: [N, H, T]
        """
        h = self.fc1(inputs)
        p = self.fc2(h)
        memory = self.fsmn1(p)
        for fsmn_block in self.fsmns:
            memory = fsmn_block(memory)
        return self.dnns(memory)


class DetectModel(torch.nn.Module):
    """
    Channel-first DetectModel. CMVN fused into first layer at load time.
    Input: [N, D, T], Output: [N, odim, T].
    """
    def __init__(self, args):
        super().__init__()
        self.dfsmn = DFSMN(
            args.idim, args.R, args.M, args.H, args.P,
            args.N1, args.S1, args.N2, args.S2
        )
        self.out = torch.nn.Conv1d(args.H, args.odim, 1)

    def forward(self, feat):
        """
        Args:
            feat: [N, D, T] - channel-first features (CMVN pre-fused into weights)
        Returns:
            probs: [N, odim, T] - sigmoid probabilities
        """
        x = self.dfsmn(feat)
        return torch.sigmoid(self.out(x))

    @classmethod
    def from_pretrained(cls, model_dir, cmvn_means=None, cmvn_inv_std=None):
        """
        Load pretrained weights and convert Linear->Conv1d format.
        Optionally fuse CMVN into the first layer weights.
        """
        model_path = os.path.join(model_dir, "model.pth.tar")
        package = torch.load(model_path, map_location='cpu', weights_only=False)
        model = cls(package["args"])

        new_state = migrate_checkpoint_state(model, package["model_state_dict"])
        _fuse_cmvn_into_first_conv(new_state, cmvn_means, cmvn_inv_std)

        model.load_state_dict(new_state, strict=True)
        model.eval()
        return model


# ═══════════════════════════════════════════════════════════════════════════════
# FireRedVAD Wrapper for ONNX Export
#
# Pre-emphasis and PCM scaling are folded into the immutable Conv1d STFT kernel
# (exact 401-tap kernel with left-only pad=[1, 0], zero dead trailing weights).
# CMVN is fused into model weights at load time (zero runtime ops).
# All channel-first [N, C, T] format throughout (no permute needed).
# ═══════════════════════════════════════════════════════════════════════════════

class FireRedLogMelFrontend(torch.nn.Module):
    def __init__(self, nfft, hop_length, win_length, n_mels, sample_rate,
                 pre_emphasis, window_type, in_sample_rate):
        super().__init__()
        input_scale = 32768.0 if IN_AUDIO_DTYPE != 'INT16' else 1.0
        self.hop_length = hop_length

        self.in_sample_rate_scale = in_sample_rate / float(sample_rate)
        self.model_rate_scale = 1.0 / self.in_sample_rate_scale
        self.resample_before = self.in_sample_rate_scale > 1.0
        self.resample_after = self.in_sample_rate_scale < 1.0

        stft = STFT_Process(
            model_type='stft_B',
            n_fft=nfft,
            win_length=win_length,
            hop_len=hop_length,
            window_type=window_type,
            center_pad=False,  # SNIP_EDGES=True → no center padding
            pad_mode='constant'
        )
        stft_kernel = stft.stft_kernel.detach()

        fbank = build_kaldi_mel_filterbank(
            n_fft=nfft, n_mels=n_mels, sample_rate=sample_rate,
            low_freq=20.0, high_freq=0.0
        )
        active_frequencies = torch.any(fbank != 0.0, dim=0)
        full_f_bins = nfft // 2 + 1
        real_kernel = stft_kernel[:full_f_bins][active_frequencies]
        imag_kernel = stft_kernel[full_f_bins:][active_frequencies]
        stft_kernel = torch.cat([real_kernel, imag_kernel], dim=0)
        fbank = fbank[:, active_frequencies]
        self.f_bins = int(active_frequencies.sum().item())

        self.fused_preemphasis = not self.resample_after
        if self.fused_preemphasis:
            frontend_kernel = stft_kernel.new_zeros(
                stft_kernel.shape[0], 1, nfft + 1
            )
            frontend_kernel[:, :, :nfft] = -pre_emphasis * stft_kernel
            frontend_kernel[:, :, 1:nfft + 1] += stft_kernel
            if input_scale != 1.0:
                frontend_kernel *= input_scale
            self.register_buffer('frontend_kernel', frontend_kernel)
        else:
            preemph_kernel = (
                torch.tensor([[[-pre_emphasis, 1.0]]], dtype=torch.float32)
                * input_scale
            )
            self.register_buffer('preemph_kernel', preemph_kernel)
            self.register_buffer('stft_kernel', stft_kernel.clone())

        self.register_buffer('fbank_conv', fbank.unsqueeze(-1))

    def forward(self, audio):
        audio = audio.float()

        if self.resample_before:
            audio = torch.nn.functional.interpolate(
                audio,
                scale_factor=self.model_rate_scale,
                mode='linear',
                align_corners=False
            )

        if self.fused_preemphasis:
            spectrum = torch.nn.functional.conv1d(
                torch.nn.functional.pad(audio, (1, 0)),
                self.frontend_kernel,
                stride=self.hop_length,
                padding=0,
            )
        else:
            audio = torch.nn.functional.conv1d(
                torch.nn.functional.pad(audio, (1, 0)),
                self.preemph_kernel,
                padding=0,
            )
            audio = torch.nn.functional.interpolate(
                audio,
                scale_factor=self.model_rate_scale,
                mode='linear',
                align_corners=False
            )
            spectrum = torch.nn.functional.conv1d(
                audio,
                self.stft_kernel,
                stride=self.hop_length,
                padding=0,
            )

        spectrum = spectrum * spectrum
        real_power, imag_power = torch.split(spectrum, self.f_bins, dim=1)
        power_spectrum = real_power + imag_power
        mel_features = torch.nn.functional.conv1d(power_spectrum, self.fbank_conv)
        return torch.clamp(mel_features, min=1e-07).log()


class FireRedVAD_ONNX(torch.nn.Module):
    """
    ONNX-exportable FireRedVAD/AED model with an optimized log-mel frontend.
    Input: configured F16/F32/INT16 audio [1, 1, audio_len]
    Output: probs [1, odim, signal_len]
    """
    def __init__(self, detect_model, nfft, hop_length, win_length, n_mels,
                 sample_rate, pre_emphasis, window_type, in_sample_rate=16000):
        super(FireRedVAD_ONNX, self).__init__()
        self.detect_model = detect_model
        self.frontend = FireRedLogMelFrontend(
            nfft,
            hop_length,
            win_length,
            n_mels,
            sample_rate,
            pre_emphasis,
            window_type,
            in_sample_rate,
        )

    def forward(self, audio):
        return self.detect_model(self.frontend(audio))


# ═══════════════════════════════════════════════════════════════════════════════
# Streaming FSMN / DFSMN (Channel-First with Cache, Optimized)
#
# Optimizations:
#   - All in [N, C, T] format (zero internal permutes)
#   - Cache concat + Conv1d(padding=0) outputs exactly T frames (no slice)
#   - Conv1d(kernel=1) replaces Linear
# ═══════════════════════════════════════════════════════════════════════════════

class FSMN_Streaming(torch.nn.Module):
    """
    Channel-first streaming FSMN with cache and folded identity (+1) tap.
    Cache prepend + Conv1d(padding=0) gives exact T output with zero runtime Add.
    """
    def __init__(self, P, N1, S1):
        super().__init__()
        self.N1 = N1
        self.S1 = S1
        self.lookback_padding = (N1 - 1) * S1
        self.memory_filter = torch.nn.Conv1d(
            in_channels=P, out_channels=P,
            kernel_size=N1, stride=1,
            padding=0, dilation=S1,
            groups=P, bias=False
        )

    def forward(self, x, cache):
        """
        Args:
            x: [1, P, T] - channel-first
            cache: [1, P, lookback_padding]
        Returns:
            memory: [1, P, T]
            x_with_cache: [1, P, lookback_padding + T]
        """
        x_with_cache = torch.cat([cache, x], dim=2)
        return self.memory_filter(x_with_cache), x_with_cache


class DFSMNBlock_Streaming(torch.nn.Module):
    """
    Channel-first streaming DFSMN Block with cache. No permutes.
    """
    def __init__(self, H, P, N1, S1):
        super().__init__()
        self.fc1 = torch.nn.Sequential(
            torch.nn.Conv1d(P, H, 1, bias=True),
            torch.nn.ReLU()
        )
        self.fc2 = torch.nn.Conv1d(H, P, 1, bias=False)
        self.fsmn = FSMN_Streaming(P, N1, S1)

    def forward(self, inputs, cache):
        """
        Args:
            inputs: [1, P, T]
            cache: [1, P, lookback_padding]
        Returns:
            output: [1, P, T]
            x_with_cache: [1, P, lookback_padding + T]
        """
        h = self.fc1(inputs)
        p = self.fc2(h)
        memory, x_with_cache = self.fsmn(p, cache)
        return memory + inputs, x_with_cache


class DFSMN_Streaming(torch.nn.Module):
    """
    Channel-first streaming DFSMN with batched cache unpack/repack.
    """
    def __init__(self, D, R, M, H, P, N1, S1):
        super().__init__()
        self.R = R
        self.P = P
        self.lookback_padding = (N1 - 1) * S1
        self.fc1 = torch.nn.Sequential(
            torch.nn.Conv1d(D, H, 1, bias=True),
            torch.nn.ReLU()
        )
        self.fc2 = torch.nn.Sequential(
            torch.nn.Conv1d(H, P, 1, bias=True),
            torch.nn.ReLU()
        )
        self.fsmn1 = FSMN_Streaming(P, N1, S1)
        self.fsmns = torch.nn.ModuleList([
            DFSMNBlock_Streaming(H, P, N1, S1) for _ in range(R - 1)
        ])
        dnn = [torch.nn.Conv1d(P, H, 1, bias=True), torch.nn.ReLU()]
        for _ in range(M - 1):
            dnn += [torch.nn.Conv1d(H, H, 1, bias=True), torch.nn.ReLU()]
        self.dnns = torch.nn.Sequential(*dnn)

    def forward(self, inputs, caches_in):
        """
        Args:
            inputs: [1, D, T] - channel-first
            caches_in: [R, 1, P, lookback_padding]
        Returns:
            output: [1, H, T]
            caches_out: [R, 1, P, lookback_padding]
        """
        cache_list = torch.split(
            caches_in.reshape(self.R, self.P, self.lookback_padding), 1, dim=0
        )
        h = self.fc1(inputs)
        p = self.fc2(h)
        memory, x0_with_cache = self.fsmn1(p, cache_list[0])
        x_with_caches = [x0_with_cache]

        for i, fsmn_block in enumerate(self.fsmns):
            memory, x_with_cache = fsmn_block(memory, cache_list[i + 1])
            x_with_caches.append(x_with_cache)

        output = self.dnns(memory)
        caches_out = (
            torch.cat(x_with_caches, dim=0)[:, :, -self.lookback_padding:]
            .reshape(self.R, 1, self.P, self.lookback_padding)
        )
        return output, caches_out


class DetectModel_Streaming(torch.nn.Module):
    """
    Channel-first streaming DetectModel with cache. CMVN fused into weights.
    """
    def __init__(self, args):
        super().__init__()
        self.dfsmn = DFSMN_Streaming(
            args.idim, args.R, args.M, args.H, args.P,
            args.N1, args.S1
        )
        self.out = torch.nn.Conv1d(args.H, args.odim, 1)
        self.R = args.R
        self.P = args.P
        self.lookback_padding = (args.N1 - 1) * args.S1

    def forward(self, feat, caches_in):
        """
        Args:
            feat: [1, D, T] - channel-first
            caches_in: [R, 1, P, lookback_padding]
        Returns:
            probs: [1, odim, T]
            caches_out: [R, 1, P, lookback_padding]
        """
        x, caches_out = self.dfsmn(feat, caches_in)
        return torch.sigmoid(self.out(x)), caches_out

    @classmethod
    def from_pretrained(cls, model_dir, cmvn_means=None, cmvn_inv_std=None):
        """
        Load pretrained weights, convert Linear->Conv1d, fold identity tap, fuse CMVN.
        """
        model_path = os.path.join(model_dir, "model.pth.tar")
        package = torch.load(model_path, map_location='cpu', weights_only=False)
        model = cls(package["args"])

        new_state = migrate_checkpoint_state(model, package["model_state_dict"])
        _fuse_cmvn_into_first_conv(new_state, cmvn_means, cmvn_inv_std)

        model.load_state_dict(new_state, strict=True)
        model.eval()
        return model


def migrate_checkpoint_state(model, original_state):
    """Convert the original Linear/FSMN checkpoint into export-optimized weights."""
    converted = {}
    consumed = set()

    for module_name, module in model.named_modules():
        if isinstance(module, (FSMN, FSMN_LookaheadStreaming)):
            prefix = f'{module_name}.' if module_name else ''
            lookback_key = prefix + 'lookback_filter.weight'
            lookahead_key = prefix + 'lookahead_filter.weight'
            memory_key = prefix + 'memory_filter.weight'
            lookahead_weight = (
                original_state[lookahead_key] if module.N2 > 0 else None
            )
            converted[memory_key] = pack_fsmn_memory_kernel(
                original_state[lookback_key],
                lookahead_weight,
                module.N1,
                module.S1,
                module.N2,
                module.S2,
            )
            consumed.add(lookback_key)
            if lookahead_weight is not None:
                consumed.add(lookahead_key)
        elif isinstance(module, FSMN_Streaming):
            prefix = f'{module_name}.' if module_name else ''
            lookback_key = prefix + 'lookback_filter.weight'
            memory_key = prefix + 'memory_filter.weight'
            packed = original_state[lookback_key].clone()
            packed[:, :, -1] += 1.0
            converted[memory_key] = packed
            consumed.add(lookback_key)

    for key, value in original_state.items():
        if key in consumed:
            continue
        if 'weight' in key and value.dim() == 2:
            converted[key] = value.unsqueeze(-1)
        else:
            converted[key] = value

    return converted


class FireRedStreamVAD_ONNX(torch.nn.Module):
    """
    ONNX-exportable FireRedVAD Streaming model using STFT_Process for the STFT stage.
    Input: configured F16/F32/INT16 audio [1, 1, audio_len],
           caches_in [R, 1, P, lookback_padding]
    Output: probs [1, 1, T], caches_out [R, 1, P, lookback_padding]

    Dynamic axis: audio dim=2 is dynamic because streaming chunk sizes vary.
    This only affects the Conv1d input length — no Shape/Gather/Range ops introduced.
    """
    def __init__(self, detect_model_streaming, nfft, hop_length, win_length,
                 n_mels, sample_rate, pre_emphasis, window_type, in_sample_rate=16000):
        super(FireRedStreamVAD_ONNX, self).__init__()
        self.detect_model = detect_model_streaming
        self.frontend = FireRedLogMelFrontend(
            nfft,
            hop_length,
            win_length,
            n_mels,
            sample_rate,
            pre_emphasis,
            window_type,
            in_sample_rate,
        )

    def forward(self, audio, caches_in):
        """
        Args:
            audio: [1, 1, audio_len] configured F16/F32/INT16 tensor
            caches_in: [R, 1, P, lookback_padding] float32 tensor
        Returns:
            probs: [1, 1, T] float32 tensor
            caches_out: [R, 1, P, lookback_padding] float32 tensor
        """
        return self.detect_model(self.frontend(audio), caches_in)


# ═══════════════════════════════════════════════════════════════════════════════
# Export Process
# ═══════════════════════════════════════════════════════════════════════════════

def build_firered_metadata(model_type):
    if model_type == 'vad':
        model_name = 'FireRedVAD'
        task = 'voice_activity_detection'
        dynamic_axes = DYNAMIC_AXES
        input_audio_length = INPUT_AUDIO_LENGTH
        extra = {}
    elif model_type == 'aed':
        model_name = 'FireRedAED'
        task = 'audio_event_detection'
        dynamic_axes = DYNAMIC_AXES
        input_audio_length = INPUT_AUDIO_LENGTH
        extra = {
            'event_labels': ('speech', 'singing', 'music'),
        }
    elif model_type == 'stream_vad':
        model_name = 'FireRedStreamVAD'
        task = 'streaming_voice_activity_detection'
        dynamic_axes = True
        input_audio_length = STREAM_CHUNK_SAMPLES
        extra = {}
    else:
        raise ValueError(f'Unsupported FireRed model type: {model_type!r}')

    return {
        'vad_metadata_version': 1,
        'producer': Path(__file__).name,
        'model_name': model_name,
        'task': task,
        'model_family': 'fireredvad_dfsmn',
        'dynamic_axes': dynamic_axes,
        'opset': OPSET,
        'input_audio_dtype': IN_METADATA_DTYPE,
        'input_sample_rate': IN_SAMPLE_RATE,
        'model_sample_rate': SAMPLE_RATE,
        'input_audio_length': input_audio_length,
        'output_frame_shift_seconds': HOP_LENGTH / SAMPLE_RATE,
        'output_frame_length_seconds': WINDOW_LENGTH / SAMPLE_RATE,
        'window_length_samples': WINDOW_LENGTH,
        'hop_length_samples': HOP_LENGTH,
        **extra,
    }


def finalize_export(staged_raw_path, final_path, metadata, static_dims):
    """Embed metadata, pin static output dims ({output: {axis: size}}), validate, and publish the raw ONNX."""
    write_onnx_metadata(staged_raw_path, metadata)
    raw_model = onnx.load(staged_raw_path, load_external_data=True)
    for output_info in raw_model.graph.output:
        for axis, size in static_dims.get(output_info.name, {}).items():
            dim_proto = output_info.type.tensor_type.shape.dim[axis]
            dim_proto.ClearField('dim_param')
            dim_proto.dim_value = int(size)
    raw_model = onnx.shape_inference.infer_shapes(raw_model, check_type=True, strict_mode=True)
    onnx.checker.check_model(raw_model)
    if not raw_model.metadata_props:
        raise RuntimeError(f'Embedded metadata is missing from {staged_raw_path}.')
    onnx.save(raw_model, staged_raw_path, save_as_external_data=False)
    del raw_model
    gc.collect()

    os.replace(staged_raw_path, final_path)
    print(f'Exported ONNX model: {final_path}')


def export_model(model_path, final_path, model_type='vad'):
    """Export a FireRedVAD or FireRedAED model to ONNX (static graph, fused pre-emphasis+STFT)."""
    print(f'\nExport {model_type.upper()} start ...')

    with tempfile.TemporaryDirectory(
        prefix=f'firered_{model_type}_raw_',
        dir=export_folder,
    ) as directory, torch.inference_mode():
        staged_raw_path = Path(directory) / f'{Path(final_path).stem}_raw.onnx'
        # Load CMVN
        cmvn_file = os.path.join(model_path, "cmvn.ark")
        cmvn_means, cmvn_inv_std = load_cmvn(cmvn_file)

        # Load DetectModel with CMVN fused into first layer weights
        detect_model = DetectModel.from_pretrained(
            model_path, cmvn_means=cmvn_means, cmvn_inv_std=cmvn_inv_std
        )

        # Build the optimized export wrapper (fused pre-emphasis + STFT)
        model = FireRedVAD_ONNX(
            detect_model=detect_model,
            nfft=NFFT,
            hop_length=HOP_LENGTH,
            win_length=WINDOW_LENGTH,
            n_mels=N_MELS,
            sample_rate=SAMPLE_RATE,
            pre_emphasis=PRE_EMPHASIZE,
            window_type=WINDOW_TYPE,
            in_sample_rate=IN_SAMPLE_RATE
        ).eval()

        # Fixed input shape for static graph
        audio = torch.ones((1, 1, INPUT_AUDIO_LENGTH), dtype=IN_TORCH_DTYPE)
        static_frames = None if DYNAMIC_AXES else int(model(audio).shape[-1])

        output_names = ['probs']
        dynamic_axes_dict = {
            'audio': {2: 'audio_len'},
            'probs': {2: 'signal_len'}
        } if DYNAMIC_AXES else None

        # Export to ONNX (static graph by default)
        torch.onnx.export(
            model,
            (audio,),
            staged_raw_path,
            input_names=['audio'],
            output_names=output_names,
            export_params=True,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes_dict,
            opset_version=OPSET,
            training=torch.onnx.TrainingMode.EVAL,
            keep_initializers_as_inputs=False,
            dynamo=False
        )
        del model
        del detect_model
        del audio
        gc.collect()

        static_dims = {'probs': {0: 1}}
        if static_frames is not None:
            static_dims['probs'][2] = static_frames
        finalize_export(
            staged_raw_path,
            final_path,
            build_firered_metadata(model_type),
            static_dims,
        )
    print(f'Export {model_type.upper()} done!')


def export_stream_vad_model(model_path, final_path):
    """Export a FireRedVAD Stream-VAD model to ONNX with cache input/output."""
    print(f'\nExport STREAM-VAD start ...')

    with tempfile.TemporaryDirectory(
        prefix='firered_stream_vad_raw_',
        dir=export_folder,
    ) as directory, torch.inference_mode():
        staged_raw_path = Path(directory) / f'{Path(final_path).stem}_raw.onnx'
        # Load CMVN
        cmvn_file = os.path.join(model_path, "cmvn.ark")
        cmvn_means, cmvn_inv_std = load_cmvn(cmvn_file)

        # Load DetectModel in streaming mode with CMVN fused into first layer
        detect_model = DetectModel_Streaming.from_pretrained(
            model_path, cmvn_means=cmvn_means, cmvn_inv_std=cmvn_inv_std
        )
        R = detect_model.R
        P = detect_model.P
        lookback_padding = detect_model.lookback_padding

        # Build the streaming export wrapper (fused pre-emphasis + STFT)
        model = FireRedStreamVAD_ONNX(
            detect_model_streaming=detect_model,
            nfft=NFFT,
            hop_length=HOP_LENGTH,
            win_length=WINDOW_LENGTH,
            n_mels=N_MELS,
            sample_rate=SAMPLE_RATE,
            pre_emphasis=PRE_EMPHASIZE,
            window_type=WINDOW_TYPE,
            in_sample_rate=IN_SAMPLE_RATE
        ).eval()

        # Fixed chunk size + zero-initialized caches
        audio = torch.ones((1, 1, STREAM_CHUNK_SAMPLES), dtype=IN_TORCH_DTYPE)
        caches_in = torch.zeros((R, 1, P, lookback_padding), dtype=torch.float32)

        print(f'  Model info: R={R}, P={P}, lookback_padding={lookback_padding}')
        print(f'  Cache shape: [{R}, 1, {P}, {lookback_padding}]')
        print(f'  Chunk size: {STREAM_CHUNK_SAMPLES} samples ({STREAM_CHUNK_MS}ms)')

        # Stream-VAD uses dynamic audio axis because chunk sizes vary at runtime.
        # Cache dimensions are static (fixed model architecture).
        dynamic_axes_dict = {
            'audio': {2: 'audio_len'},
            'probs': {2: 'signal_len'}
        }

        # Export to ONNX
        torch.onnx.export(
            model,
            (audio, caches_in),
            staged_raw_path,
            input_names=['audio', 'caches_in'],
            output_names=['probs', 'caches_out'],
            export_params=True,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes_dict,
            opset_version=OPSET,
            training=torch.onnx.TrainingMode.EVAL,
            keep_initializers_as_inputs=False,
            dynamo=False
        )
        del model
        del detect_model
        del audio
        del caches_in
        gc.collect()

        finalize_export(
            staged_raw_path,
            final_path,
            build_firered_metadata('stream_vad'),
            {'probs': {0: 1}},
        )
    print(f'Export STREAM-VAD done!')
    return R, P, lookback_padding


# ═══════════════════════════════════════════════════════════════════════════════
# Main: Export (run Optimize_ONNX.py afterwards to optimize the exported models)
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    export_folder.mkdir(parents=True, exist_ok=True)

    if EXPORT_VAD:
        export_model(
            model_path_vad,
            onnx_model_vad,
            model_type='vad',
        )
    if EXPORT_AED:
        export_model(
            model_path_aed,
            onnx_model_aed,
            model_type='aed',
        )
    if EXPORT_STREAM_VAD:
        export_stream_vad_model(
            model_path_stream_vad,
            onnx_model_stream_vad,
        )
    if EXPORT_LOOKAHEAD_STREAM_VAD:
        export_lookahead_stream_vad_model(
            model_path_lookahead_stream_vad,
            onnx_model_lookahead_stream_vad,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Lookahead + Lookback Zero-Redundancy Streaming FireRedVAD
#
# Architectural design (derived from the non-streaming FireRedVAD checkpoint):
#   1. Bidirectional causal delay-line decomposition:
#      Each non-streaming FSMN layer uses N1 look-back taps (left_context =
#      (N1 - 1) * S1 = 19 frames) and N2 look-ahead taps (right_context =
#      N2 * S2 = 20 frames). By buffering left_context + right_context = 39
#      frames of projection p per layer and delaying each residual branch by
#      right_context = 20 frames, every Conv1d(k=1) and depthwise FSMN
#      Conv1d(k=40, padding=0) evaluates each new frame ONCE—eliminating all
#      sliding-window recomputation while matching non-streaming probabilities.
#   2. Exact cross-chunk STFT + pre-emphasis continuity:
#      A static 321-sample audio overlap cache ((NFFT - 1) // HOP * HOP + 1)
#      preserves the 1-sample pre-emphasis state and STFT window tail across
#      chunk boundaries without losing boundary frames.
#   3. Minimal pre-projection validity masking:
#      Only projections p_k are gated by shifted validity masks v_k (since fc1
#      carries bias); post-FSMN masks are algebraically redundant because each
#      residual branch delays by the exact same 20 frames as v_{k+1}. FSMN and
#      residual cache tails are extracted via two batched Slice operations.
#   4. Unified static state tensor for zero-copy IOBinding:
#      All recurrent buffers are packed into one static float32 tensor
#      caches_in / caches_out of shape [1, 1, total_cache_elements] so ONNX
#      Runtime IOBinding can ping-pong caches_out -> caches_in with zero copy.
# ═══════════════════════════════════════════════════════════════════════════════


class FSMN_LookaheadStreaming(torch.nn.Module):
    """Causalized look-back + look-ahead FSMN with exact T-frame output per chunk."""

    def __init__(self, P, N1, S1, N2, S2):
        super().__init__()
        if N2 <= 0 or S2 <= 0:
            raise ValueError(
                f"FSMN_LookaheadStreaming requires positive lookahead (N2={N2}, S2={S2})."
            )
        self.N1 = N1
        self.S1 = S1
        self.N2 = N2
        self.S2 = S2
        self.left_context = (N1 - 1) * S1
        self.right_context = N2 * S2
        self.cache_len = self.left_context + self.right_context
        kernel_size = self.cache_len + 1
        self.memory_filter = torch.nn.Conv1d(
            in_channels=P,
            out_channels=P,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            groups=P,
            bias=False,
        )

    def forward(self, x, cache_in):
        x_with_cache = torch.cat([cache_in, x], dim=2)
        return self.memory_filter(x_with_cache), x_with_cache


class DFSMNBlock_LookaheadStreaming(torch.nn.Module):
    """Streaming bidirectional DFSMN block with aligned residual delay line."""

    def __init__(self, H, P, N1, S1, N2, S2):
        super().__init__()
        self.fc1 = torch.nn.Sequential(
            torch.nn.Conv1d(P, H, 1, bias=True),
            torch.nn.ReLU(),
        )
        self.fc2 = torch.nn.Conv1d(H, P, 1, bias=False)
        self.fsmn = FSMN_LookaheadStreaming(P, N1, S1, N2, S2)
        self.right_context = self.fsmn.right_context

    def forward(self, inputs, fsmn_cache_in, res_cache_in, valid_in):
        h = self.fc1(inputs)
        p = self.fc2(h) * valid_in
        memory, x_with_cache = self.fsmn(p, fsmn_cache_in)
        res_cat = torch.cat([res_cache_in, inputs], dim=2)
        output = memory + res_cat[:, :, :-self.right_context]
        return output, x_with_cache, res_cat


class DFSMN_LookaheadStreaming(torch.nn.Module):
    """Multi-layer streaming DFSMN preserving full look-back and look-ahead context."""

    def __init__(self, D, R, M, H, P, N1, S1, N2, S2):
        super().__init__()
        self.R = R
        self.P = P
        self.left_context = (N1 - 1) * S1
        self.right_context = N2 * S2
        self.fsmn_cache_len = self.left_context + self.right_context
        self.total_lookahead = R * self.right_context

        self.fc1 = torch.nn.Sequential(
            torch.nn.Conv1d(D, H, 1, bias=True),
            torch.nn.ReLU(),
        )
        self.fc2 = torch.nn.Sequential(
            torch.nn.Conv1d(H, P, 1, bias=True),
            torch.nn.ReLU(),
        )
        self.fsmn1 = FSMN_LookaheadStreaming(P, N1, S1, N2, S2)
        self.fsmns = torch.nn.ModuleList([
            DFSMNBlock_LookaheadStreaming(H, P, N1, S1, N2, S2)
            for _ in range(R - 1)
        ])
        dnn = [torch.nn.Conv1d(P, H, 1, bias=True), torch.nn.ReLU()]
        for _ in range(M - 1):
            dnn += [torch.nn.Conv1d(H, H, 1, bias=True), torch.nn.ReLU()]
        self.dnns = torch.nn.Sequential(*dnn)

    def forward(self, feat, v0, valid_cache_in, fsmn_caches_in, res_caches_in):
        v_line = torch.cat([valid_cache_in, v0], dim=2)
        valid_cache_out = v_line[:, :, -self.total_lookahead:]
        valid_mask = v_line[:, :, :-self.total_lookahead]

        p0 = self.fc2(self.fc1(feat)) * v0
        memory, x0_with_cache = self.fsmn1(p0, fsmn_caches_in[0])

        fsmn_x_cats = [x0_with_cache]
        res_cats = []
        for idx, block in enumerate(self.fsmns):
            start = self.total_lookahead - (idx + 1) * self.right_context
            end = -(idx + 1) * self.right_context
            v_cur = v_line[:, :, start:end]
            memory, x_cat, r_cat = block(
                memory,
                fsmn_caches_in[idx + 1],
                res_caches_in[idx],
                v_cur,
            )
            fsmn_x_cats.append(x_cat)
            res_cats.append(r_cat)

        fsmn_caches_out = torch.cat(fsmn_x_cats, dim=0)[:, :, -self.fsmn_cache_len:]
        res_caches_out = torch.cat(res_cats, dim=0)[:, :, -self.right_context:]
        return self.dnns(memory), valid_cache_out, valid_mask, fsmn_caches_out, res_caches_out


class DetectModel_LookaheadStreaming(torch.nn.Module):
    """Streaming DetectModel loaded from the non-streaming FireRedVAD checkpoint."""

    def __init__(self, args):
        super().__init__()
        self.dfsmn = DFSMN_LookaheadStreaming(
            args.idim,
            args.R,
            args.M,
            args.H,
            args.P,
            args.N1,
            args.S1,
            args.N2,
            args.S2,
        )
        self.out = torch.nn.Conv1d(args.H, args.odim, 1)
        self.R = args.R
        self.P = args.P
        self.N1 = args.N1
        self.S1 = args.S1
        self.N2 = args.N2
        self.S2 = args.S2
        self.left_context = self.dfsmn.left_context
        self.right_context = self.dfsmn.right_context
        self.fsmn_cache_len = self.dfsmn.fsmn_cache_len
        self.total_lookahead = self.dfsmn.total_lookahead

    def forward(self, feat, v0, valid_cache_in, fsmn_caches_in, res_caches_in):
        x, valid_cache_out, valid_mask, fsmn_caches_out, res_caches_out = self.dfsmn(
            feat, v0, valid_cache_in, fsmn_caches_in, res_caches_in
        )
        return (
            torch.sigmoid(self.out(x)),
            valid_cache_out,
            valid_mask,
            fsmn_caches_out,
            res_caches_out,
        )

    @classmethod
    def from_pretrained(cls, model_dir, cmvn_means=None, cmvn_inv_std=None):
        model_path = os.path.join(model_dir, "model.pth.tar")
        package = torch.load(model_path, map_location='cpu', weights_only=False)
        model = cls(package["args"])
        converted = migrate_checkpoint_state(model, package["model_state_dict"])
        _fuse_cmvn_into_first_conv(converted, cmvn_means, cmvn_inv_std)
        model.load_state_dict(converted, strict=True)
        model.eval()
        return model


class FireRedLookaheadStreamFrontend(torch.nn.Module):
    """Stateful streaming log-mel frontend with exact cross-chunk STFT continuity."""

    def __init__(self, nfft, hop_length, win_length, n_mels, sample_rate,
                 pre_emphasis, window_type, in_sample_rate):
        super().__init__()
        self.nfft = nfft
        self.hop_length = hop_length
        self.warmup_frames = (nfft - 1) // hop_length
        self.audio_cache_samples = self.warmup_frames * hop_length + 1

        input_scale = 32768.0 if IN_AUDIO_DTYPE != 'INT16' else 1.0
        self.in_sample_rate_scale = in_sample_rate / float(sample_rate)
        self.model_rate_scale = 1.0 / self.in_sample_rate_scale
        self.resample_before = self.in_sample_rate_scale > 1.0
        self.resample_after = self.in_sample_rate_scale < 1.0

        stft = STFT_Process(
            model_type='stft_B',
            n_fft=nfft,
            win_length=win_length,
            hop_len=hop_length,
            window_type=window_type,
            center_pad=False,
            pad_mode='constant',
        )
        stft_kernel = stft.stft_kernel.detach()

        fbank = build_kaldi_mel_filterbank(
            n_fft=nfft,
            n_mels=n_mels,
            sample_rate=sample_rate,
            low_freq=20.0,
            high_freq=0.0,
        )
        active_frequencies = torch.any(fbank != 0.0, dim=0)
        full_f_bins = nfft // 2 + 1
        real_kernel = stft_kernel[:full_f_bins][active_frequencies]
        imag_kernel = stft_kernel[full_f_bins:][active_frequencies]
        stft_kernel = torch.cat([real_kernel, imag_kernel], dim=0)
        fbank = fbank[:, active_frequencies]
        self.f_bins = int(active_frequencies.sum().item())

        self.fused_preemphasis = not self.resample_after
        if self.fused_preemphasis:
            frontend_kernel = stft_kernel.new_zeros(
                stft_kernel.shape[0], 1, nfft + 1
            )
            frontend_kernel[:, :, :nfft] = -pre_emphasis * stft_kernel
            frontend_kernel[:, :, 1:nfft + 1] += stft_kernel
            if input_scale != 1.0:
                frontend_kernel *= input_scale
            self.register_buffer('frontend_kernel', frontend_kernel)
        else:
            preemph_kernel = (
                torch.tensor([[[-pre_emphasis, 1.0]]], dtype=torch.float32)
                * input_scale
            )
            self.register_buffer('preemph_kernel', preemph_kernel)
            self.register_buffer('stft_kernel', stft_kernel.clone())

        self.register_buffer('fbank_conv', fbank.unsqueeze(-1))

    def forward(self, audio, audio_cache_in):
        audio = audio.float()
        if self.resample_before:
            audio = torch.nn.functional.interpolate(
                audio,
                scale_factor=self.model_rate_scale,
                mode='linear',
                align_corners=False,
            )

        if self.fused_preemphasis:
            wav = torch.cat([audio_cache_in, audio], dim=2)
            audio_cache_out = wav[:, :, -self.audio_cache_samples:]
            spectrum = torch.nn.functional.conv1d(
                wav,
                self.frontend_kernel,
                stride=self.hop_length,
                padding=0,
            )
        else:
            pre_cache_in = audio_cache_in[:, :, :1]
            stft_cache_in = audio_cache_in[:, :, 1:]
            pre_wav = torch.cat([pre_cache_in, audio], dim=2)
            pre_cache_out = pre_wav[:, :, -1:]
            audio_pre = torch.nn.functional.conv1d(
                pre_wav,
                self.preemph_kernel,
                padding=0,
            )
            audio_16k = torch.nn.functional.interpolate(
                audio_pre,
                scale_factor=self.model_rate_scale,
                mode='linear',
                align_corners=False,
            )
            wav = torch.cat([stft_cache_in, audio_16k], dim=2)
            stft_cache_out = wav[:, :, -(self.audio_cache_samples - 1):]
            audio_cache_out = torch.cat([pre_cache_out, stft_cache_out], dim=2)
            spectrum = torch.nn.functional.conv1d(
                wav,
                self.stft_kernel,
                stride=self.hop_length,
                padding=0,
            )

        spectrum = spectrum * spectrum
        real_power, imag_power = torch.split(spectrum, self.f_bins, dim=1)
        power_spectrum = real_power + imag_power
        mel_features = torch.nn.functional.conv1d(power_spectrum, self.fbank_conv)
        return torch.clamp(mel_features, min=1e-07).log(), audio_cache_out


class FireRedLookaheadStreamVAD_ONNX(torch.nn.Module):
    """
    ONNX-exportable streaming FireRedVAD with full look-ahead and look-back.

    Inputs:
        audio:      [1, 1, audio_len] configured F16/F32/INT16 waveform chunk
        caches_in:  [1, 1, total_cache_elements] float32 unified recurrent state
        flush:      [1] float32 (0.0 for live audio chunks, 1.0 to flush lookahead)
    Outputs:
        probs:      [1, 1, signal_len] float32 speech probabilities
        caches_out: [1, 1, total_cache_elements] float32 updated recurrent state
        valid_mask: [1, 1, signal_len] float32 (1.0 where probs is finalized)
    """

    def __init__(self, detect_model, nfft, hop_length, win_length, n_mels,
                 sample_rate, pre_emphasis, window_type, in_sample_rate=16000):
        super().__init__()
        self.detect_model = detect_model
        self.frontend = FireRedLookaheadStreamFrontend(
            nfft,
            hop_length,
            win_length,
            n_mels,
            sample_rate,
            pre_emphasis,
            window_type,
            in_sample_rate,
        )
        self.audio_cache_samples = self.frontend.audio_cache_samples
        self.warmup_frames = self.frontend.warmup_frames
        self.total_lookahead = detect_model.total_lookahead
        self.R = detect_model.R
        self.P = detect_model.P
        self.fsmn_cache_len = detect_model.fsmn_cache_len
        self.right_context = detect_model.right_context
        self.fsmn_flat_size = self.R * self.P * self.fsmn_cache_len
        self.res_flat_size = (self.R - 1) * self.P * self.right_context
        self.split_sizes = [
            self.audio_cache_samples,
            self.warmup_frames,
            self.total_lookahead,
            self.fsmn_flat_size,
            self.res_flat_size,
        ]
        self.total_cache_elements = sum(self.split_sizes)

    def forward(self, audio, caches_in, flush):
        (
            audio_cache_in,
            warmup_cache_in,
            valid_cache_in,
            fsmn_flat_in,
            res_flat_in,
        ) = torch.split(caches_in, self.split_sizes, dim=2)

        fsmn_caches_in = torch.split(
            fsmn_flat_in.reshape(self.R, self.P, self.fsmn_cache_len), 1, dim=0
        )
        res_caches_in = torch.split(
            res_flat_in.reshape(self.R - 1, self.P, self.right_context), 1, dim=0
        )

        mel, audio_cache_out = self.frontend(audio, audio_cache_in)

        ones_t = torch.clamp(mel[:, :1, :], min=1.0, max=1.0)
        u_cat = torch.cat([warmup_cache_in, ones_t], dim=2) * (1.0 - flush)
        warmup_cache_out = u_cat[:, :, -self.warmup_frames:]
        v0 = u_cat[:, :, :-self.warmup_frames]

        (
            probs,
            valid_cache_out,
            valid_mask,
            fsmn_caches_out,
            res_caches_out,
        ) = self.detect_model(
            mel, v0, valid_cache_in, fsmn_caches_in, res_caches_in
        )

        caches_out = torch.cat(
            [
                audio_cache_out,
                warmup_cache_out,
                valid_cache_out,
                fsmn_caches_out.reshape(1, 1, self.fsmn_flat_size),
                res_caches_out.reshape(1, 1, self.res_flat_size),
            ],
            dim=2,
        )
        return probs, caches_out, valid_mask


def build_lookahead_stream_metadata(wrapper_model):
    det = wrapper_model.detect_model
    return {
        'vad_metadata_version': 1,
        'producer': Path(__file__).name,
        'model_name': 'FireRedLookaheadStreamVAD',
        'task': 'lookahead_streaming_voice_activity_detection',
        'model_family': 'fireredvad_dfsmn',
        'dynamic_axes': True,
        'opset': OPSET,
        'input_audio_dtype': IN_METADATA_DTYPE,
        'input_sample_rate': IN_SAMPLE_RATE,
        'model_sample_rate': SAMPLE_RATE,
        'input_audio_length': LOOKAHEAD_STREAM_CHUNK_SAMPLES,
        'output_frame_shift_seconds': HOP_LENGTH / SAMPLE_RATE,
        'output_frame_length_seconds': WINDOW_LENGTH / SAMPLE_RATE,
        'window_length_samples': WINDOW_LENGTH,
        'hop_length_samples': HOP_LENGTH,
        'lookback_frames_per_layer': det.left_context,
        'lookahead_frames_per_layer': det.right_context,
        'total_lookback_frames': det.R * det.left_context,
        'total_lookahead_frames': det.total_lookahead,
        'frontend_warmup_frames': wrapper_model.warmup_frames,
        'pipeline_delay_frames': wrapper_model.warmup_frames + det.total_lookahead,
        'audio_cache_samples': wrapper_model.audio_cache_samples,
        'total_cache_elements': wrapper_model.total_cache_elements,
    }


def export_lookahead_stream_vad_model(model_path, final_path):
    """Export the non-streaming FireRedVAD architecture as a zero-redundancy streaming ONNX model."""
    resolved_final = Path(final_path).resolve()
    protected_legacy_paths = {
        Path(onnx_model_vad).resolve(),
        Path(onnx_model_aed).resolve(),
        Path(onnx_model_stream_vad).resolve(),
    }
    if resolved_final in protected_legacy_paths:
        raise ValueError(
            f'Refusing to overwrite legacy ONNX model path: {resolved_final}. '
            f'Please set onnx_model_lookahead_stream_vad to a distinct file path.'
        )

    print('\nExport LOOKAHEAD-STREAM-VAD start ...')

    with tempfile.TemporaryDirectory(
        prefix='firered_lookahead_stream_vad_raw_',
        dir=export_folder,
    ) as directory, torch.inference_mode():
        staged_raw_path = Path(directory) / f'{Path(final_path).stem}_raw.onnx'
        cmvn_file = os.path.join(model_path, "cmvn.ark")
        cmvn_means, cmvn_inv_std = load_cmvn(cmvn_file)

        detect_model = DetectModel_LookaheadStreaming.from_pretrained(
            model_path,
            cmvn_means=cmvn_means,
            cmvn_inv_std=cmvn_inv_std,
        )
        model = FireRedLookaheadStreamVAD_ONNX(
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

        total_cache_elements = model.total_cache_elements
        pipeline_delay = model.warmup_frames + detect_model.total_lookahead
        metadata = build_lookahead_stream_metadata(model)

        audio = torch.ones((1, 1, LOOKAHEAD_STREAM_CHUNK_SAMPLES), dtype=IN_TORCH_DTYPE)
        caches_in = torch.zeros((1, 1, total_cache_elements), dtype=torch.float32)
        flush = torch.zeros((1,), dtype=torch.float32)

        print(
            f'  Model info: R={detect_model.R}, P={detect_model.P}, '
            f'lookback={detect_model.left_context}/layer, '
            f'lookahead={detect_model.right_context}/layer '
            f'(total delay={pipeline_delay} frames)'
        )
        print(f'  Unified cache shape: [1, 1, {total_cache_elements}]')
        print(
            f'  Chunk size: {LOOKAHEAD_STREAM_CHUNK_SAMPLES} samples '
            f'({LOOKAHEAD_STREAM_CHUNK_MS}ms)'
        )

        dynamic_axes_dict = {
            'audio': {2: 'audio_len'},
            'probs': {2: 'signal_len'},
            'valid_mask': {2: 'signal_len'},
        }

        torch.onnx.export(
            model,
            (audio, caches_in, flush),
            staged_raw_path,
            input_names=['audio', 'caches_in', 'flush'],
            output_names=['probs', 'caches_out', 'valid_mask'],
            export_params=True,
            do_constant_folding=True,
            dynamic_axes=dynamic_axes_dict,
            opset_version=OPSET,
            training=torch.onnx.TrainingMode.EVAL,
            keep_initializers_as_inputs=False,
            dynamo=False,
        )
        del model
        del detect_model
        del audio
        del caches_in
        del flush
        gc.collect()

        finalize_export(
            staged_raw_path,
            final_path,
            metadata,
            {'caches_out': {2: total_cache_elements}},
        )

    print('Export LOOKAHEAD-STREAM-VAD done!')
    return total_cache_elements


if __name__ == '__main__':
    main()
