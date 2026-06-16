"""GTCRN model loading and streaming inference utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
STREAM_DIR = ROOT / "stream"
CHECKPOINT_DIR = ROOT / "checkpoints"
TEST_CLEAN_DIR = ROOT / "VoiceBank-DEMAND-16k" / "test" / "clean"
TEST_NOISY_DIR = ROOT / "VoiceBank-DEMAND-16k" / "test" / "noisy"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gtcrn import GTCRN  # noqa: E402

if str(STREAM_DIR) not in sys.path:
    sys.path.insert(0, str(STREAM_DIR))

from gtcrn_stream import StreamGTCRN  # noqa: E402
from modules.convert import convert_to_stream  # noqa: E402

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 256  # 16 ms @ 16 kHz
WIN_LENGTH = 512  # 32 ms window

CHECKPOINTS = {
    "vctk": {
        "label": "VCTK-DEMAND (VoiceBank)",
        "filename": "model_trained_on_vctk.tar",
    },
    "dns3": {
        "label": "DNS3",
        "filename": "model_trained_on_dns3.tar",
    },
}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_checkpoint_path(name: str) -> Path:
    ckpt_path = CHECKPOINT_DIR / CHECKPOINTS[name]["filename"]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"本地权重不存在: {ckpt_path}")
    return ckpt_path


def list_test_wavs(split: str = "clean") -> list[str]:
    folder = TEST_CLEAN_DIR if split == "clean" else TEST_NOISY_DIR
    if not folder.is_dir():
        return []
    return sorted(f.name for f in folder.glob("*.wav"))


def load_local_wav(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    return audio, sr


def load_stream_model(name: str, device: torch.device | None = None):
    device = device or get_device()
    ckpt_path = get_checkpoint_path(name)
    offline_model = GTCRN().to(device).eval()
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    offline_model.load_state_dict(ckpt["model"])

    stream_model = StreamGTCRN().to(device).eval()
    convert_to_stream(stream_model, offline_model)
    return stream_model, offline_model, device


def _stft_window(device: torch.device) -> torch.Tensor:
    return torch.hann_window(WIN_LENGTH, device=device).pow(0.5)


def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int,
    target_sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    import librosa

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sample_rate != target_sr:
        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=sample_rate,
            target_sr=target_sr,
        )

    peak = np.max(np.abs(audio)) + 1e-8
    if peak > 1.0:
        audio = audio / peak

    return audio.astype(np.float32), target_sr


def waveform_to_spec(waveform: np.ndarray, device: torch.device) -> torch.Tensor:
    window = _stft_window(device)
    x = torch.from_numpy(waveform).float().to(device)
    spec = torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
        return_complex=False,
    )
    return spec.unsqueeze(0)


def spec_to_waveform(spec: torch.Tensor, device: torch.device) -> np.ndarray:
    window = _stft_window(device)
    if spec.dim() == 4:
        spec = spec.squeeze(0)
    complex_spec = torch.complex(spec[..., 0], spec[..., 1])
    waveform = torch.istft(
        complex_spec,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
    )
    return waveform.detach().cpu().numpy()


def _init_stream_caches(device: torch.device):
    conv_cache = torch.zeros(2, 1, 16, 16, 33, device=device)
    tra_cache = torch.zeros(2, 3, 1, 1, 16, device=device)
    inter_cache = torch.zeros(2, 1, 33, 16, device=device)
    return conv_cache, tra_cache, inter_cache


def enhance_streaming(
    stream_model: StreamGTCRN,
    waveform: np.ndarray,
    device: torch.device,
    progress_callback=None,
) -> np.ndarray:
    spec = waveform_to_spec(waveform, device)
    conv_cache, tra_cache, inter_cache = _init_stream_caches(device)
    outputs = []
    num_frames = spec.shape[2]

    stream_model.eval()
    with torch.no_grad():
        for i in range(num_frames):
            frame = spec[:, :, i : i + 1, :]
            enhanced_frame, conv_cache, tra_cache, inter_cache = stream_model(
                frame, conv_cache, tra_cache, inter_cache
            )
            outputs.append(enhanced_frame)
            if progress_callback is not None:
                progress_callback((i + 1) / num_frames)

    enhanced_spec = torch.cat(outputs, dim=2)
    return spec_to_waveform(enhanced_spec, device)


def enhance_offline(
    offline_model: GTCRN,
    waveform: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    window = _stft_window(device)
    x = torch.from_numpy(waveform).float().to(device)
    spec = torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
        return_complex=False,
    ).unsqueeze(0)

    offline_model.eval()
    with torch.no_grad():
        enhanced_spec = offline_model(spec)

    return spec_to_waveform(enhanced_spec, device)
