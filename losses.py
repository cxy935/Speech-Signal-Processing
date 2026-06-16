"""Multi-objective loss functions for GTCRN speech enhancement training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512


def _stft_window(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.hann_window(WIN_LENGTH, device=device, dtype=dtype).pow(0.5)


def stft_to_waveform(stft: torch.Tensor) -> torch.Tensor:
    """Convert (B, F, T, 2) real STFT to (B, samples) waveform."""
    device, dtype = stft.device, stft.dtype
    window = _stft_window(device, dtype)
    real = stft[..., 0]
    imag = stft[..., 1]
    complex_stft = torch.complex(real, imag)
    return torch.istft(
        complex_stft,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
    )


class SISNRLoss(nn.Module):
    """Scale-Invariant SNR loss: minimize negative SI-SNR (dB)."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if estimate.dim() == 3:
            estimate = estimate.squeeze(1)
        if reference.dim() == 3:
            reference = reference.squeeze(1)

        estimate = estimate - estimate.mean(dim=-1, keepdim=True)
        reference = reference - reference.mean(dim=-1, keepdim=True)

        dot = torch.sum(estimate * reference, dim=-1, keepdim=True)
        ref_energy = torch.sum(reference ** 2, dim=-1, keepdim=True) + self.eps
        target = dot * reference / ref_energy
        noise = estimate - target

        target_energy = torch.sum(target ** 2, dim=-1)
        noise_energy = torch.sum(noise ** 2, dim=-1)
        sisnr = 10.0 * torch.log10(
            target_energy / (noise_energy + self.eps) + self.eps
        )
        return -sisnr.mean()


class NegSTOILoss(nn.Module):
    """
    Differentiable STOI surrogate based on short-time normalized correlation.
    Returns 1 - correlation, so identical signals yield ~0 loss.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_length: int = 320,
        hop_length: int = 160,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.eps = eps

    def forward(self, estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if estimate.dim() == 3:
            estimate = estimate.squeeze(1)
        if reference.dim() == 3:
            reference = reference.squeeze(1)

        est_frames = estimate.unfold(dimension=-1, size=self.frame_length, step=self.hop_length)
        ref_frames = reference.unfold(dimension=-1, size=self.frame_length, step=self.hop_length)

        est_frames = est_frames - est_frames.mean(dim=-1, keepdim=True)
        ref_frames = ref_frames - ref_frames.mean(dim=-1, keepdim=True)

        est_norm = est_frames / (est_frames.norm(dim=-1, keepdim=True) + self.eps)
        ref_norm = ref_frames / (ref_frames.norm(dim=-1, keepdim=True) + self.eps)

        corr = (est_norm * ref_norm).sum(dim=-1).clamp(-1.0, 1.0)
        stoi_approx = corr.mean()
        return 1.0 - stoi_approx


class MultiObjectiveLoss(nn.Module):
    """
    Multi-objective loss with three modes:
      - sisnr: L = L_sisnr
      - fixed: L = L_sisnr + alpha * L_stoi
      - uncertainty: L = L_sisnr * exp(-s1) + s1 + L_stoi * exp(-s2) + s2
    """

    MODES = ("sisnr", "fixed", "uncertainty")

    def __init__(self, mode: str = "sisnr", alpha: float = 0.3):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown mode '{mode}', choose from {self.MODES}")

        self.mode = mode
        self.alpha = alpha
        self.sisnr_loss = SISNRLoss()
        self.stoi_loss = NegSTOILoss()

        if mode == "uncertainty":
            self.log_vars = nn.Parameter(torch.zeros(2))
        else:
            self.register_parameter("log_vars", None)

    @property
    def is_multi_task(self) -> bool:
        return self.mode != "sisnr"

    def _waveforms_from_stft(
        self, pred_stft: torch.Tensor, true_stft: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y_pred = stft_to_waveform(pred_stft)
        y_true = stft_to_waveform(true_stft)
        min_len = min(y_pred.shape[-1], y_true.shape[-1])
        return y_pred[..., :min_len], y_true[..., :min_len]

    def compute_task_losses(
        self, pred_stft: torch.Tensor, true_stft: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        y_pred, y_true = self._waveforms_from_stft(pred_stft, true_stft)
        l_sisnr = self.sisnr_loss(y_pred, y_true)
        l_stoi = self.stoi_loss(y_pred, y_true)
        return {"sisnr": l_sisnr, "stoi": l_stoi}

    def combine(
        self, l_sisnr: torch.Tensor, l_stoi: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        info: dict[str, float] = {
            "loss_sisnr": l_sisnr.item(),
            "loss_stoi": l_stoi.item(),
        }

        if self.mode == "sisnr":
            total = l_sisnr
        elif self.mode == "fixed":
            total = l_sisnr + self.alpha * l_stoi
            info["alpha"] = self.alpha
        else:
            s1, s2 = self.log_vars
            precision_sisnr = torch.exp(-s1)
            precision_stoi = torch.exp(-s2)
            total = (
                precision_sisnr * l_sisnr
                + s1
                + precision_stoi * l_stoi
                + s2
            )
            info["log_var_sisnr"] = s1.item()
            info["log_var_stoi"] = s2.item()
            info["weight_sisnr"] = precision_sisnr.item()
            info["weight_stoi"] = precision_stoi.item()

        info["loss_total"] = total.item()
        return total, info

    def forward(
        self, pred_stft: torch.Tensor, true_stft: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        tasks = self.compute_task_losses(pred_stft, true_stft)
        total, info = self.combine(tasks["sisnr"], tasks["stoi"])
        info["task_sisnr"] = tasks["sisnr"]
        info["task_stoi"] = tasks["stoi"]
        return total, info

    def uncertainty_regularizer(
        self, l_sisnr: torch.Tensor, l_stoi: torch.Tensor
    ) -> torch.Tensor:
        s1, s2 = self.log_vars
        return torch.exp(-s1) * l_sisnr + s1 + torch.exp(-s2) * l_stoi + s2
