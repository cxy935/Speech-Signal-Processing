"""
GTCRN with optional Time-Frequency Attention (TFA).

TFA is inserted after the encoder stack and before the DPGRNN bottleneck,
i.e. immediately following the last encoder convolution block output.
Input/output interface matches the original GTCRN: spec (B, F, T, 2).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from gtcrn import GTCRN
from tfa_module import TimeFrequencyAttention, count_parameters, estimate_tfa_macs

# Encoder output channels / ERB-compressed frequency bins at bottleneck
TFA_CHANNELS = 16
TFA_FREQ_BINS = 33


class GTCRNWithTFA(GTCRN):
    """
    GTCRN extended with a pluggable TFA module.

    Args:
        use_tfa: Whether to enable TFA (False -> identical structure to GTCRN).
        tfa_reduction: Channel reduction ratio inside TFA (4 or 8 recommended).
    """

    def __init__(self, use_tfa: bool = False, tfa_reduction: int = 4):
        super().__init__()
        self.use_tfa = use_tfa
        self.tfa_reduction = tfa_reduction
        if use_tfa:
            self.tfa = TimeFrequencyAttention(
                channels=TFA_CHANNELS,
                reduction=tfa_reduction,
            )
        else:
            self.tfa = None

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spec: (B, F, T, 2) complex STFT coefficients.
        Returns:
            (B, F, T, 2) enhanced STFT coefficients.
        """
        spec_ref = spec

        spec_real = spec[..., 0].permute(0, 2, 1)
        spec_imag = spec[..., 1].permute(0, 2, 1)
        spec_mag = torch.sqrt(spec_real ** 2 + spec_imag ** 2 + 1e-12)
        feat = torch.stack([spec_mag, spec_real, spec_imag], dim=1)

        feat = self.erb.bm(feat)
        feat = self.sfe(feat)

        feat, en_outs = self.encoder(feat)

        if self.tfa is not None:
            feat = self.tfa(feat)

        feat = self.dpgrnn1(feat)
        feat = self.dpgrnn2(feat)

        m_feat = self.decoder(feat, en_outs)

        m = self.erb.bs(m_feat)

        spec_enh = self.mask(m, spec_ref.permute(0, 3, 2, 1))
        spec_enh = spec_enh.permute(0, 3, 2, 1)

        return spec_enh


def build_gtcrn(
    use_tfa: bool = False,
    tfa_reduction: int = 4,
) -> nn.Module:
    """Factory: GTCRN baseline or GTCRN+TFA."""
    if use_tfa:
        return GTCRNWithTFA(use_tfa=True, tfa_reduction=tfa_reduction)
    return GTCRN()


def model_summary(
    use_tfa: bool = False,
    tfa_reduction: int = 4,
    time_frames: int = 63,
) -> dict[str, float | int]:
    """Compare parameter count and rough TFA MAC overhead vs baseline."""
    baseline = GTCRN()
    baseline_params = count_parameters(baseline)

    if use_tfa:
        model = GTCRNWithTFA(use_tfa=True, tfa_reduction=tfa_reduction)
        total_params = count_parameters(model)
        tfa_params = count_parameters(model.tfa)
        tfa_macs = estimate_tfa_macs(
            TFA_CHANNELS, time_frames, TFA_FREQ_BINS, tfa_reduction
        )
    else:
        total_params = baseline_params
        tfa_params = 0
        tfa_macs = 0

    return {
        "baseline_params": baseline_params,
        "total_params": total_params,
        "tfa_params": tfa_params,
        "param_delta": total_params - baseline_params,
        "tfa_macs_est": tfa_macs,
        "baseline_macs_ref": 39_600_000,
        "tfa_macs_ratio_pct": 100.0 * tfa_macs / 39_600_000,
    }


if __name__ == "__main__":
    torch.manual_seed(0)
    spec = torch.randn(1, 257, 63, 2, requires_grad=True)

    print("=== GTCRN baseline ===")
    baseline = GTCRN()
    out_base = baseline(spec)
    out_base.sum().backward()
    info_base = model_summary(use_tfa=False)
    print(f"  params={info_base['total_params']:,}, out={tuple(out_base.shape)}")

    print("\n=== GTCRN + TFA (reduction=4) ===")
    model = GTCRNWithTFA(use_tfa=True, tfa_reduction=4)
    spec.grad = None
    out_tfa = model(spec)
    out_tfa.sum().backward()
    info_tfa = model_summary(use_tfa=True, tfa_reduction=4)
    print(f"  params={info_tfa['total_params']:,} (+{info_tfa['param_delta']})")
    print(f"  tfa_params={info_tfa['tfa_params']}")
    print(f"  tfa_macs_est={info_tfa['tfa_macs_est']:,} "
          f"({info_tfa['tfa_macs_ratio_pct']:.2f}% of 39.6M ref)")
    print(f"  out={tuple(out_tfa.shape)}, grad_ok={spec.grad is not None}")

    assert info_tfa["param_delta"] < 15_000, "TFA param delta should stay under 15K"
    assert info_tfa["tfa_macs_ratio_pct"] < 15.0, "TFA MACs should stay under 15%"
    print("\nGTCRN+TFA self-test passed.")
