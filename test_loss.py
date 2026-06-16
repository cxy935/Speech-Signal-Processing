"""Quick sanity checks for multi-objective loss functions."""

from __future__ import annotations

import argparse

import torch

from losses import MultiObjectiveLoss, NegSTOILoss, SISNRLoss, stft_to_waveform

N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512


def make_stft_from_wave(wave: torch.Tensor) -> torch.Tensor:
    if wave.dim() == 2 and wave.shape[0] == 1:
        wave = wave.squeeze(0)
    window = torch.hann_window(WIN_LENGTH).pow(0.5)
    stft = torch.stft(
        wave,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
        return_complex=False,
    )
    if stft.dim() == 3:
        stft = stft.unsqueeze(0)
    return stft


def test_sisnr_identical():
    ref = torch.randn(2, 16000)
    est = ref.clone()
    loss = SISNRLoss()(est, ref)
    print(f"[SI-SNR identical] loss={loss.item():.4f} (expect strongly negative)")
    assert loss.item() < -10.0, "Identical signals should yield high SI-SNR (negative loss)"


def test_sisnr_noisy():
    ref = torch.randn(2, 16000)
    noise = 0.5 * torch.randn_like(ref)
    est = ref + noise
    loss_clean = SISNRLoss()(ref, ref)
    loss_noisy = SISNRLoss()(est, ref)
    print(
        f"[SI-SNR noisy] clean={loss_clean.item():.4f}, "
        f"noisy={loss_noisy.item():.4f} (noisy should be larger)"
    )
    assert loss_noisy > loss_clean, "Noisy estimate should have higher SI-SNR loss"


def test_stoi_identical():
    ref = torch.randn(2, 16000)
    est = ref.clone()
    loss = NegSTOILoss()(est, ref)
    print(f"[STOI identical] loss={loss.item():.6f} (expect ~0)")
    assert loss < 0.05, "STOI surrogate loss should be near zero for identical signals"


def test_stoi_noisy():
    ref = torch.randn(2, 16000)
    est = ref + 0.5 * torch.randn_like(ref)
    loss_clean = NegSTOILoss()(ref, ref)
    loss_noisy = NegSTOILoss()(est, ref)
    print(
        f"[STOI noisy] clean={loss_clean.item():.4f}, "
        f"noisy={loss_noisy.item():.4f} (noisy should be larger)"
    )
    assert loss_noisy > loss_clean, "Noisy estimate should have higher STOI loss"


def test_roundtrip_stft():
    wave = torch.randn(1, 16000)
    stft = make_stft_from_wave(wave)
    recon = stft_to_waveform(stft)
    min_len = min(wave.shape[-1], recon.shape[-1])
    err = (wave[..., :min_len] - recon[..., :min_len]).abs().max()
    print(f"[STFT roundtrip] max error={err.item():.6f}")
    assert err < 1e-4, "STFT/iSTFT roundtrip error too large"


def test_multi_objective_modes():
    ref = torch.randn(1, 16000)
    for mode in ("sisnr", "fixed", "uncertainty"):
        est = ref + 0.2 * torch.randn_like(ref)
        pred_stft = make_stft_from_wave(est)
        true_stft = make_stft_from_wave(ref)
        module = MultiObjectiveLoss(mode=mode, alpha=0.3)
        total, info = module(pred_stft, true_stft)
        print(
            f"[Mode {mode}] total={total.item():.4f}, "
            f"sisnr={info['loss_sisnr']:.4f}, stoi={info['loss_stoi']:.4f}"
        )


def test_uncertainty_weights_change():
    module = MultiObjectiveLoss(mode="uncertainty")
    ref = torch.randn(1, 16000)
    pred_stft = make_stft_from_wave(ref + 0.3 * torch.randn_like(ref))
    true_stft = make_stft_from_wave(ref)

    w_sisnr_before = torch.exp(-module.log_vars[0]).item()
    optimizer = torch.optim.Adam(module.parameters(), lr=0.05)
    for _ in range(20):
        optimizer.zero_grad()
        total, _ = module(pred_stft, true_stft)
        total.backward()
        optimizer.step()
    w_sisnr_after = torch.exp(-module.log_vars[0]).item()
    print(
        f"[Uncertainty weights] sisnr weight: "
        f"{w_sisnr_before:.4f} -> {w_sisnr_after:.4f}"
    )


def test_gradient_flow():
    pred_stft = torch.randn(1, N_FFT // 2 + 1, 63, 2, requires_grad=True)
    true_stft = torch.randn(1, N_FFT // 2 + 1, 63, 2)
    module = MultiObjectiveLoss(mode="fixed", alpha=0.3)
    total, _ = module(pred_stft, true_stft)
    total.backward()
    assert pred_stft.grad is not None, "Gradient should flow to pred_stft"
    print(f"[Gradient flow] grad norm={pred_stft.grad.norm().item():.6f}")


def main():
    parser = argparse.ArgumentParser(description="Test multi-objective losses")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    print("Running loss function tests...\n")

    test_sisnr_identical()
    test_sisnr_noisy()
    test_stoi_identical()
    test_stoi_noisy()
    test_roundtrip_stft()
    test_multi_objective_modes()
    test_uncertainty_weights_change()
    test_gradient_flow()

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
