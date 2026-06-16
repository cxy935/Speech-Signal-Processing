"""GTCRN multi-objective training script."""

from __future__ import annotations

import argparse
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import VCTKDEMANDDataset
from gtcrn import GTCRN
from losses import MultiObjectiveLoss, stft_to_waveform
from pcgrad import PCGrad


N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512


def parse_args():
    parser = argparse.ArgumentParser(description="GTCRN multi-objective training")
    parser.add_argument(
        "--loss_mode",
        choices=["sisnr", "fixed", "uncertainty"],
        default="sisnr",
        help="A: sisnr | B: fixed | C: uncertainty",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.3,
        help="STOI weight for fixed mode (typical 0.1~0.5)",
    )
    parser.add_argument("--use_pcgrad", action="store_true", help="Enable PCGrad")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--logvar_lr", type=float, default=1e-3)
    parser.add_argument(
        "--train_dir",
        type=str,
        default=os.path.join("VoiceBank-DEMAND-16k", "train"),
    )
    parser.add_argument(
        "--val_dir",
        type=str,
        default=os.path.join("VoiceBank-DEMAND-16k", "test"),
    )
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--log_dir", type=str, default="runs")
    parser.add_argument("--val_interval", type=int, default=1, help="Validate every N epochs")
    parser.add_argument("--val_max_samples", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="", help="Checkpoint path to resume")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    max_length = max(x[0].shape[0] for x in batch)
    padded_noisy = torch.zeros(len(batch), 1, max_length)
    padded_clean = torch.zeros(len(batch), 1, max_length)
    for i, (noisy, clean) in enumerate(batch):
        length = noisy.shape[0]
        padded_noisy[i, 0, :length] = noisy
        padded_clean[i, 0, :length] = clean
    return padded_noisy, padded_clean


def waveform_to_stft(waveform: torch.Tensor, device: torch.device) -> torch.Tensor:
    window = torch.hann_window(WIN_LENGTH, device=device).pow(0.5)
    return torch.stft(
        waveform.squeeze(1),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
        return_complex=False,
    )


def build_optimizer(model, loss_module, args):
    param_groups = [{"params": model.parameters(), "lr": args.learning_rate}]
    if args.loss_mode == "uncertainty" and loss_module.log_vars is not None:
        param_groups.append({"params": [loss_module.log_vars], "lr": args.logvar_lr})
    return optim.Adam(param_groups)


def backward_step(
    loss_module: MultiObjectiveLoss,
    task_losses: dict[str, torch.Tensor],
    optimizer,
    pcgrad: PCGrad | None,
    use_pcgrad: bool,
) -> torch.Tensor:
    l_sisnr = task_losses["sisnr"]
    l_stoi = task_losses["stoi"]
    total, _ = loss_module.combine(l_sisnr, l_stoi)

    optimizer.zero_grad(set_to_none=True)

    if use_pcgrad and loss_module.is_multi_task:
        objectives = [l_sisnr, l_stoi]
        pcgrad.pc_backward(objectives)

        if loss_module.mode == "uncertainty":
            reg = loss_module.uncertainty_regularizer(l_sisnr.detach(), l_stoi.detach())
            log_var_grads = torch.autograd.grad(
                reg, loss_module.log_vars, retain_graph=False
            )
            loss_module.log_vars.grad = log_var_grads[0]
    else:
        total.backward()

    return total


@torch.no_grad()
def evaluate_metrics(
    model,
    dataloader,
    device,
    max_samples: int,
) -> dict[str, float]:
    model.eval()

    pesq_scores = []
    stoi_scores = []
    count = 0

    try:
        from pesq import pesq
        has_pesq = True
    except ImportError:
        has_pesq = False

    try:
        from pystoi import stoi
        has_stoi = True
    except ImportError:
        has_stoi = False

    for noisy_waveform, clean_waveform in dataloader:
        noisy_waveform = noisy_waveform.to(device)
        clean_waveform = clean_waveform.to(device)

        noisy_stft = waveform_to_stft(noisy_waveform, device)
        pred_stft = model(noisy_stft)
        enhanced = stft_to_waveform(pred_stft)
        clean = clean_waveform.squeeze(1)

        min_len = min(enhanced.shape[-1], clean.shape[-1])
        enhanced = enhanced[..., :min_len]
        clean = clean[..., :min_len]

        for b in range(enhanced.shape[0]):
            est = enhanced[b].cpu().numpy()
            ref = clean[b].cpu().numpy()
            if has_stoi:
                stoi_scores.append(stoi(ref, est, 16000, extended=False))
            if has_pesq:
                try:
                    pesq_scores.append(pesq(16000, ref, est, "wb"))
                except Exception:
                    pass
            count += 1
            if count >= max_samples:
                break
        if count >= max_samples:
            break

    model.train()
    metrics = {}
    if stoi_scores:
        metrics["val_stoi"] = float(np.mean(stoi_scores))
    if pesq_scores:
        metrics["val_pesq"] = float(np.mean(pesq_scores))
    return metrics


def log_train_metrics(writer, info, global_step):
    writer.add_scalar("train/loss_total", info["loss_total"], global_step)
    writer.add_scalar("train/loss_sisnr", info["loss_sisnr"], global_step)
    writer.add_scalar("train/loss_stoi", info["loss_stoi"], global_step)
    if "weight_sisnr" in info:
        writer.add_scalar("train/weight_sisnr", info["weight_sisnr"], global_step)
        writer.add_scalar("train/weight_stoi", info["weight_stoi"], global_step)
        writer.add_scalar("train/log_var_sisnr", info["log_var_sisnr"], global_step)
        writer.add_scalar("train/log_var_stoi", info["log_var_stoi"], global_step)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    run_name = (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{args.loss_mode}_pcgrad{int(args.use_pcgrad)}"
    )
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, run_name))

    train_dataset = VCTKDEMANDDataset(root_dir=args.train_dir)
    val_dataset = VCTKDEMANDDataset(root_dir=args.val_dir)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    model = GTCRN().to(device).train()
    loss_module = MultiObjectiveLoss(mode=args.loss_mode, alpha=args.alpha).to(device)
    optimizer = build_optimizer(model, loss_module, args)
    pcgrad = PCGrad(optimizer, parameters=list(model.parameters())) if args.use_pcgrad else None

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "loss_module" in ckpt:
            loss_module.load_state_dict(ckpt["loss_module"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed from {args.resume}, epoch {start_epoch}")

    global_step = 0
    best_stoi = -1.0

    for epoch in range(start_epoch, args.num_epochs):
        running = {"loss_total": 0.0, "loss_sisnr": 0.0, "loss_stoi": 0.0}
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.num_epochs}")

        for noisy_waveform, clean_waveform in pbar:
            noisy_waveform = noisy_waveform.to(device)
            clean_waveform = clean_waveform.to(device)

            noisy_stft = waveform_to_stft(noisy_waveform, device)
            clean_stft = waveform_to_stft(clean_waveform, device)

            pred_stft = model(noisy_stft)
            task_losses = loss_module.compute_task_losses(pred_stft, clean_stft)
            total = backward_step(
                loss_module, task_losses, optimizer, pcgrad, args.use_pcgrad
            )
            optimizer.step()

            _, info = loss_module.combine(task_losses["sisnr"], task_losses["stoi"])
            for key in running:
                running[key] += info[key]
            global_step += 1
            log_train_metrics(writer, info, global_step)

            pbar.set_postfix(
                total=f"{info['loss_total']:.3f}",
                sisnr=f"{info['loss_sisnr']:.3f}",
                stoi=f"{info['loss_stoi']:.3f}",
            )

        num_batches = max(len(train_loader), 1)
        avg_total = running["loss_total"] / num_batches
        avg_sisnr = running["loss_sisnr"] / num_batches
        avg_stoi = running["loss_stoi"] / num_batches
        print(
            f"Epoch {epoch + 1}: total={avg_total:.4f}, "
            f"sisnr={avg_sisnr:.4f}, stoi={avg_stoi:.4f}"
        )
        writer.add_scalar("epoch/loss_total", avg_total, epoch)
        writer.add_scalar("epoch/loss_sisnr", avg_sisnr, epoch)
        writer.add_scalar("epoch/loss_stoi", avg_stoi, epoch)

        if (epoch + 1) % args.val_interval == 0:
            val_metrics = evaluate_metrics(
                model, val_loader, device, args.val_max_samples
            )
            for name, value in val_metrics.items():
                writer.add_scalar(name, value, epoch)
                print(f"  {name}: {value:.4f}")

            if val_metrics.get("val_stoi", -1.0) > best_stoi:
                best_stoi = val_metrics["val_stoi"]
                best_path = os.path.join(
                    args.checkpoint_dir,
                    f"best_{args.loss_mode}_pcgrad{int(args.use_pcgrad)}.tar",
                )
                torch.save(
                    {
                        "model": model.state_dict(),
                        "loss_module": loss_module.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "args": vars(args),
                        "val_metrics": val_metrics,
                    },
                    best_path,
                )
                print(f"  Saved best checkpoint: {best_path}")

        ckpt_path = os.path.join(
            args.checkpoint_dir,
            f"epoch{epoch + 1}_{args.loss_mode}_pcgrad{int(args.use_pcgrad)}.tar",
        )
        torch.save(
            {
                "model": model.state_dict(),
                "loss_module": loss_module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "args": vars(args),
            },
            ckpt_path,
        )

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
