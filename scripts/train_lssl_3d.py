import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import MRIPairDataset
from src.losses import lssl_loss
from src.models.lssl_3d import LSSL3D


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_pair_batch(
    x_t: torch.Tensor,
    x_s: torch.Tensor,
    max_shift: int = 2,
    flip_prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Áp dụng CÙNG một phép biến đổi 3D (lật trái-phải + dịch chuyển nhỏ) cho cả I^t và I^s
    để tăng cường dữ liệu mà không làm nhiễu vector thay đổi dọc thời gian (z_s - z_t).
    """
    if flip_prob > 0 and torch.rand(1).item() < flip_prob:
        # Trục D (dim=2) trong RAS+ là trục trái-phải (Sagittal)
        x_t = torch.flip(x_t, dims=[2])
        x_s = torch.flip(x_s, dims=[2])

    if max_shift > 0:
        shifts = tuple(
            int(torch.randint(-max_shift, max_shift + 1, (1,)).item()) for _ in range(3)
        )
        if any(s != 0 for s in shifts):
            x_t = torch.roll(x_t, shifts=shifts, dims=(2, 3, 4))
            x_s = torch.roll(x_s, shifts=shifts, dims=(2, 3, 4))
    return x_t, x_s


def save_training_curves(hist_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=140)

    axes[0].plot(
        hist_df["epoch"], hist_df["total_loss"], label="Total Loss", color="#1f77b4"
    )
    axes[0].plot(
        hist_df["epoch"], hist_df["recon_loss"], label="Recon MSE", color="#ff7f0e"
    )
    axes[0].set_title("Loss theo Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist_df["epoch"], hist_df["cos_sim"], color="#2ca02c")
    axes[1].set_title("Mean Cosine Similarity (Δz, τ)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(-0.2, 1.05)
    axes[1].grid(alpha=0.3)

    axes[2].plot(hist_df["epoch"], hist_df["lr"], color="#d62728")
    axes[2].set_yscale("log")
    axes[2].set_title("Learning Rate (ReduceLROnPlateau)")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Pre-train LSSL 3D trên dữ liệu MRI dọc thời gian"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Thư mục chứa mri_volumes.npy và pairs.csv",
    )
    parser.add_argument(
        "--out-dir", type=str, required=True, help="Thư mục lưu checkpoint và log"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument(
        "--lam",
        type=float,
        default=1.0,
        help="Trọng số lambda cho thành phần cosine loss",
    )
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--lr-factor", type=float, default=0.2)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Bật 3D paired augmentation (khuyến nghị cho OASIS-2)",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(
        f"Thiết bị: {device} | AMP: {use_amp} | Epochs: {args.epochs} | Batch: {args.batch_size} | lam: {args.lam}"
    )

    dataset = MRIPairDataset(
        volumes_path=data_dir / "mri_volumes.npy",
        pairs_csv=data_dir / "pairs.csv",
        in_memory=True,
    )
    print(
        f"Đã nạp vào RAM: {len(dataset.volumes)} ảnh MRI | {len(dataset)} cặp dọc thời gian."
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=False,
    )

    model = LSSL3D(input_size=args.input_size, latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_loss = float("inf")
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        sum_total = 0.0
        sum_recon = 0.0
        sum_cos = 0.0
        n_samples = 0

        for x_t, x_s, _, _ in loader:
            x_t = x_t.to(device, non_blocking=True)
            x_s = x_s.to(device, non_blocking=True)

            if args.augment:
                x_t, x_s = augment_pair_batch(x_t, x_s, max_shift=2, flip_prob=0.5)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                r_t, r_s, z_t, z_s, tau = model(x_t, x_s)
                loss, recon_loss, _ = lssl_loss(
                    x_t, x_s, r_t, r_s, z_t, z_s, tau, lam=args.lam
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                delta_z = (z_s - z_t).float()
                tau_vec = tau.float().view(1, -1).expand_as(delta_z)
                cos_batch = (
                    torch.nn.functional.cosine_similarity(delta_z, tau_vec, dim=1)
                    .mean()
                    .item()
                )

            bs = x_t.size(0)
            sum_total += float(loss.item()) * bs
            sum_recon += float(recon_loss.item()) * bs
            sum_cos += cos_batch * bs
            n_samples += bs

        epoch_total = sum_total / n_samples
        epoch_recon = sum_recon / n_samples
        epoch_cos = sum_cos / n_samples
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(epoch_total)

        history.append(
            {
                "epoch": epoch,
                "total_loss": epoch_total,
                "recon_loss": epoch_recon,
                "cos_sim": epoch_cos,
                "lr": current_lr,
            }
        )

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": model.encoder.state_dict(),
            "config": {
                "input_size": args.input_size,
                "latent_dim": args.latent_dim,
                "lam": args.lam,
                "augment": args.augment,
            },
            "metrics": {
                "total_loss": epoch_total,
                "recon_loss": epoch_recon,
                "cos_sim": epoch_cos,
            },
        }

        if epoch_total < best_loss:
            best_loss = epoch_total
            torch.save(ckpt, out_dir / "best_lssl3d.pt")

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            elapsed = (time.time() - t_start) / 60.0
            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"Total={epoch_total:.4f} | Recon={epoch_recon:.4f} | "
                f"CosSim={epoch_cos:.4f} | LR={current_lr:.2e} | {elapsed:.1f}m"
            )

    torch.save(ckpt, out_dir / "last_lssl3d.pt")
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "train_history.csv", index=False)
    save_training_curves(hist_df, out_dir / "training_curves.png")

    with open(out_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(
        f"\nHoàn tất Pre-training trong {(time.time() - t_start)/60:.2f} phút. Best Total Loss = {best_loss:.4f}"
    )


if __name__ == "__main__":
    main()
