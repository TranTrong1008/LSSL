import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.synthetic import SyntheticLongitudinalDataset
from src.evaluation import evaluate_synthetic_model, set_seed
from src.losses import lssl_loss
from src.models.lssl_2d import LSSL2D

SNR_LEVELS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def train_one_run(
    snr: float,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    lam: float,
    device: torch.device,
) -> tuple[dict, SyntheticLongitudinalDataset]:
    set_seed(seed)
    dataset = SyntheticLongitudinalDataset(
        num_subjects=512, img_size=32, snr=snr, seed=seed
    )
    eval_loader = DataLoader(dataset, batch_size=256, shuffle=False)

    # Nạp thẳng toàn bộ 512 cặp ảnh vào Tensor (chỉ tốn ~4 MB RAM)
    x1_all = torch.from_numpy(dataset.img_1).unsqueeze(1).to(device)  # (512, 1, 32, 32)
    x2_all = torch.from_numpy(dataset.img_2).unsqueeze(1).to(device)
    n_samples = x1_all.size(0)

    model = LSSL2D(img_size=32, latent_dim=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    last_recon, last_cos = 0.0, 0.0
    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        recon_sum, cos_sum, n_batches = 0.0, 0.0, 0

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            x1, x2 = x1_all[idx], x2_all[idx]

            optimizer.zero_grad(set_to_none=True)
            r1, r2, z1, z2, tau = model(x1, x2)
            loss, recon_loss, cos_sim = lssl_loss(x1, x2, r1, r2, z1, z2, tau, lam=lam)
            loss.backward()
            optimizer.step()

            recon_sum += recon_loss.item()
            cos_sum += cos_sim.item()
            n_batches += 1

        last_recon = recon_sum / n_batches
        last_cos = cos_sum / n_batches

    eval_out = evaluate_synthetic_model(model, eval_loader, device)
    eval_out["final_recon_loss"] = last_recon
    eval_out["final_cos_sim"] = last_cos
    return eval_out, dataset


def plot_fig3(
    df: pd.DataFrame,
    sample_pair: tuple[np.ndarray, np.ndarray],
    low_snr_eval: dict,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(12, 10), dpi=180)
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.32)

    # (a) Cặp ảnh synthetic (SNR=8.0) hiển thị song song Time point 1 & Time point 2
    sub_gs = gs[0, 0].subgridspec(1, 2, wspace=0.06)
    ax_a1 = fig.add_subplot(sub_gs[0, 0])
    ax_a2 = fig.add_subplot(sub_gs[0, 1])

    im1 = ax_a1.imshow(sample_pair[0], cmap="gray", vmin=-1.0, vmax=5.0)
    ax_a1.set_title("Time point 1", fontsize=11)
    ax_a1.axis("off")

    ax_a2.imshow(sample_pair[1], cmap="gray", vmin=-1.0, vmax=5.0)
    ax_a2.set_title("Time point 2", fontsize=11)
    ax_a2.axis("off")
    fig.colorbar(im1, ax=[ax_a1, ax_a2], fraction=0.046, pad=0.04)
    ax_a1.text(
        1.03,
        -0.12,
        "(a)",
        transform=ax_a1.transAxes,
        ha="center",
        fontsize=12,
        fontweight="bold",
    )

    # (b) Boxplot R^2 theo 7 mức SNR
    ax_b = fig.add_subplot(gs[0, 1])
    df_plot = df.copy()
    df_plot["SNR_str"] = df_plot["snr"].astype(str)
    order = [str(s) for s in SNR_LEVELS]
    sns.boxplot(
        data=df_plot,
        x="SNR_str",
        y="r2_corr",
        order=order,
        ax=ax_b,
        color="#3274A1",
        width=0.55,
    )
    ax_b.set_xlabel("SNR", fontsize=11)
    ax_b.set_ylabel("R2", fontsize=11)
    ax_b.set_ylim(min(0.86, df["r2_corr"].min() - 0.02), 1.005)
    ax_b.set_title("(b) R2 vs. Noise Level (SNR)", fontsize=11, fontweight="bold")
    ax_b.grid(axis="y", linestyle="--", alpha=0.4)

    # (c) Scatter plot nối từng cặp (I^1, I^2) ở SNR=0.125
    ax_c = fig.add_subplot(gs[1, 0])
    est1, est2 = low_snr_eval["psi1_est"], low_snr_eval["psi2_est"]
    gt1, gt2 = low_snr_eval["psi1_gt"], low_snr_eval["psi2_gt"]

    for i in range(len(est1)):
        ax_c.plot(
            [est1[i], est2[i]],
            [gt1[i], gt2[i]],
            color="#1f77b4",
            alpha=0.25,
            linewidth=0.6,
        )
    ax_c.scatter(
        np.concatenate([est1, est2]),
        np.concatenate([gt1, gt2]),
        s=6,
        color="#1f77b4",
        alpha=0.75,
    )
    ax_c.text(
        0.05,
        0.90,
        f"SNR=0.125\nR2={low_snr_eval['metrics']['r2_corr']:.4f}",
        transform=ax_c.transAxes,
        fontsize=10,
        bbox=dict(facecolor="white", alpha=0.75, edgecolor="none"),
    )
    ax_c.set_xlabel("Estimated $\\psi$", fontsize=11)
    ax_c.set_ylabel("Ground truth $\\psi$", fontsize=11)
    ax_c.set_title(
        "(c) Group-level Correlation (SNR=0.125)", fontsize=11, fontweight="bold"
    )
    ax_c.grid(linestyle="--", alpha=0.3)

    # (d) Developmental pattern Eq. (7) ở SNR=0.125
    ax_d = fig.add_subplot(gs[1, 1])
    im_d = ax_d.imshow(low_snr_eval["dev_pattern"], cmap="viridis")
    ax_d.set_title(
        "(d) Developmental Pattern Identified by LSSL", fontsize=11, fontweight="bold"
    )
    ax_d.text(
        0.04,
        0.90,
        "SNR=0.125",
        transform=ax_d.transAxes,
        color="white",
        fontsize=10,
        fontweight="bold",
    )
    ax_d.axis("off")
    fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Chạy thí nghiệm Synthetic 2D của LSSL và vẽ Fig. 3"
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=10,
        help="Số lần lặp mỗi mức SNR (mặc định: 10)",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Số epoch mỗi lượt (mặc định: 100)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Kích thước mini-batch (mặc định: 32)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate Adam (mặc định: 1e-3)"
    )
    parser.add_argument(
        "--lam", type=float, default=1.0, help="Trọng số cosine loss (mặc định: 1.0)"
    )
    parser.add_argument(
        "--out-dir", type=str, default="outputs/synthetic", help="Thư mục lưu kết quả"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Thiết bị chạy: {device} | Epochs: {args.epochs} | Seeds/SNR: {args.num_seeds}"
    )
    t0 = time.time()

    records = []
    sample_pair_snr8 = None
    low_snr_runs = []

    for snr in SNR_LEVELS:
        snr_r2s = []
        for s_idx in range(args.num_seeds):
            seed = 1000 + s_idx
            eval_out, ds = train_one_run(
                snr=snr,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                lam=args.lam,
                device=device,
            )
            m = eval_out["metrics"]
            snr_r2s.append(m["r2_corr"])
            records.append(
                {
                    "snr": snr,
                    "seed": seed,
                    "r2_corr": m["r2_corr"],
                    "r2_sklearn": m["r2_sklearn"],
                    "pearson_r": m["pearson_r"],
                    "final_recon_loss": eval_out["final_recon_loss"],
                    "final_cos_sim": eval_out["final_cos_sim"],
                }
            )

            if snr == 8.0 and s_idx == 0:
                # Chọn 1 cặp có delta_psi rõ ràng để vẽ Fig. 3(a)
                best_idx = int(np.argmax(ds.psi_2 - ds.psi_1))
                sample_pair_snr8 = (ds.img_1[best_idx], ds.img_2[best_idx])

            if snr == 0.125:
                low_snr_runs.append(eval_out)

        print(
            f"SNR={snr:<5} | R2 = {np.mean(snr_r2s):.4f} ± {np.std(snr_r2s):.4f} "
            f"(min={np.min(snr_r2s):.4f}, max={np.max(snr_r2s):.4f})"
        )

    df = pd.DataFrame(records)
    csv_path = out_dir / "results_r2.csv"
    df.to_csv(csv_path, index=False)

    # Chọn run có R2 trung vị tại SNR=0.125 để vẽ Fig. 3(c) & (d) khách quan
    low_snr_runs.sort(key=lambda d: d["metrics"]["r2_corr"])
    median_low_snr = low_snr_runs[len(low_snr_runs) // 2]

    fig_path = out_dir / "fig3_reproduction.png"
    plot_fig3(df, sample_pair_snr8, median_low_snr, fig_path)

    # Kiểm tra tự động tiêu chí đạt chuẩn của bài báo
    r2_low = df[df["snr"] == 0.125]["r2_corr"].mean()
    r2_high = df[df["snr"] == 8.0]["r2_corr"].mean()

    print("\n--- TỔNG KẾT KIỂM CHỨNG ---")
    print(f"Thời gian chạy: {time.time() - t0:.1f}s")
    print(
        f"Mean R2 @ SNR=0.125 : {r2_low:.4f} (Mục tiêu > 0.90) -> {'ĐẠT' if r2_low > 0.90 else 'CẦN KIỂM TRA'}"
    )
    print(
        f"Mean R2 @ SNR=8.0   : {r2_high:.4f} (Mục tiêu ≈ 0.99) -> {'ĐẠT' if r2_high >= 0.985 else 'CẦN KIỂM TRA'}"
    )
    print(f"Đã lưu bảng số liệu : {csv_path}")
    print(f"Đã lưu hình Fig. 3  : {fig_path}")


if __name__ == "__main__":
    main()
