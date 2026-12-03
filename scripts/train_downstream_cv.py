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
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.downstream import (
    DownstreamCNN3D,
    DownstreamCNNRNN3D,
    load_pretrained_encoder,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_binary_metadata(
    meta_df: pd.DataFrame, include_converted: bool = False
) -> tuple[pd.DataFrame, str]:
    """Lọc và ánh xạ nhãn nhị phân (0=Control, 1=Disease) cho OASIS-2 hoặc ADNI1."""
    df = meta_df.copy()
    df["diagnosis"] = df["diagnosis"].astype(str).str.strip()
    uniq = set(df["diagnosis"].unique())

    if {"Nondemented", "Demented"}.issubset(uniq):
        neg_set = {"Nondemented"}
        pos_set = {"Demented", "Converted"} if include_converted else {"Demented"}
        task_name = (
            "Nondemented vs Demented (+Converted)"
            if include_converted
            else "Nondemented vs Demented"
        )
    elif {"CN", "AD"}.issubset(uniq):
        neg_set, pos_set = {"CN"}, {"AD"}
        task_name = "CN vs AD"
    elif {"NC", "AD"}.issubset(uniq):
        neg_set, pos_set = {"NC"}, {"AD"}
        task_name = "NC vs AD"
    else:
        raise ValueError(
            f"Không nhận diện được cặp nhãn nhị phân từ các lớp: {sorted(uniq)}"
        )

    valid_classes = neg_set | pos_set
    df = df[df["diagnosis"].isin(valid_classes)].copy().reset_index(drop=True)
    df["label"] = df["diagnosis"].isin(pos_set).astype(int)

    # Đảm bảo mỗi subject có đúng 1 nhãn nhất quán cho StratifiedGroupKFold
    subj_label = df.groupby("subject_id")["label"].max()
    df["label"] = df["subject_id"].map(subj_label).astype(int)
    return df, task_name


def augment_volume_3d(
    x: torch.Tensor, max_shift: int = 2, flip_prob: float = 0.5
) -> torch.Tensor:
    """Tăng cường dữ liệu 3D cho 1 ảnh (1, D, H, W) hoặc 1 chuỗi (T, 1, D, H, W) đồng nhất."""
    if flip_prob > 0 and torch.rand(1).item() < flip_prob:
        x = torch.flip(x, dims=[-3])  # Lật trục trái-phải (Sagittal)
    if max_shift > 0:
        shifts = tuple(
            int(torch.randint(-max_shift, max_shift + 1, (1,)).item()) for _ in range(3)
        )
        if any(s != 0 for s in shifts):
            x = torch.roll(x, shifts=shifts, dims=(-3, -2, -1))
    return x


class ScanClassificationDataset(Dataset):
    """Dataset mức ảnh đơn lẻ cho nhánh CNN."""

    def __init__(self, volumes: np.ndarray, df: pd.DataFrame, augment: bool = False):
        self.volumes = volumes
        self.vol_indices = df["volume_idx"].to_numpy(dtype=np.int64)
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.vol_indices)

    def __getitem__(self, idx: int):
        vol = np.array(self.volumes[self.vol_indices[idx]], dtype=np.float32)
        x = torch.from_numpy(vol).unsqueeze(0)  # (1, D, H, W)
        if self.augment:
            x = augment_volume_3d(x)
        return x, torch.tensor(self.labels[idx], dtype=torch.float32)


class SubjectSequenceDataset(Dataset):
    """Dataset mức chuỗi dọc thời gian (sắp xếp theo tuổi tăng dần) cho nhánh CNN+RNN."""

    def __init__(self, volumes: np.ndarray, df: pd.DataFrame, augment: bool = False):
        self.volumes = volumes
        self.augment = augment
        self.sequences: list[tuple[list[int], float]] = []

        for _, grp in df.groupby("subject_id", sort=True):
            grp_sorted = grp.sort_values("age")
            v_idxs = grp_sorted["volume_idx"].astype(int).tolist()
            label = float(grp_sorted["label"].iloc[0])
            self.sequences.append((v_idxs, label))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        v_idxs, label = self.sequences[idx]
        vols = [np.array(self.volumes[vi], dtype=np.float32) for vi in v_idxs]
        seq = torch.from_numpy(np.stack(vols, axis=0)).unsqueeze(1)  # (T, 1, D, H, W)
        if self.augment:
            # Áp dụng CÙNG phép biến đổi cho toàn bộ chuỗi của 1 bệnh nhân
            seq = augment_volume_3d(seq)
        return seq, torch.tensor(label, dtype=torch.float32)


def collate_subject_sequences(batch):
    """Gộp danh sách chuỗi (T_i, 1, D, H, W) thành 1 tensor phẳng (sum(T_i), 1, D, H, W)."""
    seqs, labels = zip(*batch)
    lengths = torch.tensor([s.size(0) for s in seqs], dtype=torch.long)
    flat_scans = torch.cat(seqs, dim=0)
    labels_t = torch.stack(labels, dim=0)
    return flat_scans, lengths, labels_t


def compute_classification_metrics(
    y_true: np.ndarray, probs: np.ndarray
) -> dict[str, float]:
    auc = (
        float(roc_auc_score(y_true, probs))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )
    best_bacc = -1.0
    best_preds = (probs >= 0.5).astype(int)

    for th in np.linspace(0.15, 0.85, 71):
        preds_th = (probs >= th).astype(int)
        bacc_th = float(balanced_accuracy_score(y_true, preds_th))
        if bacc_th > best_bacc:
            best_bacc = bacc_th
            best_preds = preds_th

    tn, fp, fn, tp = confusion_matrix(y_true, best_preds, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {"bacc": best_bacc, "auc": auc, "sens": sens, "spec": spec}


def build_optimizer(
    model: nn.Module,
    freeze_encoder: bool,
    lr_head: float,
    lr_encoder: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if freeze_encoder:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=lr_head, weight_decay=weight_decay)

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [
        p for p in model.parameters() if id(p) not in enc_ids and p.requires_grad
    ]
    return torch.optim.Adam(
        [
            {"params": enc_params, "lr": lr_encoder},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )


def run_single_fold(
    config_name: str,
    arch: str,
    freeze_encoder: bool,
    use_pretrained: bool,
    fold_idx: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    volumes: np.ndarray,
    checkpoint_path: Path | None,
    input_size: int,
    latent_dim: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict], dict]:
    set_seed(args.seed + fold_idx * 100)
    use_amp = device.type == "cuda"

    if arch == "cnn":
        train_ds = ScanClassificationDataset(volumes, train_df, augment=args.augment)
        val_ds = ScanClassificationDataset(volumes, val_df, augment=False)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=use_amp,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=use_amp,
        )
        model = DownstreamCNN3D(
            input_size=input_size,
            latent_dim=latent_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            freeze_encoder=freeze_encoder,
        ).to(device)
        y_train_counts = train_df["label"].to_numpy()
    else:
        train_ds = SubjectSequenceDataset(volumes, train_df, augment=args.augment)
        val_ds = SubjectSequenceDataset(volumes, val_df, augment=False)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.rnn_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=use_amp,
            collate_fn=collate_subject_sequences,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.rnn_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=use_amp,
            collate_fn=collate_subject_sequences,
        )
        model = DownstreamCNNRNN3D(
            input_size=input_size,
            latent_dim=latent_dim,
            rnn_hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            freeze_encoder=freeze_encoder,
        ).to(device)
        y_train_counts = np.array([lbl for _, lbl in train_ds.sequences], dtype=int)

    if use_pretrained:
        if checkpoint_path is None:
            raise ValueError("Cấu hình LSSL yêu cầu truyền --checkpoint.")
        load_pretrained_encoder(model.encoder, checkpoint_path, device=device)

    n_pos = int((y_train_counts == 1).sum())
    n_neg = int((y_train_counts == 0).sum())
    pos_weight = torch.tensor(
        [n_neg / max(n_pos, 1)], dtype=torch.float32, device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = build_optimizer(
        model=model,
        freeze_encoder=freeze_encoder,
        lr_head=args.lr_head,
        lr_encoder=args.lr_encoder if use_pretrained else args.lr_head,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epoch_records = []
    best_record = None

    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        model.train()
        train_loss_sum = 0.0
        n_train = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if arch == "cnn":
                    x, y = batch
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    logits = model(x)
                else:
                    flat_scans, lengths, y = batch
                    flat_scans = flat_scans.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    logits = model(flat_scans, lengths)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = y.size(0)
            train_loss_sum += float(loss.item()) * bs
            n_train += bs

        # --- Validation ---
        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        all_probs, all_targets = [], []

        with torch.no_grad():
            for batch in val_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    if arch == "cnn":
                        x, y = batch
                        x = x.to(device, non_blocking=True)
                        y = y.to(device, non_blocking=True)
                        logits = model(x)
                    else:
                        flat_scans, lengths, y = batch
                        flat_scans = flat_scans.to(device, non_blocking=True)
                        y = y.to(device, non_blocking=True)
                        logits = model(flat_scans, lengths)
                    loss = criterion(logits, y)

                probs = torch.sigmoid(logits.float()).cpu().numpy()
                all_probs.append(probs)
                all_targets.append(y.cpu().numpy())
                bs = y.size(0)
                val_loss_sum += float(loss.item()) * bs
                n_val += bs

        y_true = np.concatenate(all_targets).astype(int)
        y_prob = np.concatenate(all_probs)
        metrics = compute_classification_metrics(y_true, y_prob)

        rec = {
            "config": config_name,
            "arch": arch,
            "mode": "frozen" if freeze_encoder else "finetuned",
            "pretrained": use_pretrained,
            "fold": fold_idx,
            "epoch": epoch,
            "train_loss": train_loss_sum / max(n_train, 1),
            "val_loss": val_loss_sum / max(n_val, 1),
            "val_bacc": metrics["bacc"],
            "val_auc": metrics["auc"],
            "val_sens": metrics["sens"],
            "val_spec": metrics["spec"],
        }
        epoch_records.append(rec)

        if best_record is None or rec["val_bacc"] > best_record["val_bacc"]:
            best_record = rec.copy()

    final_rec = epoch_records[-1]
    fold_summary = {
        "config": config_name,
        "fold": fold_idx,
        "best_epoch": best_record["epoch"],
        "best_bacc": best_record["val_bacc"],
        "best_auc": best_record["val_auc"],
        "best_sens": best_record["val_sens"],
        "best_spec": best_record["val_spec"],
        "final_bacc": final_rec["val_bacc"],
        "final_auc": final_rec["val_auc"],
    }
    return epoch_records, fold_summary


def plot_fig7(
    hist_df: pd.DataFrame, fold_df: pd.DataFrame, task_name: str, out_path: Path
) -> None:
    """Vẽ Fig. 7: Đường hội tụ bAcc theo 45 epoch (Mean ± SEM qua 5 folds) & so sánh Best bAcc."""
    styles = {
        "lssl_cnn_frozen": {
            "label": "LSSL CNN (frozen)",
            "color": "#1f77b4",
            "ls": "--",
        },
        "lssl_cnn_finetuned": {
            "label": "LSSL CNN (fine-tuned)",
            "color": "#1f77b4",
            "ls": "-",
        },
        "lssl_cnnrnn_frozen": {
            "label": "LSSL CNN+RNN (frozen)",
            "color": "#d62728",
            "ls": "--",
        },
        "lssl_cnnrnn_finetuned": {
            "label": "LSSL CNN+RNN (fine-tuned)",
            "color": "#d62728",
            "ls": "-",
        },
        "scratch_cnn": {"label": "Scratch CNN", "color": "#7f7f7f", "ls": ":"},
        "scratch_cnnrnn": {"label": "Scratch CNN+RNN", "color": "#2ca02c", "ls": ":"},
    }

    configs = list(dict.fromkeys(hist_df["config"].tolist()))
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 5.5), dpi=150, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # --- Panel A: Đường hội tụ bAcc qua 45 epochs ---
    ax = axes[0]
    for cfg in configs:
        sub = hist_df[hist_df["config"] == cfg]
        grp = sub.groupby("epoch")["val_bacc"]
        epochs = grp.mean().index.to_numpy()
        mean_bacc = grp.mean().to_numpy() * 100.0
        sem_bacc = grp.sem().fillna(0.0).to_numpy() * 100.0

        st = styles.get(cfg, {"label": cfg, "color": None, "ls": "-"})
        ax.plot(
            epochs, mean_bacc, label=st["label"], color=st["color"], ls=st["ls"], lw=2.2
        )
        ax.fill_between(
            epochs,
            mean_bacc - sem_bacc,
            mean_bacc + sem_bacc,
            color=st["color"],
            alpha=0.14,
        )

    ax.axhline(50.0, color="gray", ls=":", lw=1.0, alpha=0.7)
    ax.set_title(f"(a) Fig. 7 — Validation bAcc Convergence (5-Fold CV, {task_name})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Balanced Accuracy (%)  [Mean ± SEM]")
    ax.set_xlim(1, int(hist_df["epoch"].max()))
    ax.set_ylim(45, 100)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.28)

    # --- Panel B: So sánh Best bAcc & Final bAcc (Mean ± SD qua 5 folds) ---
    ax2 = axes[1]
    x = np.arange(len(configs))
    width = 0.36
    best_means, best_stds, final_means, final_stds, labels = [], [], [], [], []

    for cfg in configs:
        sub_f = fold_df[fold_df["config"] == cfg]
        best_means.append(sub_f["best_bacc"].mean() * 100.0)
        best_stds.append(
            sub_f["best_bacc"].std(ddof=1) * 100.0 if len(sub_f) > 1 else 0.0
        )
        final_means.append(sub_f["final_bacc"].mean() * 100.0)
        final_stds.append(
            sub_f["final_bacc"].std(ddof=1) * 100.0 if len(sub_f) > 1 else 0.0
        )
        labels.append(styles.get(cfg, {"label": cfg})["label"].replace("LSSL ", ""))

    b1 = ax2.bar(
        x - width / 2,
        best_means,
        width,
        yerr=best_stds,
        capsize=4,
        label="Best bAcc (45 ep)",
        color="#4c72b0",
        alpha=0.88,
    )
    b2 = ax2.bar(
        x + width / 2,
        final_means,
        width,
        yerr=final_stds,
        capsize=4,
        label="Final bAcc (ep 45)",
        color="#dd8452",
        alpha=0.88,
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax2.set_ylabel("Balanced Accuracy (%)  [Mean ± SD]")
    ax2.set_title("(b) 5-Fold CV Summary Comparison")
    ax2.set_ylim(45, 105)
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Giai đoạn 4: Huấn luyện phân loại Downstream 5-Fold CV & vẽ Fig. 7"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Thư mục chứa mri_volumes.npy và metadata.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Đường dẫn best_lssl3d.pt từ Giai đoạn 3",
    )
    parser.add_argument(
        "--out-dir", type=str, required=True, help="Thư mục lưu kết quả CV và Fig. 7"
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--epochs",
        type=int,
        default=45,
        help="Số epoch mỗi fold để vẽ Fig. 7 (mặc định: 45)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size cho nhánh CNN (mức ảnh)"
    )
    parser.add_argument(
        "--rnn-batch-size",
        type=int,
        default=16,
        help="Batch size cho nhánh CNN+RNN (mức bệnh nhân)",
    )
    parser.add_argument(
        "--lr-head", type=float, default=1e-3, help="LR cho classifier/GRU"
    )
    parser.add_argument(
        "--lr-encoder", type=float, default=1e-4, help="LR cho encoder khi fine-tune"
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument(
        "--augment", action="store_true", help="Bật 3D augmentation cho tập train"
    )
    parser.add_argument(
        "--include-converted",
        action="store_true",
        help="Gộp nhóm Converted vào lớp dương tính (OASIS-2)",
    )
    parser.add_argument(
        "--include-scratch",
        action="store_true",
        help="Chạy thêm 2 cấu hình Scratch (CNN & CNN+RNN) để đối chiếu",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt_meta.get("config", {})
    input_size = int(cfg.get("input_size", 64))
    latent_dim = int(cfg.get("latent_dim", 512))

    volumes = np.load(data_dir / "mri_volumes.npy")
    raw_meta = pd.read_csv(data_dir / "metadata.csv")
    df, task_name = prepare_binary_metadata(
        raw_meta, include_converted=args.include_converted
    )

    n_subj = df["subject_id"].nunique()
    subj_counts = df.groupby("subject_id")["label"].first().value_counts().to_dict()
    print(f"Bài toán: {task_name} | Thiết bị: {device} | Epochs/fold: {args.epochs}")
    print(
        f"Dữ liệu: {len(df)} ảnh MRI | {n_subj} bệnh nhân | Phân bố bệnh nhân (0/1): {subj_counts}"
    )

    # Chia 5-Fold cố định bằng StratifiedGroupKFold (không rò rỉ subject_id)
    sgkf = StratifiedGroupKFold(
        n_splits=args.n_splits, shuffle=True, random_state=args.seed
    )
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    fold_assignments = np.full(len(df), -1, dtype=int)

    for fold_idx, (tr_idx, va_idx) in enumerate(
        sgkf.split(df, df["label"].to_numpy(), groups=df["subject_id"].to_numpy()),
        start=1,
    ):
        tr_df = df.iloc[tr_idx].reset_index(drop=True)
        va_df = df.iloc[va_idx].reset_index(drop=True)
        tr_subjs = set(tr_df["subject_id"].unique())
        va_subjs = set(va_df["subject_id"].unique())
        assert tr_subjs.isdisjoint(
            va_subjs
        ), f"Phát hiện rò rỉ subject_id ở Fold {fold_idx}!"
        fold_assignments[va_idx] = fold_idx
        folds.append((tr_df, va_df))

    df_splits = df[["subject_id", "scan_id", "age", "diagnosis", "label"]].copy()
    df_splits["val_fold"] = fold_assignments
    df_splits.to_csv(out_dir / "cv_splits.csv", index=False)

    # 4 cấu hình bắt buộc của LSSL (+ 2 baseline Scratch tùy chọn)
    experiments = [
        ("lssl_cnn_frozen", "cnn", True, True),
        ("lssl_cnn_finetuned", "cnn", False, True),
        ("lssl_cnnrnn_frozen", "cnnrnn", True, True),
        ("lssl_cnnrnn_finetuned", "cnnrnn", False, True),
    ]
    if args.include_scratch:
        experiments.extend(
            [
                ("scratch_cnn", "cnn", False, False),
                ("scratch_cnnrnn", "cnnrnn", False, False),
            ]
        )

    all_epoch_records: list[dict] = []
    all_fold_summaries: list[dict] = []
    t_all = time.time()

    for config_name, arch, freeze_enc, use_pre in experiments:
        t_cfg = time.time()
        print(
            f"\n=== Đang chạy cấu hình: {config_name} ({args.n_splits} folds x {args.epochs} epochs) ==="
        )
        cfg_best_baccs = []

        for fold_idx, (tr_df, va_df) in enumerate(folds, start=1):
            ep_recs, fold_sum = run_single_fold(
                config_name=config_name,
                arch=arch,
                freeze_encoder=freeze_enc,
                use_pretrained=use_pre,
                fold_idx=fold_idx,
                train_df=tr_df,
                val_df=va_df,
                volumes=volumes,
                checkpoint_path=ckpt_path if use_pre else None,
                input_size=input_size,
                latent_dim=latent_dim,
                args=args,
                device=device,
            )
            all_epoch_records.extend(ep_recs)
            all_fold_summaries.append(fold_sum)
            cfg_best_baccs.append(fold_sum["best_bacc"])
            print(
                f"  Fold {fold_idx}/{args.n_splits} | "
                f"Best bAcc={fold_sum['best_bacc']*100:.2f}% (ep {fold_sum['best_epoch']:02d}) | "
                f"AUC={fold_sum['best_auc']:.3f} | Final bAcc={fold_sum['final_bacc']*100:.2f}%"
            )

        mean_b = np.mean(cfg_best_baccs) * 100.0
        std_b = (
            np.std(cfg_best_baccs, ddof=1) * 100.0 if len(cfg_best_baccs) > 1 else 0.0
        )
        print(
            f"-> Xong {config_name} trong {time.time() - t_cfg:.1f}s | Mean Best bAcc = {mean_b:.2f}% ± {std_b:.2f}%"
        )

    hist_df = pd.DataFrame(all_epoch_records)
    fold_df = pd.DataFrame(all_fold_summaries)
    hist_df.to_csv(out_dir / "epoch_bacc_history.csv", index=False)
    fold_df.to_csv(out_dir / "fold_metrics.csv", index=False)

    # Tạo bảng tổng hợp Mean ± SD cho báo cáo (Table 1)
    summary_rows = []
    for cfg_name in [e[0] for e in experiments]:
        sub = fold_df[fold_df["config"] == cfg_name]
        summary_rows.append(
            {
                "config": cfg_name,
                "best_bacc_mean": sub["best_bacc"].mean() * 100.0,
                "best_bacc_std": (
                    sub["best_bacc"].std(ddof=1) * 100.0 if len(sub) > 1 else 0.0
                ),
                "final_bacc_mean": sub["final_bacc"].mean() * 100.0,
                "final_bacc_std": (
                    sub["final_bacc"].std(ddof=1) * 100.0 if len(sub) > 1 else 0.0
                ),
                "best_auc_mean": sub["best_auc"].mean(),
                "best_auc_std": sub["best_auc"].std(ddof=1) if len(sub) > 1 else 0.0,
                "best_sens_mean": sub["best_sens"].mean() * 100.0,
                "best_spec_mean": sub["best_spec"].mean() * 100.0,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary_table.csv", index=False)

    plot_fig7(hist_df, fold_df, task_name, out_dir / "fig7_convergence_bacc.png")

    with open(out_dir / "stage4_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(f"\n=== TỔNG KẾT GIAI ĐOẠN 4 ({(time.time() - t_all)/60:.2f} phút) ===")
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
