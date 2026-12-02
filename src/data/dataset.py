from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def build_longitudinal_pairs(
    meta_df: pd.DataFrame,
    min_interval_years: float = 1.0,
) -> pd.DataFrame:
    """
    Tạo tập cặp S = {<I^t, I^s>} cùng subject_id với age_s - age_t >= min_interval_years (Section 4.1).
    Bệnh nhân chỉ có 1 lần chụp sẽ tự động bị bỏ qua khỏi tập pre-train.
    """
    required = {"volume_idx", "subject_id", "age"}
    missing = required - set(meta_df.columns)
    if missing:
        raise ValueError(f"metadata.csv thiếu các cột bắt buộc: {missing}")

    pairs = []
    for subj_id, grp in meta_df.groupby("subject_id"):
        grp_sorted = grp.sort_values("age").reset_index(drop=True)
        n = len(grp_sorted)
        if n < 2:
            continue
        for i in range(n):
            for j in range(i + 1, n):
                age_t = float(grp_sorted.loc[i, "age"])
                age_s = float(grp_sorted.loc[j, "age"])
                delta = age_s - age_t
                if delta >= min_interval_years:
                    pairs.append(
                        {
                            "subject_id": subj_id,
                            "idx_t": int(grp_sorted.loc[i, "volume_idx"]),
                            "idx_s": int(grp_sorted.loc[j, "volume_idx"]),
                            "age_t": age_t,
                            "age_s": age_s,
                            "delta_age": round(delta, 4),
                            "diagnosis": (
                                grp_sorted.loc[i, "diagnosis"]
                                if "diagnosis" in grp_sorted.columns
                                else "Unknown"
                            ),
                        }
                    )
    return pd.DataFrame(pairs)


class MRIPairDataset(Dataset):
    """Dùng cho Pre-training LSSL 3D (trả về từng cặp I^t, I^s)."""

    def __init__(
        self,
        volumes_path: str | Path,
        pairs_csv: str | Path,
        in_memory: bool = True,
    ):
        self.volumes = np.load(volumes_path, mmap_mode=None if in_memory else "r")
        self.pairs = pd.read_csv(pairs_csv)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        row = self.pairs.iloc[idx]
        x_t = torch.from_numpy(
            np.array(self.volumes[int(row["idx_t"])], dtype=np.float32)
        ).unsqueeze(0)
        x_s = torch.from_numpy(
            np.array(self.volumes[int(row["idx_s"])], dtype=np.float32)
        ).unsqueeze(0)
        age_t = torch.tensor(float(row["age_t"]), dtype=torch.float32)
        age_s = torch.tensor(float(row["age_s"]), dtype=torch.float32)
        return x_t, x_s, age_t, age_s


class MRISingleDataset(Dataset):
    """Dùng cho trích xuất Brain Age và phân loại Cross-sectional (CNN + MLP)."""

    def __init__(
        self,
        volumes: np.ndarray,
        meta_df: pd.DataFrame,
        label_map: Optional[dict[str, int]] = None,
    ):
        self.volumes = volumes
        self.meta = meta_df.reset_index(drop=True)
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int):
        row = self.meta.iloc[idx]
        x = torch.from_numpy(
            np.array(self.volumes[int(row["volume_idx"])], dtype=np.float32)
        ).unsqueeze(0)
        label = (
            int(self.label_map[row["diagnosis"]]) if self.label_map is not None else -1
        )
        age = float(row["age"])
        return (
            x,
            torch.tensor(label, dtype=torch.long),
            torch.tensor(age, dtype=torch.float32),
            str(row["subject_id"]),
        )


class MRISequenceDataset(Dataset):
    """Dùng cho phân loại Longitudinal (CNN + GRU) và CPC."""

    def __init__(
        self,
        volumes: np.ndarray,
        meta_df: pd.DataFrame,
        label_map: dict[str, int],
    ):
        self.volumes = volumes
        self.label_map = label_map
        self.sequences = []

        for subj_id, grp in meta_df.groupby("subject_id"):
            grp_sorted = grp.sort_values("age").reset_index(drop=True)
            indices = grp_sorted["volume_idx"].astype(int).tolist()
            labels = [self.label_map[d] for d in grp_sorted["diagnosis"].tolist()]
            ages = grp_sorted["age"].astype(float).tolist()
            self.sequences.append((str(subj_id), indices, labels, ages))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        subj_id, indices, labels, ages = self.sequences[idx]
        imgs = [np.array(self.volumes[i], dtype=np.float32) for i in indices]
        x_seq = torch.from_numpy(np.stack(imgs, axis=0)).unsqueeze(1)  # (T, 1, D, H, W)
        y_seq = torch.tensor(labels, dtype=torch.long)  # (T,)
        age_seq = torch.tensor(ages, dtype=torch.float32)  # (T,)
        return x_seq, y_seq, age_seq, subj_id


def collate_longitudinal_sequences(batch):
    """
    Pad chuỗi MRI có độ dài khác nhau về T_max trong batch.
    Nhãn padding đặt bằng -100 để CrossEntropyLoss(ignore_index=-100) bỏ qua.
    """
    batch_size = len(batch)
    lengths = torch.tensor([item[0].shape[0] for item in batch], dtype=torch.long)
    t_max = int(lengths.max().item())
    spatial_shape = batch[0][0].shape[1:]  # (1, D, H, W)

    x_padded = torch.zeros((batch_size, t_max, *spatial_shape), dtype=torch.float32)
    y_padded = torch.full((batch_size, t_max), fill_value=-100, dtype=torch.long)
    ages_padded = torch.zeros((batch_size, t_max), dtype=torch.float32)
    subject_ids = []

    for i, (x_seq, y_seq, age_seq, subj_id) in enumerate(batch):
        t = x_seq.shape[0]
        x_padded[i, :t] = x_seq
        y_padded[i, :t] = y_seq
        ages_padded[i, :t] = age_seq
        subject_ids.append(subj_id)

    return x_padded, y_padded, lengths, ages_padded, subject_ids
