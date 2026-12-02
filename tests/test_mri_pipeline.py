import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import (
    MRIPairDataset,
    MRISequenceDataset,
    build_longitudinal_pairs,
    collate_longitudinal_sequences,
)
from src.data.mri_preprocess import resize_volume, zscore_within_mask
from src.losses import lssl_loss
from src.models.downstream import LongitudinalGRUClassifier
from src.models.lssl_3d import LSSL3D


def test_zscore_within_mask_and_resize():
    vol = np.zeros((32, 32, 32), dtype=np.float32)
    mask = np.zeros((32, 32, 32), dtype=np.float32)
    mask[8:24, 8:24, 8:24] = 1.0
    rng = np.random.default_rng(42)
    vol[mask > 0.5] = rng.normal(loc=120.0, scale=25.0, size=int(mask.sum()))

    normed = zscore_within_mask(vol, mask)
    assert np.allclose(normed[mask < 0.5], 0.0)
    assert abs(normed[mask > 0.5].mean()) < 1e-5
    assert abs(normed[mask > 0.5].std() - 1.0) < 1e-5

    resized = resize_volume(normed, target_shape=(64, 64, 64), order=1)
    assert resized.shape == (64, 64, 64)


def test_pairing_and_3d_model_integration(tmp_path: Path):
    # Giả lập 3 bệnh nhân: S1 (3 ảnh cách nhau 0.5 và 1.5 năm), S2 (2 ảnh cách 2.0 năm), S3 (chỉ 1 ảnh)
    meta = pd.DataFrame(
        [
            {"volume_idx": 0, "subject_id": "S1", "age": 70.0, "diagnosis": "CN"},
            {"volume_idx": 1, "subject_id": "S1", "age": 70.5, "diagnosis": "CN"},
            {"volume_idx": 2, "subject_id": "S1", "age": 72.0, "diagnosis": "CN"},
            {"volume_idx": 3, "subject_id": "S2", "age": 75.0, "diagnosis": "AD"},
            {"volume_idx": 4, "subject_id": "S2", "age": 77.0, "diagnosis": "AD"},
            {"volume_idx": 5, "subject_id": "S3", "age": 80.0, "diagnosis": "AD"},
        ]
    )
    pairs = build_longitudinal_pairs(meta, min_interval_years=1.0)
    # S1: (70.0, 72.0) và (70.5, 72.0) = 2 cặp; S2: (75.0, 77.0) = 1 cặp; S3: 0 cặp -> Tổng = 3 cặp
    assert len(pairs) == 3
    assert (pairs["delta_age"] >= 1.0).all()

    volumes = np.random.randn(6, 64, 64, 64).astype(np.float16)
    vol_path = tmp_path / "mri_volumes.npy"
    pairs_path = tmp_path / "pairs.csv"
    np.save(vol_path, volumes)
    pairs.to_csv(pairs_path, index=False)

    # Kiểm tra MRIPairDataset -> LSSL3D -> lssl_loss
    pair_ds = MRIPairDataset(vol_path, pairs_path, in_memory=True)
    x_t, x_s, _, _ = next(iter(DataLoader(pair_ds, batch_size=2)))
    model_3d = LSSL3D(input_size=64, latent_dim=512)
    r_t, r_s, z_t, z_s, tau = model_3d(x_t, x_s)
    loss, _, _ = lssl_loss(x_t, x_s, r_t, r_s, z_t, z_s, tau, lam=1.0)
    assert torch.isfinite(loss)

    # Kiểm tra MRISequenceDataset -> collate -> LongitudinalGRUClassifier
    seq_ds = MRISequenceDataset(volumes, meta, label_map={"CN": 0, "AD": 1})
    seq_loader = DataLoader(
        seq_ds, batch_size=3, collate_fn=collate_longitudinal_sequences
    )
    x_pad, y_pad, lengths, _, _ = next(iter(seq_loader))
    rnn_clf = LongitudinalGRUClassifier(
        model_3d.encoder, num_classes=2, freeze_encoder=True
    )
    logits = rnn_clf(x_pad, lengths)
    assert logits.shape == (3, 3, 2)
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100)(
        logits.view(-1, 2), y_pad.view(-1)
    )
    assert torch.isfinite(ce)
