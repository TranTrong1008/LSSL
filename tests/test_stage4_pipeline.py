import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.downstream import DownstreamCNN3D, DownstreamCNNRNN3D
from src.models.lssl_3d import LSSL3D


def test_freeze_behavior_cnn_and_cnnrnn():
    x = torch.randn(4, 1, 64, 64, 64)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])

    # 1. CNN frozen không cập nhật encoder
    m_frozen = DownstreamCNN3D(
        input_size=64, latent_dim=16, hidden_dim=8, freeze_encoder=True
    )
    w_before = m_frozen.encoder.fc.weight.detach().clone()
    opt = torch.optim.Adam(
        [p for p in m_frozen.parameters() if p.requires_grad], lr=1e-2
    )
    loss = torch.nn.BCEWithLogitsLoss()(m_frozen(x), y)
    loss.backward()
    opt.step()
    assert torch.equal(w_before, m_frozen.encoder.fc.weight.detach())

    # 2. CNN+RNN fine-tuned cập nhật cả encoder và GRU
    m_rnn = DownstreamCNNRNN3D(
        input_size=64, latent_dim=16, rnn_hidden_dim=8, freeze_encoder=False
    )
    w_rnn_before = m_rnn.encoder.fc.weight.detach().clone()
    opt_rnn = torch.optim.Adam(m_rnn.parameters(), lr=1e-2)
    lengths = torch.tensor([2, 2], dtype=torch.long)
    y_subj = torch.tensor([0.0, 1.0])
    loss_rnn = torch.nn.BCEWithLogitsLoss()(m_rnn(x, lengths), y_subj)
    loss_rnn.backward()
    opt_rnn.step()
    assert not torch.equal(w_rnn_before, m_rnn.encoder.fc.weight.detach())


def test_stage4_cv_pipeline_smoke(tmp_path: Path):
    data_dir = tmp_path / "mri_data"
    out_dir = tmp_path / "stage4_out"
    data_dir.mkdir()

    # Giả lập 10 bệnh nhân (5 Nondemented, 5 Demented), mỗi người 2-3 lần chụp
    rng = np.random.default_rng(7)
    rows = []
    idx = 0
    for s in range(10):
        diag = "Nondemented" if s < 5 else "Demented"
        n_scans = 2 if s % 2 == 0 else 3
        for k in range(n_scans):
            rows.append(
                {
                    "volume_idx": idx,
                    "subject_id": f"OAS2_{s:04d}",
                    "scan_id": f"OAS2_{s:04d}_MR{k + 1}",
                    "age": 65.0 + s + k * 1.5,
                    "diagnosis": diag,
                    "sex": "M" if s % 2 == 0 else "F",
                }
            )
            idx += 1

    meta_df = pd.DataFrame(rows)
    volumes = rng.standard_normal((len(meta_df), 64, 64, 64)).astype(np.float16)
    np.save(data_dir / "mri_volumes.npy", volumes)
    meta_df.to_csv(data_dir / "metadata.csv", index=False)

    # Tạo checkpoint LSSL3D giả khớp cấu trúc Giai đoạn 3
    lssl = LSSL3D(input_size=64, latent_dim=16)
    ckpt_path = tmp_path / "best_lssl3d.pt"
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": lssl.state_dict(),
            "encoder_state_dict": lssl.encoder.state_dict(),
            "config": {"input_size": 64, "latent_dim": 16},
        },
        ckpt_path,
    )

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_downstream_cv.py"),
            "--data-dir",
            str(data_dir),
            "--checkpoint",
            str(ckpt_path),
            "--out-dir",
            str(out_dir),
            "--n-splits",
            "2",
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--rnn-batch-size",
            "4",
            "--hidden-dim",
            "8",
            "--num-workers",
            "0",
            "--augment",
        ],
        check=True,
    )

    assert (out_dir / "cv_splits.csv").exists()
    assert (out_dir / "epoch_bacc_history.csv").exists()
    assert (out_dir / "summary_table.csv").exists()
    assert (out_dir / "fig7_convergence_bacc.png").exists()

    # Xác minh không rò rỉ subject_id trong file cv_splits.csv
    splits = pd.read_csv(out_dir / "cv_splits.csv")
    assert (splits.groupby("subject_id")["val_fold"].nunique() == 1).all()

    hist = pd.read_csv(out_dir / "epoch_bacc_history.csv")
    assert set(hist["config"].unique()) == {
        "lssl_cnn_frozen",
        "lssl_cnn_finetuned",
        "lssl_cnnrnn_frozen",
        "lssl_cnnrnn_finetuned",
    }
