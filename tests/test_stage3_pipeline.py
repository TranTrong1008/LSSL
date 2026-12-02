import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import build_longitudinal_pairs


def test_stage3_train_and_eval_smoke(tmp_path: Path):
    data_dir = tmp_path / "mri_data"
    train_out = tmp_path / "train_out"
    eval_out = tmp_path / "eval_out"
    data_dir.mkdir()

    # Giả lập 8 bệnh nhân x 2 lần chụp (16 ảnh 64^3) gồm Nondemented và Demented
    rng = np.random.default_rng(0)
    rows = []
    idx = 0
    for s in range(8):
        diag = "Nondemented" if s < 4 else "Demented"
        sex = "M" if s % 2 == 0 else "F"
        base_age = 65.0 + s * 2.0
        for dt in (0.0, 2.0):
            rows.append(
                {
                    "volume_idx": idx,
                    "subject_id": f"SUBJ_{s:02d}",
                    "scan_id": f"SUBJ_{s:02d}_MR{int(dt)}",
                    "age": base_age + dt,
                    "diagnosis": diag,
                    "sex": sex,
                }
            )
            idx += 1

    meta_df = pd.DataFrame(rows)
    pairs_df = build_longitudinal_pairs(meta_df, min_interval_years=1.0)
    volumes = rng.standard_normal((len(meta_df), 64, 64, 64)).astype(np.float16)

    np.save(data_dir / "mri_volumes.npy", volumes)
    meta_df.to_csv(data_dir / "metadata.csv", index=False)
    pairs_df.to_csv(data_dir / "pairs.csv", index=False)

    # 1. Chạy thử train_lssl_3d.py (2 epochs trên CPU)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_lssl_3d.py"),
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(train_out),
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--latent-dim",
            "32",
            "--num-workers",
            "0",
            "--augment",
        ],
        check=True,
    )
    assert (train_out / "best_lssl3d.pt").exists()
    assert (train_out / "training_curves.png").exists()

    # 2. Chạy thử eval_lssl_3d.py
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/eval_lssl_3d.py"),
            "--data-dir",
            str(data_dir),
            "--checkpoint",
            str(train_out / "best_lssl3d.pt"),
            "--out-dir",
            str(eval_out),
            "--batch-size",
            "4",
        ],
        check=True,
    )
    assert (eval_out / "fig4_brain_age_analysis.png").exists()
    assert (eval_out / "fig6_mean_brain_aging.png").exists()
    assert (eval_out / "stats_report.txt").exists()
