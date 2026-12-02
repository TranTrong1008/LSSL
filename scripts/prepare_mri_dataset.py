import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import build_longitudinal_pairs
from src.data.mri_preprocess import (
    preprocess_already_stripped_volume,
    preprocess_raw_mri_full,
)


def save_qc_grid(
    volumes: np.ndarray, meta_df: pd.DataFrame, out_path: Path, n_samples: int = 6
) -> None:
    """Xuất lát cắt giữa 3 mặt phẳng (Axial/Coronal/Sagittal) để kiểm tra chất lượng tiền xử lý."""
    n = min(n_samples, len(volumes))
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), dpi=140)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    sample_idxs = np.linspace(0, len(volumes) - 1, n, dtype=int)
    for row_i, vol_idx in enumerate(sample_idxs):
        vol = volumes[vol_idx].astype(np.float32)
        d, h, w = vol.shape
        slices = [vol[d // 2, :, :], vol[:, h // 2, :], vol[:, :, w // 2]]
        titles = ["Sagittal", "Coronal", "Axial"]
        meta_row = meta_df.iloc[vol_idx]

        for col_i, (sl, title) in enumerate(zip(slices, titles)):
            ax = axes[row_i, col_i]
            ax.imshow(np.rot90(sl), cmap="gray", vmin=-2.5, vmax=2.5)
            ax.axis("off")
            if row_i == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(
                    f"{meta_row['subject_id']}\nAge={meta_row['age']:.1f}", fontsize=9
                )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Tiền xử lý 3D MRI và đóng gói thành .npy + pairs.csv"
    )
    parser.add_argument(
        "--manifest", type=str, required=True, help="Đường dẫn raw_manifest.csv"
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Thư mục lưu đầu ra")
    parser.add_argument("--mode", choices=["full", "already_stripped"], default="full")
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="Đường dẫn MNI152 template .nii.gz (khi mode=full)",
    )
    parser.add_argument(
        "--template-mask",
        type=str,
        default=None,
        help="Đường dẫn MNI152 brain mask .nii.gz",
    )
    parser.add_argument(
        "--skull-strip", choices=["hdbet", "template_mask"], default="hdbet"
    )
    parser.add_argument(
        "--hdbet-device", type=str, default="cpu", help="'cpu' hoặc 'cuda'"
    )
    parser.add_argument(
        "--size", type=int, default=64, help="Kích thước ảnh 3D đích (64 hoặc 80)"
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=1.0,
        help="Khoảng cách tối thiểu giữa 2 lần chụp (năm)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_shape = (args.size, args.size, args.size)

    raw_df = pd.read_csv(args.manifest)
    volumes_list = []
    valid_rows = []
    failed_logs = []

    for _, row in tqdm(raw_df.iterrows(), total=len(raw_df), desc="Preprocessing MRIs"):
        fpath = Path(row["file_path"])
        try:
            if args.mode == "already_stripped":
                vol = preprocess_already_stripped_volume(
                    fpath, target_shape=target_shape
                )
            else:
                if args.template is None:
                    raise ValueError("Chế độ --mode full bắt buộc truyền --template.")
                vol = preprocess_raw_mri_full(
                    file_path=fpath,
                    template_path=args.template,
                    target_shape=target_shape,
                    skull_strip_method=args.skull_strip,
                    hdbet_device=args.hdbet_device,
                    template_mask_path=args.template_mask,
                )

            volumes_list.append(vol.astype(np.float16))
            rec = row.to_dict()
            rec["volume_idx"] = len(volumes_list) - 1
            valid_rows.append(rec)
        except Exception as exc:
            failed_logs.append(
                {"scan_id": row.get("scan_id", str(fpath)), "error": str(exc)}
            )

    if not volumes_list:
        raise RuntimeError("Không có ảnh MRI nào được xử lý thành công.")

    volumes_arr = np.stack(volumes_list, axis=0)  # (N, size, size, size), float16
    meta_df = pd.DataFrame(valid_rows)
    pairs_df = build_longitudinal_pairs(meta_df, min_interval_years=args.min_interval)

    np.save(out_dir / "mri_volumes.npy", volumes_arr)
    meta_df.to_csv(out_dir / "metadata.csv", index=False)
    pairs_df.to_csv(out_dir / "pairs.csv", index=False)
    save_qc_grid(volumes_arr, meta_df, out_dir / "qc_slices.png")

    if failed_logs:
        pd.DataFrame(failed_logs).to_csv(out_dir / "failed_scans.csv", index=False)

    size_mb = volumes_arr.nbytes / (1024**2)
    print("\n--- TỔNG KẾT ĐÓNG GÓI 3D MRI ---")
    print(
        f"Tổng số ảnh thành công : {len(meta_df)} / {len(raw_df)} (lỗi: {len(failed_logs)})"
    )
    print(f"Số bệnh nhân duy nhất  : {meta_df['subject_id'].nunique()}")
    print(f"Số cặp >= {args.min_interval} năm     : {len(pairs_df)}")
    print(
        f"mri_volumes.npy        : shape={volumes_arr.shape}, dtype={volumes_arr.dtype}, dung lượng={size_mb:.1f} MB"
    )


if __name__ == "__main__":
    main()
