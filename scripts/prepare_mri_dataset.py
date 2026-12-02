import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    zscore_within_mask,
)


def _worker_phase1_denoise_n4(task: tuple) -> tuple[str, bool, str]:
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    import ants

    scan_id, file_path, out_n4_path, spacing_mm, skip_denoise = task
    try:
        img = ants.image_read(str(file_path))
        if img.dimension == 4:
            arr = img.numpy()[..., 0]
            img = ants.from_numpy(arr, spacing=img.spacing[:3], origin=img.origin[:3])

        img_2mm = ants.resample_image(
            img, (spacing_mm, spacing_mm, spacing_mm), use_voxels=False, interp_type=0
        )
        work_img = img_2mm if skip_denoise else ants.denoise_image(img_2mm)
        n4_img = ants.n4_bias_field_correction(work_img)
        ants.image_write(n4_img, str(out_n4_path))
        return scan_id, True, ""
    except Exception as exc:
        return scan_id, False, str(exc)


def _find_bet_mask(bet_dir: Path, scan_id: str) -> Path | None:
    """Tìm file mask tương ứng do HD-BET sinh ra."""
    for suffix in ("_bet.nii.gz", "_mask.nii.gz"):
        p = bet_dir / f"{scan_id}{suffix}"
        if p.exists():
            return p
    return None


def _worker_phase3_register_pack(task: tuple) -> tuple[str, np.ndarray | None, str]:
    """Pha 3: AffineFast -> Resize target_shape -> Z-score trong brain mask."""
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    import ants

    scan_id, brain_path, mask_path, template_path, target_shape = task
    try:
        fixed = ants.image_read(str(template_path))
        brain = ants.image_read(str(brain_path))

        if mask_path is not None and Path(mask_path).exists():
            mask = ants.image_read(str(mask_path))
        else:
            mask = brain.new_image_like((brain.numpy() > 0).astype(np.float32))

        reg = ants.registration(
            fixed=fixed,
            moving=brain,
            type_of_transform="AffineFast",
        )
        warped_brain = reg["warpedmovout"]
        warped_mask = ants.apply_transforms(
            fixed=fixed,
            moving=mask,
            transformlist=reg["fwdtransforms"],
            interpolator="nearestNeighbor",
        )

        brain_res = ants.resample_image(
            warped_brain, target_shape, use_voxels=True, interp_type=0
        )
        mask_res = ants.resample_image(
            warped_mask, target_shape, use_voxels=True, interp_type=1
        )

        vol = zscore_within_mask(brain_res.numpy(), mask_res.numpy()).astype(np.float16)
        return scan_id, vol, ""
    except Exception as exc:
        return scan_id, None, str(exc)


def save_qc_grid(
    volumes: np.ndarray, meta_df: pd.DataFrame, out_path: Path, n_samples: int = 6
) -> None:
    """Xuất lát cắt giữa 3 mặt phẳng (Sagittal/Coronal/Axial) để kiểm tra chất lượng."""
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


def run_full_batch_pipeline(
    raw_df: pd.DataFrame,
    template_path: Path,
    target_shape: tuple[int, int, int],
    work_dir: Path,
    workers: int,
    hdbet_device: str,
    spacing_mm: float,
    skip_denoise: bool = False,
) -> tuple[list[np.ndarray], list[dict], list[dict]]:
    n4_dir = work_dir / "stage1_n4"
    bet_dir = work_dir / "stage2_bet"
    n4_dir.mkdir(parents=True, exist_ok=True)
    bet_dir.mkdir(parents=True, exist_ok=True)

    row_by_scan = {str(r["scan_id"]): r.to_dict() for _, r in raw_df.iterrows()}
    failed_logs: list[dict] = []

    # --- PHA 1: Resample 2mm + Denoise + N4 song song ---
    t1 = time.time()
    p1_tasks = [
        (
            str(r["scan_id"]),
            str(r["file_path"]),
            str(n4_dir / f"{r['scan_id']}.nii.gz"),
            spacing_mm,
            skip_denoise,
        )
        for _, r in raw_df.iterrows()
    ]
    p1_ok_ids: list[str] = []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_phase1_denoise_n4, t) for t in p1_tasks]
        for fut in tqdm(
            as_completed(futures), total=len(futures), desc="Phase 1 (2mm+Denoise+N4)"
        ):
            scan_id, ok, err = fut.result()
            if ok:
                p1_ok_ids.append(scan_id)
            else:
                failed_logs.append(
                    {"scan_id": scan_id, "phase": "phase1_n4", "error": err}
                )

    print(
        f"Xong Pha 1: {len(p1_ok_ids)}/{len(raw_df)} ảnh trong {time.time() - t1:.1f}s"
    )
    if not p1_ok_ids:
        return [], [], failed_logs

    # --- PHA 2: Batch HD-BET 1 lần duy nhất cho cả thư mục ---
    t2 = time.time()
    cmd = [
        "hd-bet",
        "-i",
        str(n4_dir),
        "-o",
        str(bet_dir),
        "-device",
        hdbet_device,
        "--disable_tta",
        "--save_bet_mask",
    ]
    print(f"Đang chạy Pha 2 (Batch HD-BET trên {hdbet_device})...")
    subprocess.run(cmd, check=True)
    print(f"Xong Pha 2 trong {time.time() - t2:.1f}s")

    # --- PHA 3: AffineFast + Resize 64^3 + Z-score song song ---
    t3 = time.time()
    p3_tasks = []
    for scan_id in sorted(p1_ok_ids):
        brain_path = bet_dir / f"{scan_id}.nii.gz"
        if not brain_path.exists():
            failed_logs.append(
                {
                    "scan_id": scan_id,
                    "phase": "phase2_hdbet",
                    "error": "Missing BET output",
                }
            )
            continue
        mask_path = _find_bet_mask(bet_dir, scan_id)
        p3_tasks.append(
            (
                scan_id,
                str(brain_path),
                str(mask_path) if mask_path else None,
                str(template_path),
                target_shape,
            )
        )

    results_map: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_phase3_register_pack, t) for t in p3_tasks]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Phase 3 (Affine+Resize+Zscore)",
        ):
            scan_id, vol, err = fut.result()
            if vol is not None:
                results_map[scan_id] = vol
            else:
                failed_logs.append(
                    {"scan_id": scan_id, "phase": "phase3_reg", "error": err}
                )

    print(
        f"Xong Pha 3: {len(results_map)}/{len(p3_tasks)} ảnh trong {time.time() - t3:.1f}s"
    )

    # Giữ nguyên thứ tự gốc của manifest
    volumes_list: list[np.ndarray] = []
    valid_rows: list[dict] = []
    for _, r in raw_df.iterrows():
        sid = str(r["scan_id"])
        if sid in results_map:
            rec = row_by_scan[sid].copy()
            rec["volume_idx"] = len(volumes_list)
            volumes_list.append(results_map[sid])
            valid_rows.append(rec)

    return volumes_list, valid_rows, failed_logs


def main():
    parser = argparse.ArgumentParser(
        description="Tiền xử lý 3D MRI nhanh (3 pha) và đóng gói .npy + pairs.csv"
    )
    parser.add_argument(
        "--skip-denoise",
        action="store_true",
        help="Bỏ qua ants.denoise_image để tăng tốc Pha 1",
    )
    parser.add_argument(
        "--manifest", type=str, required=True, help="Đường dẫn raw_manifest.csv"
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Thư mục lưu đầu ra")
    parser.add_argument("--mode", choices=["full", "already_stripped"], default="full")
    parser.add_argument(
        "--template", type=str, default=None, help="Đường dẫn MNI152 template .nii.gz"
    )
    parser.add_argument(
        "--hdbet-device", type=str, default="cuda", help="'cuda' hoặc 'cpu'"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Số tiến trình CPU song song (mặc định: 4)",
    )
    parser.add_argument(
        "--spacing-mm",
        type=float,
        default=2.0,
        help="Độ phân giải resample trước Denoise/N4",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="/tmp/lssl_prep_work",
        help="Thư mục tạm trên /tmp",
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
    parser.add_argument(
        "--keep-temp", action="store_true", help="Giữ lại thư mục tạm sau khi xong"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_shape = (args.size, args.size, args.size)
    raw_df = pd.read_csv(args.manifest)

    t_all = time.time()
    if args.mode == "already_stripped":
        volumes_list, valid_rows, failed_logs = [], [], []
        for _, row in tqdm(
            raw_df.iterrows(), total=len(raw_df), desc="Preprocessing stripped MRIs"
        ):
            try:
                vol = preprocess_already_stripped_volume(
                    row["file_path"], target_shape=target_shape
                )
                volumes_list.append(vol.astype(np.float16))
                rec = row.to_dict()
                rec["volume_idx"] = len(volumes_list) - 1
                valid_rows.append(rec)
            except Exception as exc:
                failed_logs.append(
                    {
                        "scan_id": row.get("scan_id", ""),
                        "phase": "stripped",
                        "error": str(exc),
                    }
                )
    else:
        if args.template is None:
            raise ValueError("Chế độ --mode full bắt buộc truyền --template.")
        work_dir = Path(args.work_dir)
        if work_dir.exists():
            shutil.rmtree(work_dir)
        volumes_list, valid_rows, failed_logs = run_full_batch_pipeline(
            raw_df=raw_df,
            template_path=Path(args.template),
            target_shape=target_shape,
            work_dir=work_dir,
            workers=args.workers,
            hdbet_device=args.hdbet_device,
            spacing_mm=args.spacing_mm,
            skip_denoise=args.skip_denoise,
        )
        if not args.keep_temp and work_dir.exists():
            shutil.rmtree(work_dir)

    if not volumes_list:
        raise RuntimeError("Không có ảnh MRI nào được xử lý thành công.")

    volumes_arr = np.stack(volumes_list, axis=0)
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
    print(f"Tổng thời gian         : {(time.time() - t_all) / 60:.1f} phút")
    print(
        f"Ảnh thành công         : {len(meta_df)} / {len(raw_df)} (lỗi: {len(failed_logs)})"
    )
    print(f"Số bệnh nhân duy nhất  : {meta_df['subject_id'].nunique()}")
    print(f"Số cặp >= {args.min_interval} năm     : {len(pairs_df)}")
    print(
        f"mri_volumes.npy        : shape={volumes_arr.shape}, dtype={volumes_arr.dtype}, dung lượng={size_mb:.1f} MB"
    )


if __name__ == "__main__":
    main()
