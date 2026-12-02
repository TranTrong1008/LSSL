from pathlib import Path
from typing import Optional
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


def zscore_within_mask(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Chuẩn hóa Z-score CHỈ trên các voxel nằm trong brain mask (Section 4.1).
    Vùng nền ngoài sọ được giữ bằng 0.0 để không làm lệch phân bố cường độ não.
    """
    vol = volume.astype(np.float32, copy=False)
    mask_bool = mask > 0.5
    if not np.any(mask_bool):
        raise ValueError("Brain mask rỗng (không có voxel > 0.5).")

    brain_voxels = vol[mask_bool]
    mean = float(brain_voxels.mean())
    std = float(brain_voxels.std())
    if std < 1e-8:
        raise ValueError("Độ lệch chuẩn của cường độ trong brain mask gần bằng 0.")

    out = np.zeros_like(vol, dtype=np.float32)
    out[mask_bool] = (brain_voxels - mean) / std
    return out


def resize_volume(
    volume: np.ndarray,
    target_shape: tuple[int, int, int] = (64, 64, 64),
    order: int = 1,
) -> np.ndarray:
    """Resize mảng 3D về kích thước đích (64^3 hoặc 80^3). Dùng order=0 cho mask nhị phân."""
    if volume.ndim != 3:
        raise ValueError(f"Cần volume 3D, nhưng nhận shape {volume.shape}")
    zoom_factors = tuple(t / s for t, s in zip(target_shape, volume.shape))
    return zoom(volume, zoom_factors, order=order).astype(np.float32)


def load_nifti_as_3d(file_path: str | Path) -> np.ndarray:
    """Đọc file .nii, .nii.gz hoặc Analyze .img/.hdr và loại bỏ chiều thừa (ví dụ 4D singleton)."""
    img = nib.load(str(file_path))
    img = nib.as_closest_canonical(img)  # Chuẩn hóa hướng trục về RAS+
    data = np.asarray(img.get_fdata(), dtype=np.float32)
    data = np.squeeze(data)
    if data.ndim != 3:
        raise ValueError(
            f"File {file_path} sau khi squeeze có shape {data.shape}, không phải 3D."
        )
    return data


def preprocess_already_stripped_volume(
    file_path: str | Path,
    target_shape: tuple[int, int, int] = (64, 64, 64),
) -> np.ndarray:
    """
    Nhánh nhanh cho ảnh đã tách sọ và căn chỉnh sẵn (ví dụ OASIS-2 T88_111 *_masked_gfc.img).
    Chỉ thực hiện resize và Z-score trong vùng não (> 0).
    """
    vol = load_nifti_as_3d(file_path)
    mask = (vol > 0).astype(np.float32)
    vol_resized = resize_volume(vol, target_shape=target_shape, order=1)
    mask_resized = resize_volume(mask, target_shape=target_shape, order=0)
    return zscore_within_mask(vol_resized, mask_resized)


def _run_hdbet(
    input_nii: Path, output_nii: Path, device: str = "cpu"
) -> tuple[Path, Path]:
    """
    Gọi HD-BET (PyTorch) để tách sọ chính xác.
    Trả về đường dẫn (brain_nii, mask_nii).
    """
    cmd = [
        "hd-bet",
        "-i",
        str(input_nii),
        "-o",
        str(output_nii),
        "-device",
        device,
        "--save_bet_mask",
    ]
    if device == "cpu":
        cmd.append("--disable_tta")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    # HD-BET tạo file mask với hậu tố _bet.nii.gz hoặc _mask.nii.gz tùy phiên bản
    stem = str(output_nii).replace(".nii.gz", "").replace(".nii", "")
    candidates = [Path(f"{stem}_bet.nii.gz"), Path(f"{stem}_mask.nii.gz")]
    mask_path = next((p for p in candidates if p.exists()), None)
    if mask_path is None:
        raise FileNotFoundError(f"Không tìm thấy file mask từ HD-BET tại {candidates}")
    return output_nii, mask_path


def preprocess_raw_mri_full(
    file_path: str | Path,
    template_path: str | Path,
    target_shape: tuple[int, int, int] = (64, 64, 64),
    skull_strip_method: str = "hdbet",
    hdbet_device: str = "cpu",
    template_mask_path: Optional[str | Path] = None,
) -> np.ndarray:
    """
    Pipeline 6 bước đầy đủ đúng Section 4.1 (chạy trên Kaggle Linux có cài antspyx):
    1. Denoising (ANTs non-local means)
    2. Bias field correction (N4ITK)
    3. Skull stripping ('hdbet' bằng PyTorch hoặc 'template_mask' khi chạy thuần CPU)
    4. Affine registration về MNI152 template
    5. Rescaling về target_shape (64x64x64)
    6. Z-score normalization trong brain mask
    """
    import ants  # Import cục bộ để laptop Windows không cần cài antspyx

    fixed_template = ants.image_read(str(template_path))
    raw_img = ants.image_read(str(file_path))

    # Bước 1 & 2: Denoising + N4 Bias Field Correction
    denoised = ants.denoise_image(raw_img)
    n4_img = ants.n4_bias_field_correction(denoised)

    # Bước 3 & 4: Skull stripping + Affine Registration về MNI152
    if skull_strip_method == "hdbet":
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            n4_path = tmp / "n4.nii.gz"
            bet_path = tmp / "brain.nii.gz"
            ants.image_write(n4_img, str(n4_path))

            brain_path, mask_path = _run_hdbet(n4_path, bet_path, device=hdbet_device)
            brain_img = ants.image_read(str(brain_path))
            mask_img = ants.image_read(str(mask_path))

        reg = ants.registration(
            fixed=fixed_template,
            moving=brain_img,
            type_of_transform="Affine",
        )
        warped_brain = reg["warpedmovout"]
        warped_mask = ants.apply_transforms(
            fixed=fixed_template,
            moving=mask_img,
            transformlist=reg["fwdtransforms"],
            interpolator="nearestNeighbor",
        )
    elif skull_strip_method == "template_mask":
        if template_mask_path is None:
            raise ValueError(
                "Cần truyền template_mask_path khi dùng skull_strip_method='template_mask'."
            )
        reg = ants.registration(
            fixed=fixed_template,
            moving=n4_img,
            type_of_transform="Affine",
        )
        warped_mask = ants.image_read(str(template_mask_path))
        warped_brain = reg["warpedmovout"] * warped_mask
    else:
        raise ValueError(f"Không hỗ trợ skull_strip_method='{skull_strip_method}'")

    # Bước 5: Resize về 64x64x64 (hoặc 80x80x80)
    brain_64 = ants.resample_image(
        warped_brain, target_shape, use_voxels=True, interp_type=0
    )
    mask_64 = ants.resample_image(
        warped_mask, target_shape, use_voxels=True, interp_type=1
    )

    # Bước 6: Z-score trong brain mask
    return zscore_within_mask(brain_64.numpy(), mask_64.numpy())
