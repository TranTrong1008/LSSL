import numpy as np
import torch
from torch.utils.data import Dataset


def _make_gaussian_2d(
    size: int, center: tuple[float, float], sigma: float = 3.0
) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    cy, cx = center
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma**2))


class SyntheticLongitudinalDataset(Dataset):
    def __init__(
        self,
        num_subjects: int = 512,
        img_size: int = 32,
        snr: float = 8.0,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        c1, c2 = img_size * 0.28, img_size * 0.72

        # 2 Gaussian đường chéo chính (tĩnh) và 2 đường chéo phụ (thay đổi theo tuổi)
        g_diag_1 = _make_gaussian_2d(img_size, (c1, c1))
        g_diag_2 = _make_gaussian_2d(img_size, (c2, c2))
        g_off_1 = _make_gaussian_2d(img_size, (c1, c2))
        g_off_2 = _make_gaussian_2d(img_size, (c2, c1))

        static_amp_1 = rng.uniform(1.0, 6.0, size=(num_subjects, 1, 1))
        static_amp_2 = rng.uniform(1.0, 6.0, size=(num_subjects, 1, 1))
        psi_1 = rng.uniform(1.0, 4.0, size=(num_subjects, 1, 1))
        delta_psi = rng.uniform(0.1, 2.0, size=(num_subjects, 1, 1))
        psi_2 = psi_1 + delta_psi

        clean_1 = (
            static_amp_1 * g_diag_1
            + static_amp_2 * g_diag_2
            + psi_1 * (g_off_1 + g_off_2)
        )
        clean_2 = (
            static_amp_1 * g_diag_1
            + static_amp_2 * g_diag_2
            + psi_2 * (g_off_1 + g_off_2)
        )

        # Thêm nhiễu Gaussian theo SNR = Var(signal) / Var(noise)
        signal_var = np.var(np.concatenate([clean_1, clean_2], axis=0))
        noise_std = np.sqrt(signal_var / snr)

        self.img_1 = (clean_1 + rng.normal(0.0, noise_std, clean_1.shape)).astype(
            np.float32
        )
        self.img_2 = (clean_2 + rng.normal(0.0, noise_std, clean_2.shape)).astype(
            np.float32
        )
        self.psi_1 = psi_1.squeeze().astype(np.float32)
        self.psi_2 = psi_2.squeeze().astype(np.float32)

    def __len__(self) -> int:
        return len(self.psi_1)

    def __getitem__(self, idx: int):
        x1 = torch.from_numpy(self.img_1[idx]).unsqueeze(0)  # (1, H, W)
        x2 = torch.from_numpy(self.img_2[idx]).unsqueeze(0)
        return x1, x2, self.psi_1[idx], self.psi_2[idx]
