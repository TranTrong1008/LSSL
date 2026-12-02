import random
import numpy as np
import torch
from sklearn.metrics import r2_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_brain_age(psi_est: np.ndarray, psi_gt: np.ndarray) -> np.ndarray:
    """
    Khớp mean và std của psi ước lượng theo ground-truth (Section 4.2).
    """
    est_std = np.std(psi_est)
    if est_std < 1e-8:
        return np.full_like(psi_est, np.mean(psi_gt))
    return (psi_est - np.mean(psi_est)) / est_std * np.std(psi_gt) + np.mean(psi_gt)


def compute_r2_metrics(
    psi_est_norm: np.ndarray, psi_gt: np.ndarray
) -> dict[str, float]:
    """
    Trả về cả hệ số xác định Pearson (r^2) lẫn sklearn r2_score để đối chiếu chéo.
    """
    corr = float(np.corrcoef(psi_gt, psi_est_norm)[0, 1])
    return {
        "pearson_r": corr,
        "r2_corr": corr**2,
        "r2_sklearn": float(r2_score(psi_gt, psi_est_norm)),
    }


@torch.no_grad()
def evaluate_synthetic_model(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict:
    """
    Chạy inference trên toàn bộ tập Synthetic, tính R^2 và trích xuất ảnh hiệu Eq. (7).
    """
    model.eval()
    psi1_est_list, psi2_est_list = [], []
    psi1_gt_list, psi2_gt_list = [], []
    z_all_list = []

    for x1, x2, gt1, gt2 in loader:
        x1 = x1.to(device)
        x2 = x2.to(device)

        p1, z1 = model.predict_brain_age(x1)
        p2, z2 = model.predict_brain_age(x2)

        psi1_est_list.append(p1.cpu().numpy())
        psi2_est_list.append(p2.cpu().numpy())
        psi1_gt_list.append(gt1.numpy())
        psi2_gt_list.append(gt2.numpy())
        z_all_list.append(z1.cpu())
        z_all_list.append(z2.cpu())

    psi1_raw = np.concatenate(psi1_est_list, axis=0)
    psi2_raw = np.concatenate(psi2_est_list, axis=0)
    psi1_gt = np.concatenate(psi1_gt_list, axis=0)
    psi2_gt = np.concatenate(psi2_gt_list, axis=0)

    n = len(psi1_raw)
    psi_raw_all = np.concatenate([psi1_raw, psi2_raw], axis=0)
    psi_gt_all = np.concatenate([psi1_gt, psi2_gt], axis=0)

    psi_norm_all = normalize_brain_age(psi_raw_all, psi_gt_all)
    metrics = compute_r2_metrics(psi_norm_all, psi_gt_all)

    # Eq. (7): d(z_bar + tau_unit) - d(z_bar - tau_unit)
    z_all = torch.cat(z_all_list, dim=0).to(device)
    z_bar = z_all.mean(dim=0, keepdim=True)
    tau_unit = model.get_tau_unit()
    dev_pattern = (
        (model.decoder(z_bar + tau_unit) - model.decoder(z_bar - tau_unit))
        .squeeze()
        .cpu()
        .numpy()
    )

    return {
        "metrics": metrics,
        "psi1_est": psi_norm_all[:n],
        "psi2_est": psi_norm_all[n:],
        "psi1_gt": psi1_gt,
        "psi2_gt": psi2_gt,
        "dev_pattern": dev_pattern,
    }
