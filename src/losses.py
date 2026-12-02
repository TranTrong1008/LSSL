import torch
import torch.nn.functional as F


def lssl_loss(
    x_t: torch.Tensor,
    x_s: torch.Tensor,
    recon_t: torch.Tensor,
    recon_s: torch.Tensor,
    z_t: torch.Tensor,
    z_s: torch.Tensor,
    tau: torch.Tensor,
    lam: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Hàm mất mát LSSL theo Eq. (6).
    lam = 1.0 tương đương tỷ lệ |I| / |S| khi tính trung bình trên mini-batch các cặp (I^t, I^s).
    """
    mse_t = F.mse_loss(recon_t, x_t)
    mse_s = F.mse_loss(recon_s, x_s)
    recon_loss = 0.5 * (mse_t + mse_s)

    delta_z = z_s - z_t  # (B, K)
    tau_unit = F.normalize(tau, p=2, dim=-1)  # (1, K)
    cos_sim = F.cosine_similarity(
        delta_z, tau_unit.expand_as(delta_z), dim=-1, eps=1e-8
    )

    # Tối đa hóa cos_sim -> tối thiểu hóa (1 - cos_sim)
    cos_loss = (1.0 - cos_sim).mean()
    total_loss = recon_loss + lam * cos_loss
    return total_loss, recon_loss, cos_sim.mean()
