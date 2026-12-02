import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.synthetic import SyntheticLongitudinalDataset
from src.losses import lssl_loss
from src.models.lssl_2d import LSSL2D


def test_lssl2d_shapes_and_gradients():
    model = LSSL2D(img_size=32, latent_dim=16)
    x1 = torch.randn(8, 1, 32, 32)
    x2 = torch.randn(8, 1, 32, 32)

    recon1, recon2, z1, z2, tau = model(x1, x2)

    assert recon1.shape == (8, 1, 32, 32)
    assert recon2.shape == (8, 1, 32, 32)
    assert z1.shape == (8, 16)
    assert z2.shape == (8, 16)
    assert tau.shape == (1, 16)

    loss, recon_loss, cos_sim = lssl_loss(x1, x2, recon1, recon2, z1, z2, tau, lam=1.0)
    assert torch.isfinite(loss)
    loss.backward()

    assert model.tau_layer.weight.grad is not None
    assert torch.norm(model.tau_layer.weight.grad).item() > 0.0


def test_overfit_single_synthetic_batch():
    torch.manual_seed(0)
    ds = SyntheticLongitudinalDataset(num_subjects=16, img_size=32, snr=8.0, seed=0)
    x1 = torch.stack([ds[i][0] for i in range(16)])
    x2 = torch.stack([ds[i][1] for i in range(16)])

    model = LSSL2D(img_size=32, latent_dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    losses = []
    for _ in range(30):
        opt.zero_grad()
        r1, r2, z1, z2, tau = model(x1, x2)
        loss, _, _ = lssl_loss(x1, x2, r1, r2, z1, z2, tau, lam=1.0)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert (
        losses[-1] < losses[0] * 0.5
    ), f"Loss không giảm đủ nhanh: {losses[0]:.4f} -> {losses[-1]:.4f}"
