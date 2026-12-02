import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder2D(nn.Module):
    """3 tầng Conv 3x3 {2, 4, 8} + Tanh + MaxPool 2x2 -> latent_dim=16 (Section 4.1)."""

    def __init__(self, img_size: int = 32, latent_dim: int = 16):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 2, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(2, 4, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2),  # 16 -> 8
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2),  # 8 -> 4
        )
        self.bottleneck_grid = img_size // 8
        flat_dim = 8 * (self.bottleneck_grid**2)
        self.fc = nn.Linear(flat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_blocks(x)
        h = torch.flatten(h, start_dim=1)
        return self.fc(h)


class Decoder2D(nn.Module):
    """Đảo ngược chính xác Encoder2D: Upsample -> Conv 3x3 -> Tanh (lớp cuối tuyến tính)."""

    def __init__(self, img_size: int = 32, latent_dim: int = 16):
        super().__init__()
        self.bottleneck_grid = img_size // 8
        flat_dim = 8 * (self.bottleneck_grid**2)
        self.fc = nn.Linear(latent_dim, flat_dim)

        self.deconv_blocks = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),  # 4 -> 8
            nn.Conv2d(8, 8, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 8 -> 16
            nn.Conv2d(8, 4, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 16 -> 32
            nn.Conv2d(4, 2, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.Conv2d(2, 1, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        g = self.bottleneck_grid
        h = self.fc(z).view(-1, 8, g, g)
        return self.deconv_blocks(h)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        g = self.bottleneck_grid
        h = self.fc(z).view(-1, 8, g, g)
        return self.deconv_blocks(h)


class LSSL2D(nn.Module):
    def __init__(self, img_size: int = 32, latent_dim: int = 16):
        super().__init__()
        self.encoder = Encoder2D(img_size=img_size, latent_dim=latent_dim)
        self.decoder = Decoder2D(img_size=img_size, latent_dim=latent_dim)
        # Vector hướng toàn cục tau sinh từ dummy scalar = 1 (Fig. 2)
        self.tau_layer = nn.Linear(1, latent_dim, bias=False)
        self.register_buffer("dummy_one", torch.ones(1, 1))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def get_tau(self) -> torch.Tensor:
        return self.tau_layer(self.dummy_one)  # (1, latent_dim)

    def get_tau_unit(self) -> torch.Tensor:
        return F.normalize(self.get_tau(), p=2, dim=-1)

    def predict_brain_age(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        tau_unit = self.get_tau_unit()
        psi = torch.matmul(z, tau_unit.T).squeeze(-1)
        return psi, z

    def forward(self, x_t: torch.Tensor, x_s: torch.Tensor):
        z_t = self.encoder(x_t)
        z_s = self.encoder(x_s)
        recon_t = self.decoder(z_t)
        recon_s = self.decoder(z_s)
        tau = self.get_tau()
        return recon_t, recon_s, z_t, z_s, tau
