import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder3D(nn.Module):
    def __init__(self, input_size: int = 64, latent_dim: int = 512):
        super().__init__()
        if input_size % 16 != 0:
            raise ValueError(
                f"input_size phải chia hết cho 16, nhưng nhận {input_size}."
            )

        self.conv_blocks = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),  # 64 -> 32
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),  # 32 -> 16
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),  # 16 -> 8
            nn.Conv3d(64, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),  # 8 -> 4
        )
        self.bottleneck_grid = input_size // 16  # 4 với ảnh 64^3, 5 với ảnh 80^3
        flat_dim = 16 * (self.bottleneck_grid**3)
        self.fc = nn.Linear(flat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_blocks(x)
        h = torch.flatten(h, start_dim=1)
        return self.fc(h)


class Decoder3D(nn.Module):
    """Đảo ngược chính xác Encoder3D: Upsample -> Conv3d(3x3x3) -> ReLU, lớp cuối tuyến tính."""

    def __init__(self, input_size: int = 64, latent_dim: int = 512):
        super().__init__()
        if input_size % 16 != 0:
            raise ValueError(
                f"input_size phải chia hết cho 16, nhưng nhận {input_size}."
            )

        self.bottleneck_grid = input_size // 16
        flat_dim = 16 * (self.bottleneck_grid**3)
        self.fc = nn.Linear(latent_dim, flat_dim)

        self.deconv_blocks = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),  # 4 -> 8
            nn.Conv3d(16, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 8 -> 16
            nn.Conv3d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 16 -> 32
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 32 -> 64
            nn.Conv3d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(
                16, 1, kernel_size=3, padding=1
            ),  # Đầu ra tuyến tính cho Z-score MRI
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        g = self.bottleneck_grid
        h = self.fc(z).view(-1, 16, g, g, g)
        return self.deconv_blocks(h)


class LSSL3D(nn.Module):
    def __init__(self, input_size: int = 64, latent_dim: int = 512):
        super().__init__()
        self.encoder = Encoder3D(input_size=input_size, latent_dim=latent_dim)
        self.decoder = Decoder3D(input_size=input_size, latent_dim=latent_dim)
        # Tương đương lớp FC nhận dummy scalar = 1 trong Fig. 2
        self.tau_layer = nn.Linear(1, latent_dim, bias=False)
        self.register_buffer("dummy_one", torch.ones(1, 1))

    def get_tau(self) -> torch.Tensor:
        return self.tau_layer(self.dummy_one)  # (1, latent_dim)

    @property
    def tau(self) -> torch.Tensor:
        return self.get_tau()

    def predict_brain_age(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        tau_unit = F.normalize(self.get_tau(), p=2, dim=-1)
        psi = torch.matmul(z, tau_unit.T).squeeze(-1)
        return psi, z

    def forward(self, x_t: torch.Tensor, x_s: torch.Tensor):
        z_t = self.encoder(x_t)
        z_s = self.encoder(x_s)
        recon_t = self.decoder(z_t)
        recon_s = self.decoder(z_s)
        tau = self.get_tau()
        return recon_t, recon_s, z_t, z_s, tau
