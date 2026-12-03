from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.models.lssl_3d import Encoder3D


def load_pretrained_encoder(
    encoder: Encoder3D,
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> None:
    """Nạp trọng số Encoder3D đã pre-train từ best_lssl3d.pt."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "encoder_state_dict" in ckpt:
        state_dict = ckpt["encoder_state_dict"]
    elif "model_state_dict" in ckpt:
        state_dict = {
            k.replace("encoder.", "", 1): v
            for k, v in ckpt["model_state_dict"].items()
            if k.startswith("encoder.")
        }
    else:
        state_dict = ckpt
    encoder.load_state_dict(state_dict, strict=True)


class DownstreamCNN3D(nn.Module):
    """Phân loại đơn thời điểm (Cross-sectional): 3D MRI -> Encoder3D -> LayerNorm -> MLP -> Logit."""

    def __init__(
        self,
        input_size: int = 64,
        latent_dim: int = 512,
        hidden_dim: int = 64,
        dropout: float = 0.5,
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.encoder = Encoder3D(input_size=input_size, latent_dim=latent_dim)
        self.freeze_encoder = freeze_encoder
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(latent_dim, momentum=0.2),
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                z = self.encoder(x)
        else:
            z = self.encoder(x)
        return self.classifier(z).squeeze(-1)


class DownstreamCNNRNN3D(nn.Module):
    """Phân loại dọc thời gian (Longitudinal): Chuỗi 3D MRI -> Encoder3D -> LayerNorm -> GRU -> Logit."""

    def __init__(
        self,
        input_size: int = 64,
        latent_dim: int = 512,
        rnn_hidden_dim: int = 64,
        dropout: float = 0.5,
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.encoder = Encoder3D(input_size=input_size, latent_dim=latent_dim)
        self.freeze_encoder = freeze_encoder
        self.latent_dim = latent_dim
        self.norm = nn.BatchNorm1d(latent_dim, momentum=0.2)
        self.rnn = nn.GRU(
            input_size=latent_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden_dim, 1),
        )
        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, flat_scans: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        flat_scans: (sum(lengths), 1, D, H, W) — toàn bộ ảnh hợp lệ nối tiếp theo thứ tự bệnh nhân.
        lengths   : (B,) — số lần chụp của từng bệnh nhân trong batch.
        """
        if self.freeze_encoder:
            with torch.no_grad():
                flat_z = self.encoder(flat_scans)
        else:
            flat_z = self.encoder(flat_scans)

        flat_z = self.norm(flat_z)

        batch_size = int(lengths.size(0))
        max_len = int(lengths.max().item())
        padded_z = flat_z.new_zeros((batch_size, max_len, self.latent_dim))

        offset = 0
        for i, seq_len in enumerate(lengths.tolist()):
            padded_z[i, :seq_len] = flat_z[offset : offset + seq_len]
            offset += seq_len

        packed = pack_padded_sequence(
            padded_z, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.rnn(packed)
        last_hidden = h_n[-1]  # (B, rnn_hidden_dim)
        return self.head(last_hidden).squeeze(-1)
