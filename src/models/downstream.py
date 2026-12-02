import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class CrossSectionalClassifier(nn.Module):
    """MLP 2 lớp (512 -> 64 -> num_classes) theo Section 4.1."""

    def __init__(
        self, encoder: nn.Module, num_classes: int = 2, freeze_encoder: bool = True
    ):
        super().__init__()
        self.encoder = encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.head = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.head(z)


class LongitudinalGRUClassifier(nn.Module):
    """Chiếu 512 -> 16 rồi đưa vào GRU 1 lớp (16 hidden units) theo Section 4.1."""

    def __init__(
        self, encoder: nn.Module, num_classes: int = 2, freeze_encoder: bool = True
    ):
        super().__init__()
        self.encoder = encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.proj = nn.Linear(512, 16)
        self.gru = nn.GRU(input_size=16, hidden_size=16, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, x_seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T_max, 1, D, H, W)
        b, t_max, c, d, h, w = x_seq.shape
        z = self.encoder(x_seq.view(b * t_max, c, d, h, w))
        z = self.proj(z).view(b, t_max, 16)

        packed = pack_padded_sequence(
            z, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=t_max)
        return self.classifier(out)  # (B, T_max, num_classes)
