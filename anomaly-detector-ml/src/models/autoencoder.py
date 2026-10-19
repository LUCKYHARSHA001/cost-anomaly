"""Two-layer LSTM encoder and decoder for 12-tick cloud-metric windows."""

import torch
from torch import nn


class LSTMAutoencoder(nn.Module):
    """Reconstruct (batch, 12, 4) inputs through a (batch, 32) bottleneck."""

    def __init__(self):
        super().__init__()
        self.encoder_lstm1 = nn.LSTM(4, 64, batch_first=True)
        self.encoder_lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.decoder_lstm1 = nn.LSTM(32, 32, batch_first=True)
        self.decoder_lstm2 = nn.LSTM(32, 64, batch_first=True)
        # Robust-scaled inputs may be negative, so the output is unbounded.
        self.output_layer = nn.Linear(64, 4)

    def encode(self, sequences: torch.Tensor) -> torch.Tensor:
        """Compress each window into the final encoder hidden state."""
        if sequences.ndim != 3 or tuple(sequences.shape[1:]) != (12, 4):
            raise ValueError("sequences must have shape (batch, 12, 4).")
        encoded, _ = self.encoder_lstm1(sequences)
        _, (hidden, _) = self.encoder_lstm2(encoded)
        return hidden[-1]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Repeat each latent vector over 12 ticks and reconstruct features."""
        if latent.ndim != 2 or latent.shape[1] != 32:
            raise ValueError("latent must have shape (batch, 32).")
        repeated = latent.unsqueeze(1).repeat(1, 12, 1)
        decoded, _ = self.decoder_lstm1(repeated)
        decoded, _ = self.decoder_lstm2(decoded)
        return self.output_layer(decoded)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Return reconstructed sequences with the same shape as the inputs."""
        return self.decode(self.encode(sequences))
