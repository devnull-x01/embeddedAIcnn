"""Small convolutional classifier for I/Q windows."""

import torch
from torch import nn


class ModulationCNN(nn.Module):
    """Classify BPSK, QPSK, and 16-QAM windows."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(32, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return three class logits for each batch item."""
        x = self.features(x.transpose(1, 2))
        x = x.mean(dim=2)
        return self.classifier(x)
