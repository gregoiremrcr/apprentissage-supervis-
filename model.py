"""Modèle MLP pour la classification CIFAR-10."""

from torch import nn


class ImageMLP(nn.Module):
    """Perceptron multicouche qui transforme une image en 10 logits."""

    def __init__(self, hidden1: int = 512, hidden2: int = 128, dropout: float = 0.2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 10),
        )

    def forward(self, images):
        return self.layers(images)
