import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """
    1D Convolutional Neural Network for stress detection.
    Input:  (batch, 3, 320) - 3 signals, 320 time steps
    Output: (batch, 2)      - scores for baseline and stress
    """

    def __init__(self, num_classes=2, dropout=0.5):
        super(CNN1D, self).__init__()

        # Block 1
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=32, kernel_size=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )

        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )

        # Block 3
        self.block3 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x
