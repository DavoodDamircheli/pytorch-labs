"""
SimpleCNN
=========
A small convolutional neural network for image classification.
Expects input images of shape  (B, C, H, W)  where:
    B = batch size
    C = number of input channels  (e.g. 1 for grayscale, 3 for RGB)
    H, W = spatial dimensions     (e.g. 32x32, 64x64)

Architecture overview
---------------------
  Input
    └─ Conv Block 1  (C  → 32 feature maps)
    └─ Conv Block 2  (32 → 64 feature maps)
    └─ Flatten
    └─ Fully-connected  (64 * H/4 * W/4  → 256)
    └─ Dropout
    └─ Fully-connected  (256 → num_classes)
    └─ Output logits
"""

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        """
        Parameters
        ----------
        in_channels : int
            Channels in the input image (1 = grayscale, 3 = RGB).
        num_classes : int
            Number of output classes (size of the logit vector).
        """
        super().__init__()

        # ------------------------------------------------------------------
        # Block 1 — learn low-level features (edges, textures)
        # ------------------------------------------------------------------
        self.block1 = nn.Sequential(
            # Conv2d slides a 3×3 filter across the image and produces a
            # feature map for every learned filter.
            # in_channels → 32 filters, kernel 3×3, padding=1 keeps H and W
            # the same after convolution.
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),

            # BatchNorm2d normalises each feature map to zero mean / unit
            # variance across the batch.  This stabilises training and lets
            # us use higher learning rates.
            nn.BatchNorm2d(32),

            # ReLU replaces every negative value with 0, introducing the
            # non-linearity that lets the network learn complex patterns.
            nn.ReLU(inplace=True),

            # MaxPool2d takes the maximum value in each 2×2 window, halving
            # both H and W.  This makes the features spatially invariant
            # (a shifted edge still activates the same neuron) and reduces
            # compute for later layers.
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ------------------------------------------------------------------
        # Block 2 — learn higher-level features (shapes, parts)
        # ------------------------------------------------------------------
        self.block2 = nn.Sequential(
            # 32 → 64 filters.  More filters = more distinct patterns the
            # network can detect at this depth.
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Another 2× spatial downsampling.  After two MaxPool layers the
            # spatial size is H/4 × W/4.
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ------------------------------------------------------------------
        # Classifier head — map feature maps to class scores
        # ------------------------------------------------------------------
        self.classifier = nn.Sequential(
            # Dropout randomly zeroes 50 % of the neurons during training.
            # This prevents co-adaptation and acts as strong regularisation.
            nn.Dropout(p=0.5),

            # Linear (fully-connected) layer — every feature map pixel is
            # connected to every output neuron.
            # Input size = 64 channels × (H/4) × (W/4).
            # We use 32×32 images as the default, so 64 × 8 × 8 = 4096.
            nn.Linear(64 * 8 * 8, 256),

            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),

            # Final linear layer produces one raw score (logit) per class.
            # No activation here — loss functions like CrossEntropyLoss
            # expect raw logits, not probabilities.
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  shape (B, C, H, W)

        Returns
        -------
        logits : Tensor  shape (B, num_classes)
        """
        x = self.block1(x)   # (B, 32, H/2, W/2)
        x = self.block2(x)   # (B, 64, H/4, W/4)
        x = x.flatten(1)     # (B, 64 * H/4 * W/4)  — collapse spatial dims
        x = self.classifier(x)  # (B, num_classes)
        return x
