from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class SkinMultiTaskModel(nn.Module):
    def __init__(self, num_targets: int, pretrained: bool = False):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_features + 3, 256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, num_targets),
        )

    def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        features = self.backbone(image)
        return self.head(torch.cat([features, tabular], dim=1))
