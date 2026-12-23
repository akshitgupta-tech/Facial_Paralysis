"""MobileNetV3-Small visual backbone with CBAM attention modules."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models

from .attention import CBAM


class MobileNetV3Branch(nn.Module):
    """Extract global appearance embeddings from face images using MobileNetV3-Small + CBAM."""

    def __init__(
        self,
        feature_dim: int = 256,
        pretrained: bool = True,
        use_attention: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention

        weights = tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features

        # MobileNetV3-Small feature stage channel widths:
        # features[0:4] -> 24, features[4:9] -> 48, features[9:] -> 576
        if use_attention:
            self.attention1 = CBAM(24, reduction=6)
            self.attention2 = CBAM(48, reduction=8)
            self.attention3 = CBAM(576, reduction=16)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.feature_proj = nn.Sequential(
            nn.Linear(576, 512),
            nn.BatchNorm1d(512),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, feature_dim),
            nn.BatchNorm1d(feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features[0:4](x)
        if self.use_attention:
            x = self.attention1(x)

        x = self.features[4:9](x)
        if self.use_attention:
            x = self.attention2(x)

        x = self.features[9:](x)
        if self.use_attention:
            x = self.attention3(x)

        x = self.global_pool(x).flatten(1)
        return self.feature_proj(x)
