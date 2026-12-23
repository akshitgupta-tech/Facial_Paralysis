"""Attention modules: CBAM (Channel + Spatial) and per-sample Cross-Modal Attention."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    """Spatial attention module highlighting diagnostically relevant face regions."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(concat))
        return x * attention


class ChannelAttention(nn.Module):
    """Channel attention (CBAM variant) with a safe minimum bottleneck width."""

    def __init__(self, channels: int, reduction: int = 16, min_hidden: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, min(channels, min_hidden))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class CBAM(nn.Module):
    """Convolutional Block Attention Module (sequential channel + spatial attention)."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction=reduction)
        self.spatial_att = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class CrossModalAttention(nn.Module):
    """Per-sample multi-head cross-modal attention from image features to graph features.

    Strictly operates within each sample independently (zero cross-batch leakage):

    * When ``graph_features`` is 3D ``[B, N_nodes, graph_dim]`` (the per-landmark
      node embeddings from the GCN), the image representation attends over that
      specific sample's ``N_nodes`` facial landmarks with optional padding mask.
    * When both inputs are 2D ``[B, dim]`` pooled vectors, each sample's hidden
      vector is split into ``num_heads`` feature groups so attention operates
      across feature groups *within the same sample*, never across the batch.
    """

    def __init__(
        self,
        img_dim: int = 256,
        graph_dim: int = 256,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.img_dim = img_dim
        self.graph_dim = graph_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.img_query = nn.Linear(img_dim, hidden_dim)
        self.graph_key = nn.Linear(graph_dim, hidden_dim)
        self.graph_value = nn.Linear(graph_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_dim, img_dim)
        self.norm = nn.LayerNorm(img_dim)

    def forward(
        self,
        img_features: torch.Tensor,
        graph_features: torch.Tensor,
        graph_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse image queries with per-sample graph keys/values.

        Args:
            img_features: ``[B, img_dim]`` or ``[B, L_q, img_dim]``.
            graph_features: ``[B, N_nodes, graph_dim]`` or ``[B, graph_dim]``.
            graph_mask: Optional boolean mask ``[B, N_nodes]`` where ``True`` marks
                valid nodes (only used for 3D ``graph_features``).
        """
        squeeze_query = img_features.dim() == 2

        if graph_features.dim() == 3:
            q_in = img_features.unsqueeze(1) if squeeze_query else img_features
            bsz, l_q, _ = q_in.shape
            n_nodes = graph_features.size(1)

            q = self.img_query(q_in).view(bsz, l_q, self.num_heads, self.head_dim).transpose(1, 2)
            k = (
                self.graph_key(graph_features)
                .view(bsz, n_nodes, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self.graph_value(graph_features)
                .view(bsz, n_nodes, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )

            scale = self.head_dim**-0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, L_q, N_nodes]

            if graph_mask is not None:
                mask = graph_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N_nodes]
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

            attn = F.softmax(scores, dim=-1)
            attn = self.attn_dropout(attn)
            out = torch.matmul(attn, v)  # [B, H, L_q, head_dim]
            out = out.transpose(1, 2).contiguous().view(bsz, l_q, self.hidden_dim)
            out = self.output_proj(out)

            if squeeze_query:
                out = out.squeeze(1)
            return self.norm(img_features + out)

        if graph_features.dim() == 2 and img_features.dim() == 2:
            # Per-sample feature-group cross-attention: [B, num_heads, head_dim].
            bsz = img_features.size(0)
            q = self.img_query(img_features).view(bsz, self.num_heads, self.head_dim)
            k = self.graph_key(graph_features).view(bsz, self.num_heads, self.head_dim)
            v = self.graph_value(graph_features).view(bsz, self.num_heads, self.head_dim)

            scale = self.head_dim**-0.5
            scores = torch.bmm(q, k.transpose(1, 2)) * scale  # [B, H, H] (per-sample!)
            attn = self.attn_dropout(F.softmax(scores, dim=-1))
            out = torch.bmm(attn, v).reshape(bsz, self.hidden_dim)
            out = self.output_proj(out)
            return self.norm(img_features + out)

        raise ValueError(
            f"Unsupported tensor ranks: img_features={img_features.shape}, "
            f"graph_features={graph_features.shape}."
        )
