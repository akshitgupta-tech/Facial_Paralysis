"""Hybrid MobileNetV3-Small + GCNN ensemble with per-sample cross-modal attention."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch_geometric.data import Data

from .attention import CrossModalAttention
from .gcn import GCNNBranch
from .mobilenetv3 import MobileNetV3Branch


class FacialParalysisEnsemble(nn.Module):
    """Dual-branch facial paralysis classifier with auxiliary asymmetry regression."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model_cfg = config["model"]
        mn_cfg = model_cfg["mobilenetv3"]
        gcn_cfg = model_cfg["gcn"]
        attn_cfg = model_cfg["attention"]
        ens_cfg = model_cfg["ensemble"]

        img_dim = int(mn_cfg["feature_dim"])
        graph_dim = int(gcn_cfg["output_dim"])

        self.mobilenet = MobileNetV3Branch(
            feature_dim=img_dim,
            pretrained=bool(mn_cfg.get("pretrained", True)),
            use_attention=bool(attn_cfg.get("use_spatial_attention", True)),
        )

        self.gcn = GCNNBranch(
            input_dim=int(gcn_cfg.get("input_dim", 2)),
            hidden_dim=int(gcn_cfg["hidden_dim"]),
            output_dim=graph_dim,
            num_layers=int(gcn_cfg["num_layers"]),
            dropout=float(gcn_cfg["dropout"]),
            use_edge_attr=bool(gcn_cfg.get("use_edge_attr", False)),
        )

        self.cross_attn = CrossModalAttention(
            img_dim=img_dim,
            graph_dim=graph_dim,
            hidden_dim=int(attn_cfg.get("cross_modal_hidden_dim", 128)),
            num_heads=int(attn_cfg.get("cross_modal_heads", 4)),
            dropout=float(attn_cfg.get("dropout", 0.1)),
        )

        fusion_dim = img_dim + graph_dim
        cls_hidden = int(ens_cfg["classifier_hidden"])
        cls_dropout = float(ens_cfg["dropout"])

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, cls_hidden),
            nn.BatchNorm1d(cls_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cls_dropout),
            nn.Linear(cls_hidden, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(cls_dropout / 2.0),
            nn.Linear(64, 1),
        )

        self.asymmetry_head = nn.Sequential(
            nn.Linear(graph_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def _extract_fused(
        self, img: torch.Tensor, graph_data: Data
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_features = self.mobilenet(img)
        graph_pooled, graph_nodes, node_mask = self.gcn(graph_data, return_nodes=True)
        attended_img = self.cross_attn(img_features, graph_nodes, graph_mask=node_mask)
        combined = torch.cat([attended_img, graph_pooled], dim=1)
        return combined, attended_img, graph_pooled

    def forward(
        self, img: torch.Tensor, graph_data: Data
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logits, asymmetry_pred, img_features, graph_features)``."""
        combined, attended_img, graph_pooled = self._extract_fused(img, graph_data)
        logits = self.classifier(combined)
        asymmetry_score = self.asymmetry_head(graph_pooled)
        return logits, asymmetry_score, attended_img, graph_pooled

    def get_embeddings(self, img: torch.Tensor, graph_data: Data) -> torch.Tensor:
        """Return fused cross-attended multimodal embeddings for visualization."""
        with torch.no_grad():
            combined, _, _ = self._extract_fused(img, graph_data)
        return combined
