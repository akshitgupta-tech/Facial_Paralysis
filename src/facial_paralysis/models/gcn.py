"""Graph Convolutional Network branch for 68-point facial landmark geometry."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GINEConv
from torch_geometric.utils import softmax as pyg_softmax
from torch_geometric.utils import to_dense_batch


class GCNNBranch(nn.Module):
    """Multi-layer GCN with numerically stable, AMP-safe attention pooling."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 128,
        output_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        use_edge_attr: bool = False,
        edge_dim: int = 3,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")

        self.use_edge_attr = use_edge_attr
        self.dropout = dropout
        self.output_dim = output_dim

        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for in_ch, out_ch in zip(dims[:-1], dims[1:], strict=True):
            if use_edge_attr:
                mlp = nn.Sequential(
                    nn.Linear(in_ch, out_ch),
                    nn.ReLU(inplace=True),
                    nn.Linear(out_ch, out_ch),
                )
                self.convs.append(GINEConv(nn=mlp, edge_dim=edge_dim))
            else:
                self.convs.append(GCNConv(in_ch, out_ch))
            self.bns.append(nn.BatchNorm1d(out_ch))

        self.graph_attention = nn.Sequential(
            nn.Linear(output_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        data: Data,
        return_nodes: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run graph convolutions and attention pooling.

        Args:
            data: PyG ``Data`` or ``Batch`` with ``x``, ``edge_index``, and optional
                ``batch`` and ``edge_attr``.
            return_nodes: If ``True``, returns ``(x_pooled, x_dense_nodes, node_mask)``
                for downstream image-to-landmark cross-modal attention.
        """
        x = data.x
        edge_index = data.edge_index
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        edge_attr = getattr(data, "edge_attr", None)

        for conv, bn in zip(self.convs, self.bns, strict=True):
            if self.use_edge_attr:
                if edge_attr is None:
                    raise ValueError("use_edge_attr=True requires `data.edge_attr` to be set.")
                x_new = conv(x, edge_index, edge_attr)
            else:
                x_new = conv(x, edge_index)

            x_new = bn(x_new)
            x_new = F.relu(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)
            x = x + x_new if x.shape == x_new.shape else x_new

        # Numerically stable, AMP-safe per-graph softmax attention pooling.
        attn_logits = self.graph_attention(x).squeeze(-1)  # [num_nodes]
        attn_weights = pyg_softmax(attn_logits, batch).unsqueeze(-1).to(dtype=x.dtype)

        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        x_pooled = torch.zeros((num_graphs, x.size(1)), device=x.device, dtype=x.dtype)
        x_pooled.scatter_add_(0, batch.unsqueeze(1).expand(-1, x.size(1)), x * attn_weights)

        if not return_nodes:
            return x_pooled

        x_dense, node_mask = to_dense_batch(x, batch)
        return x_pooled, x_dense, node_mask
