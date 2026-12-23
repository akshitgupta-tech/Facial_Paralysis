"""Facial landmark graph construction for PyTorch Geometric."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from torch_geometric.data import Data

from .preprocessing import BILATERAL_REGION_PAIRS


def _chain_edges(start: int, end: int, closed: bool = False) -> list[tuple[int, int]]:
    edges = [(i, i + 1) for i in range(start, end)]
    if closed:
        edges.append((end, start))
    return edges


# Anatomical contour edges for the standard 68-landmark face topology.
ANATOMICAL_EDGES: tuple[tuple[int, int], ...] = tuple(
    _chain_edges(0, 16)  # Jawline
    + _chain_edges(17, 21)  # Left eyebrow
    + _chain_edges(22, 26)  # Right eyebrow
    + _chain_edges(27, 30)  # Nose bridge
    + _chain_edges(31, 35)  # Lower nose
    + [(30, 33)]  # Nose tip link
    + _chain_edges(36, 41, closed=True)  # Left eye
    + _chain_edges(42, 47, closed=True)  # Right eye
    + _chain_edges(48, 59, closed=True)  # Outer mouth
    + _chain_edges(60, 67, closed=True)  # Inner mouth
)

# Direct bilateral edges linking symmetric left/right landmarks so GCN message
# passing can compare contralateral facial structures in a single hop.
BILATERAL_SYMMETRY_EDGES: tuple[tuple[int, int], ...] = tuple(
    pair for pairs in BILATERAL_REGION_PAIRS.values() for pair in pairs
)


class GraphBuilder:
    """Convert 68 facial landmarks into a normalized PyTorch Geometric ``Data`` graph."""

    def __init__(
        self,
        topology: str = "anatomical",
        use_delaunay: bool | None = None,
        knn_k: int = 8,
        include_symmetry_edges: bool = True,
        normalize_coords: bool = True,
        add_edge_attr: bool = False,
    ) -> None:
        if use_delaunay is True and topology == "anatomical":
            topology = "delaunay"
        if topology not in {"anatomical", "delaunay", "knn"}:
            raise ValueError(f"Unsupported graph topology: {topology!r}")

        self.topology = topology
        self.use_delaunay = topology == "delaunay"
        self.knn_k = knn_k
        self.include_symmetry_edges = include_symmetry_edges
        self.normalize_coords = normalize_coords
        self.add_edge_attr = add_edge_attr

    @staticmethod
    def _normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
        """Center and scale landmark coordinates for scale/translation invariance."""
        lm = landmarks.astype(np.float32)
        if np.allclose(lm, 0.0):
            return lm

        center = lm.mean(axis=0, keepdims=True)
        centered = lm - center

        scale = 0.0
        if lm.shape[0] == 68:
            left_eye = lm[36:42].mean(axis=0)
            right_eye = lm[42:48].mean(axis=0)
            scale = float(np.linalg.norm(right_eye - left_eye))

        if scale < 1e-6:
            scale = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))

        if scale < 1e-6:
            return np.zeros_like(lm, dtype=np.float32)

        return (centered / scale).astype(np.float32)

    @staticmethod
    def _undirected_edge_index(edges: list[tuple[int, int]], num_nodes: int) -> torch.Tensor:
        directed: set[tuple[int, int]] = set()
        for u, v in edges:
            if 0 <= u < num_nodes and 0 <= v < num_nodes and u != v:
                directed.add((u, v))
                directed.add((v, u))

        if not directed:
            return torch.zeros((2, 0), dtype=torch.long)

        sorted_edges = sorted(directed)
        return torch.tensor(sorted_edges, dtype=torch.long).t().contiguous()

    def _anatomical_edge_index(self, num_nodes: int) -> torch.Tensor:
        edges = list(ANATOMICAL_EDGES)
        if self.include_symmetry_edges:
            edges.extend(BILATERAL_SYMMETRY_EDGES)
        return self._undirected_edge_index(edges, num_nodes)

    def _delaunay_edge_index(self, landmarks: np.ndarray) -> torch.Tensor:
        num_nodes = landmarks.shape[0]
        try:
            tri = Delaunay(landmarks)
            edges: list[tuple[int, int]] = []
            for a, b, c in tri.simplices:
                edges.extend([(int(a), int(b)), (int(b), int(c)), (int(c), int(a))])
            if self.include_symmetry_edges and num_nodes == 68:
                edges.extend(BILATERAL_SYMMETRY_EDGES)
            return self._undirected_edge_index(edges, num_nodes)
        except Exception:
            return self._knn_edge_index(landmarks, k=self.knn_k)

    def _knn_edge_index(self, landmarks: np.ndarray, k: int = 8) -> torch.Tensor:
        num_nodes = landmarks.shape[0]
        effective_k = min(max(1, k), max(1, num_nodes - 1))
        dists = cdist(landmarks, landmarks)
        np.fill_diagonal(dists, np.inf)
        neighbors = np.argsort(dists, axis=1)[:, :effective_k]
        edges = [(i, int(j)) for i in range(num_nodes) for j in neighbors[i]]
        return self._undirected_edge_index(edges, num_nodes)

    @staticmethod
    def _adj_to_edge_index(adj: np.ndarray) -> torch.Tensor:
        rows, cols = np.where(adj > 0)
        if len(rows) == 0:
            return torch.zeros((2, 0), dtype=torch.long)
        return torch.tensor(np.vstack([rows, cols]), dtype=torch.long)

    def build_graph(
        self,
        landmarks: np.ndarray | None,
        adj_matrix: np.ndarray | None = None,
    ) -> Data:
        """Build a PyG ``Data`` object with node features, edges, and optional edge attributes."""
        if landmarks is None or len(landmarks) == 0 or np.allclose(landmarks, 0.0):
            x = torch.zeros((68, 2), dtype=torch.float32)
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            data = Data(x=x, edge_index=edge_index, num_nodes=68)
            if self.add_edge_attr:
                data.edge_attr = torch.zeros((0, 3), dtype=torch.float32)
            return data

        lm = np.asarray(landmarks, dtype=np.float32)
        node_coords = self._normalize_landmarks(lm) if self.normalize_coords else lm
        x = torch.tensor(node_coords, dtype=torch.float32)
        num_nodes = lm.shape[0]

        if adj_matrix is not None:
            edge_index = self._adj_to_edge_index(adj_matrix)
        elif self.topology == "anatomical" and num_nodes == 68:
            edge_index = self._anatomical_edge_index(num_nodes)
        elif self.topology == "delaunay":
            edge_index = self._delaunay_edge_index(node_coords)
        else:
            edge_index = self._knn_edge_index(node_coords, k=self.knn_k)

        data = Data(x=x, edge_index=edge_index, num_nodes=num_nodes)
        if self.add_edge_attr:
            data = self.add_edge_features(data, node_coords)
        return data

    @staticmethod
    def add_edge_features(data: Data, landmarks: np.ndarray) -> Data:
        """Compute vectorized geometric edge attributes ``[distance, sin(angle), cos(angle)]``."""
        edge_index = data.edge_index
        num_edges = int(edge_index.shape[1])
        if num_edges == 0:
            data.edge_attr = torch.zeros((0, 3), dtype=torch.float32)
            return data

        src = edge_index[0].cpu().numpy()
        dst = edge_index[1].cpu().numpy()
        diff = landmarks[dst] - landmarks[src]
        dist = np.linalg.norm(diff, axis=1)
        angle = np.arctan2(diff[:, 1], diff[:, 0])
        edge_attr = np.stack([dist, np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)
        data.edge_attr = torch.from_numpy(edge_attr)
        return data
