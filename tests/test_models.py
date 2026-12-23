"""Tests for attention batch-independence, GCNNBranch AMP/stability, and ensemble forward/backward."""

from __future__ import annotations

import torch
from torch_geometric.data import Batch

from facial_paralysis.config import DEFAULT_CONFIG
from facial_paralysis.data.graph_builder import GraphBuilder
from facial_paralysis.models.attention import CBAM, CrossModalAttention
from facial_paralysis.models.baseline_cnn import CustomCNN, create_baseline_model
from facial_paralysis.models.ensemble import FacialParalysisEnsemble
from facial_paralysis.models.gcn import GCNNBranch
from facial_paralysis.models.mobilenetv3 import MobileNetV3Branch
from tests.test_asymmetry_and_graph import make_symmetric_landmarks


def _make_graph_batch(batch_size: int, add_edge_attr: bool = False) -> Batch:
    builder = GraphBuilder(topology="anatomical", add_edge_attr=add_edge_attr)
    graphs = []
    for i in range(batch_size):
        lm = make_symmetric_landmarks()
        lm[54, 1] += float(i * 4.0)
        graphs.append(builder.build_graph(lm))
    return Batch.from_data_list(graphs)


def test_cross_modal_attention_is_strictly_batch_independent_3d() -> None:
    torch.manual_seed(0)
    attn = CrossModalAttention(img_dim=64, graph_dim=64, hidden_dim=32, num_heads=4, dropout=0.0)
    attn.eval()

    img_batch = torch.randn(4, 64)
    graph_nodes = torch.randn(4, 68, 64)
    mask = torch.ones(4, 68, dtype=torch.bool)

    out_batch = attn(img_batch, graph_nodes, graph_mask=mask)
    out_single = attn(img_batch[0:1], graph_nodes[0:1], graph_mask=mask[0:1])
    assert torch.allclose(out_batch[0:1], out_single, atol=1e-5)

    # Perturbing other samples in the batch must NOT affect sample 0.
    perturbed_img = img_batch.clone()
    perturbed_nodes = graph_nodes.clone()
    perturbed_img[1:] = 1e4
    perturbed_nodes[1:] = -1e4
    out_perturbed = attn(perturbed_img, perturbed_nodes, graph_mask=mask)
    assert torch.allclose(out_batch[0:1], out_perturbed[0:1], atol=1e-5)


def test_cross_modal_attention_is_strictly_batch_independent_2d() -> None:
    torch.manual_seed(1)
    attn = CrossModalAttention(img_dim=64, graph_dim=64, hidden_dim=32, num_heads=4, dropout=0.0)
    attn.eval()

    img_batch = torch.randn(4, 64)
    graph_batch = torch.randn(4, 64)

    out_batch = attn(img_batch, graph_batch)
    out_single = attn(img_batch[2:3], graph_batch[2:3])
    assert torch.allclose(out_batch[2:3], out_single, atol=1e-5)


def test_gcn_branch_layers_edge_attr_and_numerical_stability() -> None:
    for num_layers in (1, 2, 3):
        gcn = GCNNBranch(input_dim=2, hidden_dim=32, output_dim=64, num_layers=num_layers)
        batch = _make_graph_batch(3, add_edge_attr=False)
        pooled, dense, mask = gcn(batch, return_nodes=True)
        assert pooled.shape == (3, 64)
        assert dense.shape == (3, 68, 64)
        assert mask.shape == (3, 68)
        assert torch.isfinite(pooled).all()

    # Edge-attribute mode (GINEConv)
    gcn_edge = GCNNBranch(input_dim=2, hidden_dim=32, output_dim=64, num_layers=2, use_edge_attr=True)
    batch_edge = _make_graph_batch(2, add_edge_attr=True)
    out_edge = gcn_edge(batch_edge)
    assert out_edge.shape == (2, 64)
    assert torch.isfinite(out_edge).all()

    # Half-precision (bfloat16) dtype safety for scatter_add_ pooling
    gcn_bf16 = GCNNBranch(input_dim=2, hidden_dim=32, output_dim=64, num_layers=2).to(torch.bfloat16)
    gcn_bf16.eval()
    batch_bf16 = _make_graph_batch(2)
    batch_bf16.x = batch_bf16.x.to(torch.bfloat16)
    out_bf16 = gcn_bf16(batch_bf16)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()


def test_cbam_and_mobilenetv3_branch() -> None:
    cbam = CBAM(24, reduction=6)
    x = torch.randn(2, 24, 56, 56)
    assert cbam(x).shape == x.shape

    branch = MobileNetV3Branch(feature_dim=128, pretrained=False, use_attention=True)
    img = torch.randn(2, 3, 224, 224)
    feat = branch(img)
    assert feat.shape == (2, 128)


def test_ensemble_end_to_end_and_batch_independence_in_eval() -> None:
    cfg = {
        **DEFAULT_CONFIG,
        "model": {
            **DEFAULT_CONFIG["model"],
            "mobilenetv3": {"feature_dim": 64, "pretrained": False},
            "gcn": {
                "input_dim": 2,
                "hidden_dim": 32,
                "output_dim": 64,
                "num_layers": 2,
                "dropout": 0.1,
                "use_edge_attr": False,
            },
            "attention": {
                "use_spatial_attention": True,
                "cross_modal_hidden_dim": 32,
                "cross_modal_heads": 4,
                "dropout": 0.0,
            },
            "ensemble": {"classifier_hidden": 64, "dropout": 0.1},
        },
    }

    model = FacialParalysisEnsemble(cfg)
    imgs = torch.randn(3, 3, 224, 224)
    graphs = _make_graph_batch(3)

    # Train-mode forward + backward
    logits, asym, img_f, graph_f = model(imgs, graphs)
    assert logits.shape == (3, 1)
    assert asym.shape == (3, 1)
    assert img_f.shape == (3, 64)
    assert graph_f.shape == (3, 64)
    (logits.sum() + asym.sum()).backward()

    # Eval-mode single-sample vs batched consistency
    model.eval()
    with torch.no_grad():
        logits_b, asym_b, _, _ = model(imgs, graphs)
        single_graph = Batch.from_data_list([graphs.to_data_list()[0]])
        logits_1, asym_1, _, _ = model(imgs[0:1], single_graph)
        emb = model.get_embeddings(imgs, graphs)

    assert torch.allclose(logits_b[0:1], logits_1, atol=1e-4)
    assert torch.allclose(asym_b[0:1], asym_1, atol=1e-4)
    assert emb.shape == (3, 128)


def test_baseline_cnn_models() -> None:
    x = torch.randn(2, 3, 224, 224)
    cnn = CustomCNN(num_classes=2, dropout=0.3)
    assert cnn(x).shape == (2, 2)

    resnet = create_baseline_model("resnet50", num_classes=2, pretrained=False)
    assert resnet(x).shape == (2, 2)
