"""Evaluation and visual landmark overlay generation for trained hybrid checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from facial_paralysis.config import load_config
from facial_paralysis.models.ensemble import FacialParalysisEnsemble
from facial_paralysis.training.metrics import compute_binary_metrics, to_json_serializable


def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized ``[3, H, W]`` tensor back to uint8 RGB ``[H, W, 3]``."""
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=img_tensor.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=img_tensor.dtype).view(3, 1, 1)
    img = img_tensor.detach().cpu() * std + mean
    arr = img.permute(1, 2, 0).numpy()
    return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)


def draw_visualization(
    img_tensor: torch.Tensor,
    landmarks: np.ndarray,
    img_path: str | Path | None,
    true_label: int,
    pred_label: int,
    prob: float,
    save_path: str | Path,
) -> Path:
    """Render facial landmarks, bounding box, and prediction summary onto an image."""
    img = denormalize(img_tensor)
    h, w, _ = img.shape

    lm = np.asarray(landmarks, dtype=np.float32).copy()
    has_landmarks = lm.ndim == 2 and lm.shape[0] > 0 and not np.allclose(lm, 0.0)

    if has_landmarks and img_path is not None and Path(img_path).exists():
        with Image.open(img_path) as orig:
            orig_w, orig_h = orig.size
        if orig_w > 0 and orig_h > 0:
            lm[:, 0] *= w / float(orig_w)
            lm[:, 1] *= h / float(orig_h)

    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)

    if has_landmarks:
        x_min, y_min = lm.min(axis=0).astype(int)
        x_max, y_max = lm.max(axis=0).astype(int)
        draw.rectangle([int(x_min), int(y_min), int(x_max), int(y_max)], outline="cyan", width=2)
        for x, y in lm:
            draw.ellipse([float(x) - 2, float(y) - 2, float(x) + 2, float(y) + 2], fill="lime")

    is_correct = int(pred_label) == int(true_label)
    lines = [
        f"Pred: {'STROKE' if pred_label == 1 else 'NON-STROKE'} ({prob:.2f})",
        f"True: {'STROKE' if true_label == 1 else 'NON-STROKE'}",
        "CORRECT" if is_correct else "WRONG",
    ]

    y_offset = 8
    text_color = "lime" if is_correct else "red"
    for line in lines:
        draw.text((11, y_offset + 1), line, fill="black")
        draw.text((10, y_offset), line, fill=text_color)
        y_offset += 18

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(out_path)
    return out_path


def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device | str,
    save_dir: str | Path,
    threshold: float = 0.5,
    max_visualizations: int = 50,
) -> dict[str, Any]:
    """Run inference on ``test_loader``, compute metrics, and save landmark visualizations."""
    dev = torch.device(device)
    model.eval()

    out_dir = Path(save_dir)
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_probs: list[float] = []
    all_targets: list[int] = []
    vis_count = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch[0].to(dev)
            graphs = batch[1].to(dev)
            targets = batch[2].reshape(-1)
            landmarks = batch[3]
            paths = batch[4] if len(batch) >= 5 else [None] * len(images)

            logits, _, _, _ = model(images, graphs)
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            preds = (probs >= threshold).astype(int)
            targets_np = targets.detach().cpu().numpy().reshape(-1).astype(int)

            for i in range(len(images)):
                if vis_count < max_visualizations:
                    draw_visualization(
                        images[i].cpu(),
                        landmarks[i].detach().cpu().numpy(),
                        paths[i],
                        int(targets_np[i]),
                        int(preds[i]),
                        float(probs[i]),
                        vis_dir / f"sample_{vis_count:04d}.png",
                    )
                    vis_count += 1

            all_probs.extend(probs.tolist())
            all_targets.extend(targets_np.tolist())

    metrics = compute_binary_metrics(all_targets, all_probs, threshold=threshold)
    all_preds = (np.asarray(all_probs) >= threshold).astype(int)
    metrics["classification_report"] = classification_report(
        all_targets,
        all_preds,
        labels=[0, 1],
        target_names=["Non-Stroke", "Stroke"],
        output_dict=True,
        zero_division=0,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(to_json_serializable(metrics), handle, indent=2)

    return metrics


def run_evaluation_only(
    model_path: str | Path,
    test_loader: DataLoader,
    device: torch.device | str,
    save_dir: str | Path,
    config_path: str | Path | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Load a saved hybrid checkpoint and run evaluation."""
    dev = torch.device(device)
    checkpoint = torch.load(model_path, map_location=dev, weights_only=False)

    if config_path is not None:
        config = load_config(config_path)
    elif "config" in checkpoint:
        config = checkpoint["config"]
    else:
        config = load_config(None)

    model = FacialParalysisEnsemble(config).to(dev)
    model.load_state_dict(checkpoint["model_state_dict"])

    eval_threshold = (
        float(threshold)
        if threshold is not None
        else float(checkpoint.get("best_threshold", 0.5))
    )
    return evaluate_model(model, test_loader, dev, save_dir, threshold=eval_threshold)
