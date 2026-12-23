"""CLI entrypoint for evaluating a trained hybrid checkpoint and saving landmark overlays."""

from __future__ import annotations

import argparse
import logging

import torch
from torch.utils.data import DataLoader

from facial_paralysis.config import load_config
from facial_paralysis.data.dataset import (
    FacialParalysisMultimodalDataset,
    discover_image_dataset,
    get_transforms,
    multimodal_collate_fn,
)
from facial_paralysis.data.graph_builder import GraphBuilder
from facial_paralysis.data.preprocessing import FacePreprocessor
from facial_paralysis.evaluation.evaluate import run_evaluation_only

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained hybrid checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with NonStroke/ and Stroke/ folders")
    parser.add_argument("--landmarks-dir", type=str, default=None, help="Cached landmarks directory")
    parser.add_argument("--output-dir", type=str, default="outputs/eval", help="Output directory")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="YAML config path")
    parser.add_argument("--threshold", type=float, default=None, help="Optional probability threshold override")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    paths, labels = discover_image_dataset(args.data_dir)
    img_size = int(config["data"]["img_size"])
    dataset = FacialParalysisMultimodalDataset(
        image_paths=paths,
        labels=labels,
        landmarks_dir=args.landmarks_dir or config["paths"]["landmarks_dir"],
        preprocessor=FacePreprocessor(img_size=img_size, use_clahe=bool(config["data"]["use_clahe"])),
        graph_builder=GraphBuilder(
            topology=str(config["data"].get("graph_topology", "anatomical")),
            add_edge_attr=bool(config["data"].get("use_edge_attr", False)),
        ),
        transform=get_transforms(train=False, img_size=img_size),
        img_size=img_size,
        align_faces=bool(config["data"].get("align_faces", True)),
        detect_and_crop=bool(config["data"].get("detect_and_crop", False)),
        return_paths=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["data"]["batch_size"]),
        shuffle=False,
        collate_fn=multimodal_collate_fn,
    )

    metrics = run_evaluation_only(
        model_path=args.checkpoint,
        test_loader=loader,
        device=device,
        save_dir=args.output_dir,
        config_path=args.config,
        threshold=args.threshold,
    )
    logger.info(
        "Evaluation complete. Acc=%.4f | F1=%.4f | AUC=%.4f | Threshold=%.2f",
        metrics["accuracy"],
        metrics["f1"],
        metrics["auc"],
        metrics["threshold"],
    )


if __name__ == "__main__":
    main()
