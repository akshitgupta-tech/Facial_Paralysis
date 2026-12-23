"""CLI entrypoint for training and cross-validating the MobileNetV3-Small + GCNN hybrid model."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from facial_paralysis.config import load_config, seed_everything
from facial_paralysis.data.dataset import (
    FacialParalysisMultimodalDataset,
    discover_image_dataset,
    get_transforms,
    multimodal_collate_fn,
)
from facial_paralysis.data.graph_builder import GraphBuilder
from facial_paralysis.data.landmark_detector import LandmarkDetector
from facial_paralysis.data.preprocessing import FacePreprocessor
from facial_paralysis.models.ensemble import FacialParalysisEnsemble
from facial_paralysis.training.cross_validation import CrossValidator, FoldTrainer
from facial_paralysis.training.metrics import compute_binary_metrics, to_json_serializable
from facial_paralysis.training.trainer import Trainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the hybrid MobileNetV3 + GCNN model.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="YAML config path")
    parser.add_argument("--data-dir", type=str, default=None, help="Root directory containing NonStroke/ and Stroke/")
    parser.add_argument("--landmarks-dir", type=str, default=None, help="Directory for cached .npy landmarks")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for checkpoints, logs, and plots")
    parser.add_argument("--predictor-path", type=str, default=None, help="Path to dlib 68-landmark .dat file")
    parser.add_argument("--extract-landmarks", action="store_true", help="Pre-extract and cache dlib landmarks before training")
    parser.add_argument("--cv", action="store_true", help="Run K-Fold cross-validation instead of single split")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--device", type=str, default=None, help="Device override (cuda or cpu)")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained MobileNetV3 weights")
    return parser.parse_args()


def _build_dataset(
    paths: list[Path],
    labels: list[int],
    config: dict[str, Any],
    train: bool,
    return_paths: bool = False,
) -> FacialParalysisMultimodalDataset:
    data_cfg = config["data"]
    img_size = int(data_cfg["img_size"])
    preprocessor = FacePreprocessor(img_size=img_size, use_clahe=bool(data_cfg["use_clahe"]))
    graph_builder = GraphBuilder(
        topology=str(data_cfg.get("graph_topology", "anatomical")),
        add_edge_attr=bool(data_cfg.get("use_edge_attr", False)),
    )
    return FacialParalysisMultimodalDataset(
        image_paths=paths,
        labels=labels,
        landmarks_dir=config["paths"]["landmarks_dir"],
        preprocessor=preprocessor,
        graph_builder=graph_builder,
        transform=get_transforms(train=train, img_size=img_size, include_horizontal_flip=False),
        img_size=img_size,
        align_faces=bool(data_cfg.get("align_faces", True)),
        detect_and_crop=bool(data_cfg.get("detect_and_crop", False)),
        random_horizontal_flip=train,
        return_paths=return_paths,
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    if args.data_dir:
        config["paths"]["data_dir"] = args.data_dir
    if args.landmarks_dir:
        config["paths"]["landmarks_dir"] = args.landmarks_dir
    if args.output_dir:
        config["paths"]["results"] = args.output_dir
    if args.predictor_path:
        config["paths"]["dlib_predictor"] = args.predictor_path
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
    if args.no_pretrained:
        config["model"]["mobilenetv3"]["pretrained"] = False

    seed = int(config.get("seed", 42))
    seed_everything(seed)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)

    paths, labels = discover_image_dataset(config["paths"]["data_dir"])
    if not paths:
        raise RuntimeError(f"No valid images found in {config['paths']['data_dir']}")
    logger.info("Discovered %d images (%d Stroke, %d Non-Stroke)", len(paths), sum(labels), len(labels) - sum(labels))

    if args.extract_landmarks:
        detector = LandmarkDetector(predictor_path=config["paths"]["dlib_predictor"])
        detector.detect_batch(paths, save_dir=config["paths"]["landmarks_dir"])
        logger.info("Cached landmarks into %s", config["paths"]["landmarks_dir"])

    paths_arr = np.asarray(paths, dtype=object)
    labels_arr = np.asarray(labels, dtype=int)

    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        paths_arr,
        labels_arr,
        test_size=float(config["data"]["test_size"]),
        random_state=seed,
        stratify=labels_arr,
    )

    batch_size = int(config["data"]["batch_size"])
    num_workers = int(config["data"]["num_workers"])
    test_ds = _build_dataset(test_paths.tolist(), test_labels.tolist(), config, train=False, return_paths=True)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=multimodal_collate_fn,
    )

    if args.cv:
        cv_cfg = config["cross_validation"]
        cv = CrossValidator(
            n_folds=int(cv_cfg["n_folds"]),
            stratified=bool(cv_cfg.get("stratified", True)),
            shuffle=bool(cv_cfg.get("shuffle", True)),
            random_state=seed,
        )
        folds = cv.split_data(list(range(len(train_val_paths))), train_val_labels.tolist())
        fold_models: list[torch.nn.Module] = []

        for fold_info in folds:
            fold_idx = fold_info["fold"]
            tr_idx = fold_info["train_indices"]
            va_idx = fold_info["val_indices"]

            tr_ds = _build_dataset(
                train_val_paths[tr_idx].tolist(), train_val_labels[tr_idx].tolist(), config, train=True
            )
            va_ds = _build_dataset(
                train_val_paths[va_idx].tolist(), train_val_labels[va_idx].tolist(), config, train=False
            )
            tr_loader = DataLoader(
                tr_ds,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                collate_fn=multimodal_collate_fn,
            )
            va_loader = DataLoader(
                va_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=multimodal_collate_fn,
            )

            model = FacialParalysisEnsemble(config)
            fold_trainer = FoldTrainer(model, config, device, fold_idx=fold_idx)
            best_metrics, history = fold_trainer.train(
                tr_loader,
                va_loader,
                epochs=int(config["training"]["epochs"]),
                patience=int(config["training"]["early_stopping_patience"]),
            )
            cv.fold_results[fold_idx] = best_metrics
            cv.fold_histories[fold_idx] = history
            fold_models.append(fold_trainer.model)

        out_dir = Path(config["paths"]["results"]) / "cv_results"
        summary = cv.aggregate_fold_results(out_dir)

        _, ens_probs, _ = cv.create_ensemble_prediction(fold_models, test_loader, device, method="averaging")
        test_metrics = compute_binary_metrics(test_labels.tolist(), ens_probs, threshold=0.5)
        with (out_dir / "ensemble_test_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(to_json_serializable({"cv_summary": summary, "test_metrics": test_metrics}), handle, indent=2)
        logger.info("CV finished. Ensemble Test F1=%.4f | AUC=%.4f", test_metrics["f1"], test_metrics["auc"])
        return

    tr_paths, va_paths, tr_labels, va_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=float(config["data"]["val_size"]),
        random_state=seed,
        stratify=train_val_labels,
    )
    train_ds = _build_dataset(tr_paths.tolist(), tr_labels.tolist(), config, train=True)
    val_ds = _build_dataset(va_paths.tolist(), va_labels.tolist(), config, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=multimodal_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=multimodal_collate_fn,
    )

    model = FacialParalysisEnsemble(config)
    trainer = Trainer(model, config, device=device)
    run_dir = trainer.train(train_loader, val_loader)
    test_metrics = trainer.evaluate_test_set(test_loader, val_loader=val_loader)
    logger.info(
        "Run complete (%s). Test Acc=%.4f | F1=%.4f | AUC=%.4f | Threshold=%.2f",
        run_dir,
        test_metrics["accuracy"],
        test_metrics["f1_score"],
        test_metrics["auc_roc"],
        test_metrics["threshold"],
    )


if __name__ == "__main__":
    main()
