"""CLI entrypoint for leak-free image-only baseline training (Custom CNN / ResNet50)."""

from __future__ import annotations

import argparse
import logging

from facial_paralysis.config import seed_everything
from facial_paralysis.data.dataset import discover_image_dataset
from facial_paralysis.training.baseline_trainer import BaselineConfig, run_baseline_experiment

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline CustomCNN or ResNet50 model.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with NonStroke/ and Stroke/ folders")
    parser.add_argument("--output-dir", type=str, default="outputs/baseline", help="Directory for checkpoints and reports")
    parser.add_argument("--model-type", choices=["resnet50", "cnn"], default="resnet50")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--balance-strategy", choices=["class_weights", "sampler", "none"], default="class_weights")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    paths, labels = discover_image_dataset(args.data_dir)
    if not paths:
        raise RuntimeError(f"No valid images found under {args.data_dir}")

    cfg = BaselineConfig(
        model_type=args.model_type,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        k_folds=args.k_folds,
        learning_rate=args.lr,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
        balance_strategy=args.balance_strategy,
        seed=args.seed,
    )

    results = run_baseline_experiment(paths, labels, output_dir=args.output_dir, cfg=cfg, device=args.device)
    test_m = results["final_test"]
    logger.info(
        "Baseline (%s) finished. Holdout Test Acc=%.4f | F1=%.4f | AUC=%.4f | Saved: %s",
        cfg.model_type,
        test_m["accuracy"],
        test_m["f1"],
        test_m.get("roc_auc", 0.0),
        results["checkpoint_path"],
    )


if __name__ == "__main__":
    main()
