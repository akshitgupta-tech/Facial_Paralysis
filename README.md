# Facial Paralysis Detection

Modular deep learning codebase for automated facial paralysis (stroke vs. non-stroke) detection, combining:

1. **Hybrid Multimodal PyTorch Framework (`src/facial_paralysis/`)** — fuses visual appearance features from **MobileNetV3-Small + CBAM** with 68-landmark facial geometry from a **Graph Convolutional Network (GCNN)** via **per-sample image-to-landmark cross-modal attention** and an auxiliary **bilateral facial asymmetry** regression head.
2. **Baseline Image-Only Trainers (`scripts/train_baseline.py`)** — leak-free Stratified K-Fold CV and holdout evaluation for **ResNet50** and **Custom CNN**.
3. **Streamlit Web Demo (`app.py`)** — single-image and batch inference interface for Keras ResNet50 `.keras` weights (loaded from local disk, `MODEL_URL`, or sidebar upload — no large binaries committed to Git).

> **Clinical Disclaimer:** This repository is a research and educational prototype. It is not a certified medical device and must not be used for clinical diagnosis.

---

## Project Structure

```text
Facial_Paralysis/
├── app.py                              # Streamlit ResNet50 inference app (single + batch)
├── configs/
│   └── config.yaml                     # Unified YAML config for hybrid training & CV
├── notebooks/
│   └── train_colab.ipynb               # Ready-to-run Google Colab GPU training notebook
├── scripts/
│   ├── train_hybrid.py                 # CLI: train / 5-fold CV hybrid MobileNetV3 + GCNN
│   ├── train_baseline.py               # CLI: train / 5-fold CV ResNet50 or Custom CNN
│   └── evaluate.py                     # CLI: evaluate checkpoint & export landmark overlays
├── src/facial_paralysis/
│   ├── config.py                       # Config loader & deterministic seeding
│   ├── data/
│   │   ├── dataset.py                  # Image-only & multimodal PyTorch Datasets + PyG collate
│   │   ├── graph_builder.py            # Anatomical (+ bilateral symmetry), Delaunay & k-NN graphs
│   │   ├── landmark_detector.py        # dlib 68-point landmark extractor with collision-free cache
│   │   └── preprocessing.py            # Face detection/crop, CLAHE, eye alignment & asymmetry index
│   ├── models/
│   │   ├── attention.py                # CBAM & per-sample multi-head CrossModalAttention
│   │   ├── baseline_cnn.py             # CustomCNN & ResNet50 baseline factory
│   │   ├── ensemble.py                 # FacialParalysisEnsemble (MobileNetV3 + GCNN + fusion)
│   │   ├── gcn.py                      # AMP-safe GCN / GINE branch with stable attention pooling
│   │   └── mobilenetv3.py              # MobileNetV3-Small backbone with stage-wise CBAM
│   ├── training/
│   │   ├── baseline_trainer.py         # Leak-free K-Fold CV + holdout baseline runner
│   │   ├── cross_validation.py         # CrossValidator, FoldTrainer & fold-ensemble inference
│   │   ├── early_stopping.py           # Deep-copied CPU checkpoint EarlyStopping
│   │   ├── losses.py                   # FocalLoss, AsymmetryAwareLoss & CombinedLoss
│   │   ├── metrics.py                  # MetricsCalculator & threshold-consistent binary metrics
│   │   └── trainer.py                  # Hybrid Trainer, MetricsTracker & headless GraphPlotter
│   └── evaluation/
│       └── evaluate.py                 # Checkpoint evaluation & landmark overlay renderer
├── tests/                              # Automated pytest suite (unit + end-to-end)
├── pyproject.toml                      # Package metadata, ruff & pytest configuration
├── requirements.txt                    # Streamlit inference dependencies
└── requirements-train.txt              # Full PyTorch + PyG + training dependencies
```

---

## Architecture Overview

```text
Input Face Image
    ├── 68-Point Facial Landmarks (dlib)
    │       ├── Bilateral Asymmetry Index (eye-line & IOD normalized, rotation/scale invariant)
    │       └── Landmark Graph G = (V, E) [anatomical + left/right symmetry edges]
    │               └── GCNN Branch -> Node Embeddings [B, 68, 256] + Pooled [B, 256]
    │
    └── Preprocessed Image (224 x 224, aligned + CLAHE)
            └── MobileNetV3-Small + CBAM -> Visual Embedding [B, 256]
                        │
        Per-Sample Multi-Head Cross-Modal Attention
        (Image Query attends over that patient's 68 landmark nodes)
                        │
          Concat [Attended Visual, Pooled Graph] (512-d)
               ├── Classification Head -> Stroke / Non-Stroke logit
               └── Asymmetry Regression Head (auxiliary task from Graph branch)
```

---

## Dataset & Results

Evaluated on **FIASNAS** (3,749 facial images covering stroke and non-stroke cases across varying lighting, orientation, expression, and background), using a 90% train+validation (5-fold CV) / 10% hold-out test split.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| CNN (baseline) | 0.6741 ± 0.0104 | 0.5568 ± 0.1544 | 0.6741 ± 0.0104 | 0.5537 ± 0.0290 |
| GCN (standalone) | 0.6691 ± 0.0246 | 0.4611 ± 0.2407 | 0.3196 ± 0.2722 | 0.3266 ± 0.2089 |
| MobileNetV3-Small | 0.9692 ± 0.0226 | 0.9206 ± 0.0526 | 0.9973 ± 0.0022 | 0.9566 ± 0.0298 |
| **Proposed (Hybrid)** | **0.9899 ± 0.0203** | **1.0000 ± 0.0000** | **0.9696 ± 0.0608** | **0.9835 ± 0.0329** |

> *Reported metrics are from the original PCS 220 (TIET Patiala, 2025) 5-fold CV experimental run prior to the codebase refactor.*

### Default Hyperparameters

| Parameter | Value |
|---|---|
| Image Size | 224 × 224 |
| Batch Size | 16 |
| K-Folds | 5 |
| Dropout Rate | 0.3 |
| Hidden Dimension | 128 |
| Output Dimension | 256 |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Epochs | 20 |

---

## Setup

### 1. Training & Research Environment (PyTorch)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt
pip install -e ".[dev]"
```

Optional: for 68-point facial landmark extraction, install `dlib` (`pip install dlib`, requires `cmake` and a C++ compiler) and download the shape predictor:

```bash
mkdir -p weights
wget -O weights/shape_predictor_68_face_landmarks.dat.bz2 \
  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bzip2 -df weights/shape_predictor_68_face_landmarks.dat.bz2
```

### 2. Streamlit Web App Environment

```bash
pip install -r requirements.txt
```

---

## Dataset Layout

Organize face images (e.g., **FIASNAS**) into two class directories:

```text
data/raw/
├── NonStroke/
│   ├── img_0001.jpg
│   └── ...
└── Stroke/
    ├── img_0001.jpg
    └── ...
```

---

## Usage

### Train Hybrid Model (Single Split)

```bash
python scripts/train_hybrid.py \
  --config configs/config.yaml \
  --data-dir data/raw \
  --landmarks-dir data/landmarks \
  --output-dir outputs/hybrid \
  --extract-landmarks
```

### Train Hybrid Model (5-Fold Cross-Validation + Ensemble Evaluation)

```bash
python scripts/train_hybrid.py \
  --config configs/config.yaml \
  --data-dir data/raw \
  --landmarks-dir data/landmarks \
  --output-dir outputs/hybrid_cv \
  --cv
```

### Train Baseline Models (Custom CNN or ResNet50)

```bash
python scripts/train_baseline.py \
  --data-dir data/raw \
  --output-dir outputs/baseline_resnet50 \
  --model-type resnet50 \
  --epochs 25 \
  --k-folds 5
```

### Evaluate a Saved Hybrid Checkpoint

```bash
python scripts/evaluate.py \
  --checkpoint outputs/hybrid/run_<timestamp>/checkpoints/best_model.pt \
  --data-dir data/raw \
  --landmarks-dir data/landmarks \
  --output-dir outputs/eval
```

### Run on Google Colab GPU

Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab with a GPU runtime (T4/L4), mount Google Drive pointing to your dataset, and execute the cells in order.

### Run the Streamlit ResNet50 Demo

Provide a trained `.keras` model in `weights/model.keras`, via `MODEL_URL`, or upload it in the sidebar:

```bash
# Option A: local file
cp /path/to/model.keras weights/model.keras
streamlit run app.py

# Option B: remote weights (e.g. GitHub Release or Hugging Face)
MODEL_URL="https://example.com/model.keras" streamlit run app.py
```

---

## Development & Testing

```bash
ruff check .
pytest -v
```
