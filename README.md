# Brain Tumor MRI Classification & Grad-CAM Screening Assistant

Deep Learning decision-support prototype for 4-class Brain MRI tumor classification (**Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**) with automatic black-border brain cropping, Grad-CAM visual explainability, 4-model benchmarking (**ResNet50**, **EfficientNet-B0**, **ViT-B/16**, **Custom CNN**), and an interactive **Streamlit** web application.

> **Medical Disclaimer:** This repository is an educational decision-support prototype trained on public Kaggle MRI data. It is **not** a certified medical device and must **not** be used as a substitute for professional radiological diagnosis.

---

## Key Features

- **MRI Preprocessing (`src/preprocessing.py`):** Automatic black-border removal (`crop_brain`) via OpenCV contour detection (with a pure-NumPy fallback), 3-channel RGB conversion, and ImageNet normalization.
- **Reproducible Data Pipeline (`src/dataset.py`):** Direct Kaggle download via `kagglehub` (`masoudnickparvar/brain-tumor-mri-dataset`), stratified 80/20 Train/Val split, and MRI-safe augmentations.
- **Unified Training Pipeline (`src/train.py`):** Supports `custom_cnn`, `efficientnet_b0`, `resnet50`, and `vit_b_16` with CUDA AMP, `AdamW`, `ReduceLROnPlateau`, `EarlyStopping`, backbone warmup freezing (`--freeze-backbone-epochs`), `--label-smoothing`, best checkpointing, and JSON/CSV logging.
- **Evaluation & Benchmarking (`src/evaluate.py`, `src/compare_models.py`):** Computes Accuracy, Macro Precision/Recall/F1, Macro ROC-AUC, per-class metrics, Confusion Matrices, ROC curves, and inference latency benchmarks.
- **Explainable Inference (`src/inference.py`):** Pure-PyTorch Grad-CAM attention heatmaps (`overlay_heatmap`) highlighting the MRI region driving each prediction.
- **Interactive Streamlit Prototype (`app/streamlit_app.py`):**
  - Single-image screening with 3-panel visualization (*Original → Brain-Cropped → Grad-CAM Overlay*) and color-scale legend.
  - **Batch & Folder Screening:** Upload multiple images (`Ctrl+A`), drag-and-drop an entire folder, upload a `.zip` archive, or point to a local folder path — with triage priority sorting, category filtering, CSV export, and per-scan Grad-CAM inspection.

---

## Repository Structure

```text
├── app/
│   └── streamlit_app.py             # Interactive Streamlit screening UI
├── notebooks/
│   ├── 01_eda.ipynb                 # Exploratory Data Analysis (EDA)
│   ├── train_colab.ipynb            # Colab GPU training (CustomCNN & EfficientNet-B0) + interactive testing
│   ├── train_resnet50_colab.ipynb   # Colab GPU fine-tuning & evaluation (ResNet50)
│   └── train_vit_colab.ipynb        # Colab GPU fine-tuning & evaluation (ViT-B/16)
├── src/
│   ├── preprocessing.py             # Brain cropping & torchvision transforms
│   ├── dataset.py                   # KaggleHub loader & stratified DataLoaders
│   ├── train.py                     # Model builders, training loop, EarlyStopping & CLI
│   ├── inference.py                 # Checkpoint loading, Grad-CAM & single-image prediction
│   ├── evaluate.py                  # Test-set metrics, Confusion Matrix, ROC curves & latency
│   └── compare_models.py            # Multi-model comparison tables & benchmark charts
├── reports/
│   ├── eda/                         # Dataset distribution, resolution & cropping plots
│   ├── eval/                        # Per-model JSON metrics, confusion matrices & ROC curves
│   └── model_comparison.{csv,md}    # Aggregated 4-model benchmark summary & charts
├── tests/                           # Unit tests for data, training, inference, eval & app
├── models/                          # Place downloaded .pth checkpoints here (gitignored)
├── data/                            # Local dataset / optional data/samples/ (gitignored)
├── requirements.txt                 # Colab, Streamlit & local pip dependencies
├── pyproject.toml                   # uv project specification
└── ENVIRONMENT.md                   # Detailed local uv + CUDA environment guide
```

---

## Quick Start (Cloning & Running the Project)

### 1. Clone the Repository

```bash
git clone https://github.com/finkord/deepLearning.git
cd deepLearning
```

*(If working on the latest development branch, switch to `dev`: `git checkout dev`.)*

### 2. Set Up the Python Environment

Requires **Python 3.12+**. Choose whichever setup fits your workflow:

#### Option A — Standard `venv` + `pip` (Recommended for Running Streamlit Locally)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Lightweight CPU PyTorch (~200 MB) — fast and sufficient for Streamlit + Grad-CAM:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### Option B — `uv` (NVIDIA GPU / Local Jupyter Workflow)

```bash
uv sync
```
See [ENVIRONMENT.md](ENVIRONMENT.md) for full `uv` + CUDA + VS Code / Jupyter Lab setup details.

### 3. Download Pretrained Checkpoints

Trained `.pth` weights are hosted on the repository's **GitHub Releases** page (excluded from Git history):

1. Open **Releases** on GitHub and download the desired `.pth` files (`resnet50_best.pth`, `efficientnet_b0_best.pth`, `vit_b_16_best.pth`, `custom_cnn_best.pth`).
2. Place them into the local `models/` folder (or upload a `.pth` file directly inside the Streamlit sidebar).

### 4. Launch the Interactive Streamlit Prototype

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser. You can:
- Select a checkpoint from `models/` (or upload one in the sidebar).
- Drop a single MRI scan, multiple images (`Ctrl+A`), an entire folder (drag & drop), or a `.zip` archive.
- Inspect Grad-CAM attention overlays, triage priority, probability distributions, and export batch results as CSV.

---

## Training & Evaluation Workflows

### Option A — Google Colab (GPU, Zero Local Setup)

The dataset (7,200 MRI images: 5,600 Training + 1,600 Testing) is fetched automatically inside Colab via `kagglehub` — no manual dataset download required.

- **EDA:** `notebooks/01_eda.ipynb`
- **CustomCNN & EfficientNet-B0 + Interactive Upload/Gradio:** [Open in Colab](https://colab.research.google.com/github/finkord/deepLearning/blob/dev/notebooks/train_colab.ipynb)
- **ResNet50:** `notebooks/train_resnet50_colab.ipynb`
- **ViT-B/16:** `notebooks/train_vit_colab.ipynb`

### Option B — CLI Commands (Colab Terminal or Local GPU)

```bash
# Train baseline Custom CNN (downloads Kaggle dataset automatically)
python -m src.train --model custom_cnn --download-kaggle --epochs 20 --batch-size 32 --lr 1e-3

# Fine-tune EfficientNet-B0 (3-epoch backbone warmup + label smoothing)
python -m src.train --model efficientnet_b0 --download-kaggle --epochs 20 --batch-size 32 --lr 3e-4 --freeze-backbone-epochs 3 --label-smoothing 0.1

# Evaluate a checkpoint on the held-out Testing split (1,600 scans)
python -m src.evaluate --checkpoint models/efficientnet_b0_best.pth --download-kaggle --output-dir reports/eval

# Regenerate multi-model comparison tables & charts
python -m src.compare_models --eval-dir reports/eval --output-dir reports

# Run unit tests
python -m unittest discover -s tests -v
```

---

## Benchmark Results (Held-Out Test Set — 1,600 MRI Scans)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro ROC-AUC | Mean Latency | Params | Checkpoint Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`resnet50`** | **95.81%** | **96.06%** | **95.81%** | **95.75%** | **99.14%** | 7.58 ms *(CUDA)* | 23.52M | 90.01 MB |
| **`vit_b_16`** | 95.25% | 95.52% | 95.25% | 95.17% | **99.14%** | 15.29 ms *(CUDA)* | 85.80M | 327.37 MB |
| **`efficientnet_b0`** *(LS=0.1)* | 95.25% | 95.64% | 95.25% | 95.16% | 98.02% | 8.50 ms *(CUDA)* | **4.01M** | **15.60 MB** |
| **`custom_cnn`** *(baseline)* | 83.31% | 85.39% | 83.31% | 82.99% | 94.82% | **1.08 ms** *(CUDA)* | **0.39M** | **1.50 MB** |

### Key Takeaways
- **Transfer Learning Impact:** Pretrained architectures outperform the from-scratch `CustomCNN` baseline by **+11.9 to +12.5 percentage points** on test accuracy and produce dramatically cleaner tumor-focused Grad-CAM localizations.
- **Best Accuracy:** `ResNet50` leads overall with **95.81% accuracy** and **99.14% ROC-AUC**.
- **Best Efficiency / Deployment Trade-off:** `EfficientNet-B0` (trained with 3-epoch backbone warmup + `label_smoothing=0.1`) matches `ViT-B/16` at **95.25% accuracy** with well-calibrated probabilities while being **21x smaller** (`15.60 MB` vs `327.37 MB`) and nearly **6x smaller** than `ResNet50`.

---

## Visual Reports

### Exploratory Data Analysis & Brain Cropping
![Class Distribution](reports/eda/class_distribution.png)
![Brain Crop Comparison](reports/eda/brain_crop_comparison.png)

### Model Comparison & Per-Class Recall
![Model Metrics Comparison](reports/model_comparison_metrics.png)
![Per-Class Recall Comparison](reports/model_comparison_recall.png)
![Speed vs Accuracy Trade-off](reports/model_comparison_tradeoff.png)

### Confusion Matrices (Top Models)
![ResNet50 Confusion Matrix](reports/eval/resnet50_confusion_matrix.png)
![EfficientNet-B0 Confusion Matrix](reports/eval/efficientnet_b0_confusion_matrix.png)
