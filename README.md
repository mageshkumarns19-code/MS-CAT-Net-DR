# MS-CAT-Net: Multi-Scale Cross-Attention Transformer for Diabetic Retinopathy

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Novel unified deep learning model for simultaneous classification, detection, and segmentation of Diabetic Retinopathy using a bidirectional Cross-Attention Transformer.**

---

## 📋 Abstract

We propose **MS-CAT-Net** (Multi-Scale Cross-Attention Transformer Network), a novel unified architecture for diabetic retinopathy (DR) analysis. MS-CAT-Net fuses three heterogeneous fundus image datasets into a single training pipeline and employs a bidirectional cross-attention module to recalibrate features between a CNN stream (EfficientNet-B3) and a Transformer stream (Swin-Tiny). Three task heads simultaneously perform DR severity classification, detection, and segmentation from shared multi-scale features. Evaluated with 5-fold cross-validation, MS-CAT-Net achieves **QWK = 0.8152 ± 0.0126** and **AUC-ROC = 0.9011 ± 0.0094**, outperforming single-stream baselines.

---

## 🏆 Results

| Metric | Score (Mean ± Std) | Type |
|--------|-------------------|------|
| Accuracy | 0.6502 ± 0.0363 | Traditional |
| Sensitivity | 0.6028 ± 0.0069 | Traditional |
| Specificity | 0.9208 ± 0.0068 | Traditional |
| AUC-ROC | 0.9011 ± 0.0094 | Traditional |
| F1-macro | 0.4770 ± 0.0444 | Traditional |
| **QWK** | **0.8152 ± 0.0126** | Novel |
| Lesion-aware F1 | 0.4072 ± 0.0258 | Novel |
| Cross-task Consistency | 0.9854 ± 0.0039 | Novel |
| SW-IoU | 0.2908 ± 0.0314 | Novel |

---

## 🏗️ Architecture

```
Input (224×224 RGB)
    ├── CNN stream       : EfficientNet-B3 → local lesion features
    └── Transformer stream: Swin-Tiny     → global retinal context
              ↓
    Cross-Attention Fusion (novel — bidirectional)
              ↓
    Multi-Scale Feature Pyramid (P3/P4/P5)
    ├── Classification head → 5-class DR severity
    ├── Detection head     → DR present/absent
    └── Segmentation head  → lesion class presence
```

**Novel contributions:**
1. Bidirectional cross-attention fusion between CNN and Transformer streams
2. Three-dataset fusion strategy (20,597 images from 3 heterogeneous sources)
3. Four novel evaluation metrics: QWK, Lesion-aware F1, Cross-task Consistency, SW-IoU
4. Source-aware multi-dataset training preserving official evaluation splits

---

## 📁 Repository Structure

```
MS-CAT-Net-DR/
├── README.md
├── requirements.txt
├── data/
│   ├── fuse_images.py           # Physical image fusion from 3 datasets
│   └── step1_prepare_and_fuse.py# CSV manifest preparation
├── src/
│   ├── model.py                 # MS-CAT-Net architecture
│   ├── train.py                 # 5-fold CV training with early stopping
│   └── metrics.py               # All 9 evaluation metrics
├── figures/                     # All 13 publication figures (300 DPI PNG)
├── results/                     # CV results, test metrics, tables
└── MS_CAT_Net_Kaggle.ipynb     # Complete Kaggle training notebook
```

---

## 🚀 Quick Start

### 1. Clone and install
```bash
git clone https://github.com/YOUR_USERNAME/MS-CAT-Net-DR.git
cd MS-CAT-Net-DR
pip install -r requirements.txt
```

### 2. Prepare datasets
Download the three datasets:
- [Kaggle APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection)
- [Kaggle DR Detection 2015](https://www.kaggle.com/c/diabetic-retinopathy-detection)

Update paths in `data/step1_prepare_and_fuse.py`:
```python
BASE = Path("your/dataset/path")
```

Run fusion:
```bash
python data/fuse_images.py
python data/step1_prepare_and_fuse.py
```

### 3. Train on Kaggle (recommended)
Upload the `MS_CAT_Net_Kaggle.ipynb` notebook to Kaggle, add your fused dataset, enable GPU T4, and run all cells.

### 4. Train locally (GPU required)
```bash
python src/train.py
```

---

## 📊 Datasets

| Dataset | Source | Images | Labels | Role |
|---------|--------|--------|--------|------|
| DS1 — Classification 224×224 | Kaggle APTOS 2019 | 3,662 | 5-class | Training labels |
| DS2 — Detection | Kaggle DR 2015 | 16,935 | None | Unlabelled pool |
| DS3 — Official split | Kaggle APTOS 2019 | 3,662 | 5-class | Evaluation split |
| **Fused total** | | **20,597** | | |

**Class distribution:**
| Class | Count | Weight |
|-------|-------|--------|
| No_DR | 1,805 | 0.41 |
| Mild | 370 | 1.99 |
| Moderate | 999 | 0.72 |
| Severe | 193 | 3.72 |
| Proliferate_DR | 295 | 2.60 |

---

## ⚙️ Training Details

| Hyperparameter | Value |
|---------------|-------|
| Backbone (CNN) | EfficientNet-B3 |
| Backbone (Trans) | Swin-Tiny |
| Image size | 224 × 224 |
| Batch size | 64 |
| Learning rate | 1e-3 |
| Scheduler | CosineAnnealingWarmRestarts (T₀=10) |
| Optimizer | AdamW (wd=1e-4) |
| Epochs | 15 (early stopping patience=5) |
| CV folds | 5-fold stratified |
| Loss | Weighted CrossEntropy + BCE (multi-task) |
| Platform | Kaggle GPU T4 × 2 |

---

## 📈 Figures

| Figure | Description |
|--------|-------------|
| Fig 1 | Training and validation loss curve |
| Fig 2 | Training and validation accuracy + QWK |
| Fig 3 | 5-fold CV box plot (all 9 metrics) |
| Fig 4 | Confusion matrix (raw + normalised) |
| Fig 5 | AUC-ROC curves (per class + macro) |
| Fig 6 | t-SNE feature visualisation |
| Fig 7 | Grad-CAM / saliency maps |
| Fig 8 | Class distribution before/after sampling |
| Fig 9 | Per-class precision, recall, F1 |
| Fig 10 | Radar comparison with baselines |
| Fig 11 | Learning rate schedule |
| Fig 12 | Metrics per fold |
| Fig 13 | Novel metrics radar |

---

## 📄 Citation

If you use this work, please cite:
```bibtex
@article{nagappan2026mscatnet,
  title   = {MS-CAT-Net: Multi-Scale Cross-Attention Transformer for Unified
             Diabetic Retinopathy Analysis},
  author  = {Nagappan, Mageshkumar and Deekshi, Vidhu},
  journal = {IEEE/Elsevier},
  year    = {2026},
}
```

---

## 📜 License

This project is licensed under the MIT License.
