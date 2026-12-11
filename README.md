# POLCOVID — Leakage-Free Multimodal COVID-19 Detection from Chest X-Rays and Clinical Metadata

**Leakage-Free Multimodal Hybrid ML + ResNet-18 CNN Fusion and Explainable Web Triage for COVID-19 Chest X-Ray Screening**

TY ERI project · Department of Computer Science & Engineering (AI & ML) · Vishwakarma Institute of Technology (BRACT's), Pune · Academic Year 2026–27

> **Research prototype only.** This project classifies `COVID-19` vs `NORMAL` chest radiographs for research and decision-support demonstration. It is not clinically validated and must not be used for diagnosis or treatment decisions.

---

## Table of contents

- [Overview](#overview)
- [Key results](#key-results)
- [System architecture](#system-architecture)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Reproducing the pipeline](#reproducing-the-pipeline)
- [Medora PulmoCare web app](#medora-pulmocare-web-app)
- [Tech stack](#tech-stack)
- [Limitations and future scope](#limitations-and-future-scope)
- [Team](#team)
- [References](#references)

---

## Overview

Automated COVID-19 screening from chest X-rays often reports inflated metrics because of **data leakage**: hospital-local patient IDs that collide across centres, and ad-hoc test splits. Naively combining clinical metadata with a strong CNN can also *hurt* accuracy, because weak tabular models (0.67–0.77 accuracy) drag down a CNN that already exceeds 0.90.

This project addresses both problems on the 15-hospital **POLCOVID** dataset:

1. **Leakage-free data engineering.** Patients are keyed by a composite `(hospital_id, patient_id)`. The official 300-image hold-out test split of Prazuch et al. (2025) is preserved untouched, and hospital, quality and subtype attributes are excluded from the features.
2. **Benchmarking.** 7 classical ML baselines on 12 clean clinical features, an image-only ResNet-18 CNN, and an end-to-end multimodal neural network.
3. **Principled hybrid fusion.** 4 hybrid ML + CNN architectures, tuned with out-of-fold cross-validation on the validation set only.
4. **Explainable deployment.** A Flask web app (*Medora PulmoCare*) that accepts DICOM or image uploads and shows a Grad-CAM lung heatmap.

## Key results

All models were trained on the official train split (2,851 scans), selected on validation (506 scans), and evaluated **once** on the official hold-out test set (300 scans: 150 COVID-19, 150 NORMAL).

| Model | Acc | Prec | Recall | Spec | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Best ML baseline (AdaBoost, ROC-AUC) | 0.6733 | 0.9063 | 0.3867 | 0.9600 | 0.5421 | 0.8314 |
| CNN (ResNet-18, image only) | 0.9067 | 0.9692 | 0.8400 | 0.9733 | 0.9000 | 0.9717 |
| Hybrid-1: Late Fusion Blend (t=0.26) | 0.9233 | 0.9379 | 0.9067 | 0.9400 | 0.9220 | 0.9721 |
| Hybrid-2: Gated Logit Fusion (t=0.25) | 0.9233 | 0.9568 | 0.8867 | 0.9600 | 0.9204 | 0.9720 |
| Hybrid-3: Stacking Meta-Learner (t=0.25) | 0.9200 | 0.9565 | 0.8800 | 0.9600 | 0.9167 | 0.9720 |
| **Hybrid-4: Feature-Level Fusion (t=0.37)** | **0.9267** | 0.9507 | **0.9000** | 0.9533 | **0.9247** | **0.9735** |

Hybrid-4 vs the CNN alone:

- Accuracy +2.00 points (90.67% → 92.67%)
- Recall +6.00 points (84.0% → 90.0%)
- Confusion matrix: CNN TN=146, FP=4, FN=24, TP=126 → Hybrid-4 TN=143, FP=7, FN=15, TP=135
- Even at the default 0.50 threshold, all four hybrids match or beat the CNN on accuracy, recall and ROC-AUC.

The seven ML baselines on clinical metadata alone reach 0.7862–0.8314 ROC-AUC. The Top-4 by validation ROC-AUC were Gradient Boosting, XGBoost, AdaBoost and the Metadata MLP. Per-hospital subgroup results are in `reports/evaluation_official/per_hospital_subgroup_metrics.csv`.

| ROC comparison | Confusion matrices |
|---|---|
| ![ROC](reports/figures_official/hybrid_model_comparison_roc.png) | ![Confusion matrices](reports/figures_official/hybrid_confusion_matrices.png) |

## System architecture

The system decouples representation learning from tabular ensembling in a two-stage, leakage-safe workflow.

| Stage | What happens |
|---|---|
| 1. Raw ingestion | 3,662 raw records → drop invalid, bad-quality and duplicate entries → **3,657 clean records / 3,657 unique patients** |
| 2. Official splitting | Keep the official 300-scan hold-out test set; split the remaining 3,357 patients (stratified by hospital and class) into **2,851 train / 506 validation** |
| 3A. CNN branch | `POLCOVIDCNN` — ResNet-18 with a 1-channel conv1, 224×224 grayscale input, dropout 0.3, 30 epochs; best epoch 21 (val loss 0.2169, val acc 0.9269). Extracts 512-d embeddings and logits |
| 3B. Tabular branch | 12 leakage-free features (sex and smoking one-hot, scaled age and pack-years, 4 missing-value flags) → 7 ML baselines → Top-4 chosen on validation ROC-AUC |
| 4. Hybrid fusion | Four architectures tuned with 5-fold stratified out-of-fold CV (seed 42), described below |
| 5. Web app | Flask server runs Hybrid-4 (threshold 0.37) and overlays a layer4 Grad-CAM heatmap |

**The four hybrid models** (`src/models/fusion/hybrid_fusion.py`):

1. **Hybrid-1, Late Fusion Blend** — weighted probability average (w_cnn = 0.95).
2. **Hybrid-2, Gated Logit Fusion** — confidence-gated CNN logit plus an ML residual logit (a = 0.6, τ = 2.5).
3. **Hybrid-3, Stacking Meta-Learner** — residual logistic regression (C = 0.05, a = 0.75) over CNN and Top-4 ML outputs.
4. **Hybrid-4, Feature-Level Fusion** — PCA-8 of the CNN embedding, CNN logit, 12 metadata features and Top-4 ML scores (gate g = 0.1, threshold t = 0.37). **Best model, used in the app.**

## Dataset

**POLCOVID** (Prazuch et al., 2025, *Scientific Reports*) is an open-access, multi-centre chest X-ray collection from 15 Polish hospitals (about 40.89 GB of raw DICOM and JPEG files, with clinical metadata TSVs and U-Net lung masks).

Things worth knowing:

- Raw `patient_id` values **reset per hospital**, so they collide across centres. This repo uses `unique_patient_id = hospital_id + "_" + patient_id`.
- These columns are excluded from training as leakage risks: `hospital_id`, `patient_id`, `patient_profile`, `quality`, `subtype`, `split`.
- The raw images are **not included** in this repository (see `.gitignore`). Download POLCOVID separately and place the files as described below.

## Repository structure

```
POLCOVID/
├── app/                      # Medora PulmoCare Flask web app
│   ├── app.py                #   routes + /api/predict
│   ├── components/           #   inference_service.py (Hybrid-4 + Grad-CAM)
│   ├── static/  templates/
├── configs/                  # YAML configs (config_official.yaml is the main one)
├── data/                     # Split CSVs only; images/raw data are git-ignored
├── docs/                     # Project report and student log book (.docx)
├── models/
│   ├── final/                # Earlier hybrid fusion model + config snapshot
│   └── final_official/       # Final Hybrid-4 model (joblib) + config snapshot
├── notebooks/                # 01 audit → 02 EDA → 03 baselines → 04 CNN → 05 metadata → 06 fusion → 07 explainability
├── reports/                  # EDA tables, evaluation CSVs, figures (…_official = final results)
├── src/
│   ├── preprocessing/        # manifest building, leakage-free official splits
│   ├── data_pipeline/        # DICOM/image loading, tabular transforms, datasets
│   ├── models/               # cnn/, baselines/, fusion/, multimodal_model.py
│   ├── training/             # train_cnn, train_baselines, train_hybrid_fusion, ...
│   ├── evaluation/           # metrics + evaluators
│   ├── inference/            # predict_hybrid.py (CLI)
│   └── verification/         # dataset audit and patient-overlap checks
├── tests/                    # test_hybrid_pipeline.py
├── RUNBOOK.md                # Research protocol for the CNN / multimodal experiments
└── CONTRIBUTING.md
```

## Getting started

**Requirements:** Python 3.12, and ideally a CUDA GPU (development used an NVIDIA RTX 4050 laptop GPU with 6 GB VRAM; inference runs on CPU).

```bash
git clone https://github.com/jshardul26/POLCOVID.git
cd POLCOVID
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install PyTorch for your platform first: https://pytorch.org/get-started/locally/
pip install torch torchvision
pip install scikit-learn==1.5.0 xgboost pandas numpy joblib pyyaml pillow pydicom opencv-python flask pytest

cp .env.example .env             # Windows: copy .env.example .env
```

> `requirements.txt` is currently empty. The versions above come from the project report (scikit-learn 1.5.0, XGBoost 3.2.0, Pandas 2.2.2, NumPy 2.5.3, Flask 2.1.2, PyTorch 2.14.0+cu126).
>
> **Windows note:** on Python 3.12 import `torch` *before* `scipy` / `scikit-learn` to avoid a `c10.dll` load conflict.

**Data layout.** Put the images under `data/polcovid/raw/` and `metadata_COVID.tsv` / `metadata_NORMAL.tsv` under `data/polcovid/metadata/`. Do not commit datasets, model weights or credentials.

## Reproducing the pipeline

Run from the repository root. Config paths live in `configs/config_official.yaml`.

```bash
# 0. Audit the dataset before any experiment
python src/verification/audit_active_dataset.py

# 1. Build leakage-free splits (official hold-out test + patient-level train/val)
python src/preprocessing/preprocess_polcovid.py --output-dir data/polcovid/splits_official

# 2. Train the image-only ResNet-18 CNN
python src/training/train_cnn.py --splits-dir data/polcovid/splits_official

# 3. Train the 7 ML baselines, pick the Top-4 on validation, and train the four
#    hybrid fusion models (out-of-fold CV). Uses the frozen CNN checkpoint from step 2
#    and caches its embeddings; the baselines are trained inside this script.
python src/training/train_hybrid_fusion.py --config configs/config_official.yaml

# (optional) Stand-alone baseline benchmark table -> reports/.../baseline_model_results.csv
python src/training/train_baselines.py

# 4. Evaluate once on the official 300-image hold-out test set
python src/evaluation/evaluate_hybrid_fusion.py --config configs/config_official.yaml

# 5. Run the tests
pytest tests/test_hybrid_pipeline.py
```

Rules this repo follows, and you should too: never use the test set to choose a model, threshold, epoch or hyperparameters. See [`RUNBOOK.md`](RUNBOOK.md) for the full experiment protocol.

**Single-image inference from the command line:**

```bash
python src/inference/predict_hybrid.py \
  --image path/to/xray.dcm --age 54 --sex Male --smoke No \
  --fusion-model feature_level_fusion \
  --config configs/config_official.yaml
```

## Medora PulmoCare web app

```bash
python -m app.app
# open http://127.0.0.1:5000   (set PORT to change the port)
```

- Upload a `.dcm`, `.jpg`, `.jpeg` or `.png` radiograph (max 25 MB) plus clinical inputs (age 1–120, sex, smoking status, non-negative pack-years).
- The app runs Hybrid-4 (threshold 0.37) and returns a screening result with a **Grad-CAM** lung activation overlay and non-diagnostic guidance.
- REST endpoint: `POST /api/predict` (multipart form).
- Pages: home, about, services, departments, screening (`/screening` or `/predict`), contact.

The final model is loaded from `models/final_official/hybrid_fusion_model.joblib`. CNN checkpoints (`*.pt`) are git-ignored, so train the CNN or obtain `best_cnn_model.pt` and place it where `configs/config_official.yaml` expects it (`models/checkpoints/official/`).

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Deep learning | PyTorch, torchvision, Pillow, pydicom (DICOM decoding), Grad-CAM |
| Classical ML | scikit-learn, XGBoost, Pandas, NumPy, joblib, PyYAML |
| Web | Flask, Bootstrap 5 |
| Hardware | NVIDIA RTX 4050 Laptop GPU (6 GB), batch size 32, FP32 embedding caching |

## Limitations and future scope

- Binary task only (COVID-19 vs NORMAL), and results are internal validation on the official POLCOVID split; there is no external, site-separated validation yet.
- Some hospitals contribute almost a single class in the test set, so per-hospital metrics are noisy.
- Future work: (1) 3-class triage (COVID-19 / non-COVID pneumonia / Normal); (2) lung-segmentation masks before feature extraction to test cross-hospital robustness; (3) multi-centre probability calibration and DICOM PACS streaming for prospective evaluation.

## Team

**Group 15, TY Division C** — guided by **Prof. Grishma Y. Bobhate**

| Name | Roll No. |
|---|---|
| Sanvi Nitin Ingle | 3 |
| Diksha Amol Jadhav | 11 |
| Shardul Santosh Jadhav | 12 |
| Anushka Nanasaheb Jagtap | 13 |

Full details are in [`docs/POLCOVID_Project_Report.docx`](docs/POLCOVID_Project_Report.docx).

## References

1. Prazuch et al. (2025). POLCOVID dataset. *Scientific Reports*.
2. DeGrave et al. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*.
3. Wang et al. (2020); Cohen et al. (2022). Transfer-learning CNNs for COVID-19 chest X-ray triage.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Do not commit raw datasets, model weights, secrets or large generated artifacts.
