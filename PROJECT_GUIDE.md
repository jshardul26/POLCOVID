# POLCOVID — Complete Project Guide

**Leakage-Free Multimodal Hybrid ML + ResNet-18 CNN Fusion and Explainable Web Triage for COVID-19 Chest X-Ray Screening**

This is the single, start-to-finish guide to the project: what problem it solves, how the data is handled, how every model works, how the code is organised, how to run it, what the results mean, and how the web app works. Read it top to bottom once, then use the table of contents as a reference.

> **Scope warning.** This is an academic research prototype for **COVID-19 vs NORMAL** chest X-ray screening. It is not a severity model, is not clinically validated, and must not be used to diagnose or treat anyone.

---

## Table of contents

1. [The project in one page](#1-the-project-in-one-page)
2. [The problem and why it is hard](#2-the-problem-and-why-it-is-hard)
3. [The dataset (POLCOVID)](#3-the-dataset-polcovid)
4. [Leakage: what went wrong and how it is prevented](#4-leakage-what-went-wrong-and-how-it-is-prevented)
5. [System architecture](#5-system-architecture)
6. [Stage-by-stage walkthrough](#6-stage-by-stage-walkthrough)
7. [The four hybrid fusion models in detail](#7-the-four-hybrid-fusion-models-in-detail)
8. [Results and how to read them](#8-results-and-how-to-read-them)
9. [The Medora PulmoCare web app](#9-the-medora-pulmocare-web-app)
10. [Repository map](#10-repository-map)
11. [Configuration reference](#11-configuration-reference)
12. [Installation](#12-installation)
13. [Running the project end to end](#13-running-the-project-end-to-end)
14. [Testing and verification](#14-testing-and-verification)
15. [Outputs: where everything is saved](#15-outputs-where-everything-is-saved)
16. [Troubleshooting](#16-troubleshooting)
17. [Design decisions and the reasoning behind them](#17-design-decisions-and-the-reasoning-behind-them)
18. [Limitations, ethics and future scope](#18-limitations-ethics-and-future-scope)
19. [Resource usage and cost](#19-resource-usage-and-cost)
20. [Glossary](#20-glossary)
21. [Likely questions and answers (for viva / demo)](#21-likely-questions-and-answers-for-viva--demo)
22. [Team and references](#22-team-and-references)

---

## 1. The project in one page

**What it does.** Given a chest X-ray (DICOM, JPG or PNG) and a few clinical fields (age, sex, smoking status, pack-years), it predicts whether the scan looks like **COVID-19** or **NORMAL**, and draws a **Grad-CAM heatmap** showing which lung regions drove the image model's score.

**How it does it.**

1. A **ResNet-18 CNN** looks at the X-ray and produces a probability and a 512-number image embedding.
2. **Seven classical ML models** look only at the 12 clinical features. The best four (by validation ROC-AUC) are kept.
3. A **fusion model** combines the CNN output with the clinical models' output. Four fusion designs are compared; **Hybrid-4 (feature-level fusion)** wins.
4. A **Flask web app** wraps Hybrid-4 and Grad-CAM in a screening interface.

**What makes it different from a typical COVID-X-ray project.**

- It fixes a subtle leakage bug: patient IDs in POLCOVID restart at 1 in every hospital, so the same ID can belong to different people. Patients are identified by `hospital_id + "_" + patient_id` instead.
- It uses the dataset's **official 300-image hold-out test set** and touches it only for the final evaluation.
- It does not blindly average image and metadata models. Naive averaging lets the weak metadata models (0.67–0.77 accuracy) drag down a strong CNN (0.91). Here the fusion is tuned with out-of-fold cross-validation and a validation-selected threshold.

**Headline result (official 300-image test set).**

| | Accuracy | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|
| CNN only | 0.9067 | 0.8400 | 0.9733 | 0.9000 | 0.9717 |
| **Hybrid-4 (t = 0.37)** | **0.9267** | **0.9000** | 0.9533 | **0.9247** | **0.9735** |

---

## 2. The problem and why it is hard

Chest X-ray screening can help triage respiratory patients when RT-PCR results are delayed. Published models often look better than they are, for two reasons the project targets directly.

**Problem 1 — hidden data leakage.**
- Patient IDs are only unique *within* a hospital. If you group by raw `patient_id`, two different people can be treated as one (or one person's scans can end up on both sides of a split), and metrics become inflated.
- Columns like `hospital_id`, `quality`, `subtype` and `patient_profile` can act as shortcuts. A model can learn "this hospital mostly sends COVID patients" instead of learning anything about lungs.
- Many projects invent their own test split. That makes results impossible to compare with the published benchmark.

**Problem 2 — naive multimodal fusion hurts.**
- Clinical metadata alone is weak here (ROC-AUC 0.79–0.83, accuracy 0.67–0.77).
- Concatenating or averaging a weak model with a strong CNN often lowers the final accuracy. The fusion has to be designed so the CNN stays in charge and the metadata only *helps on borderline cases*.

---

## 3. The dataset (POLCOVID)

POLCOVID (Prazuch et al., 2025, *Scientific Reports*) is an open-access, multi-centre chest X-ray collection from **15 Polish hospitals**, about **40.89 GB** of raw DICOM and JPEG images, with clinical metadata TSV files, U-Net lung masks, and an official train / hold-out-test split.

| Item | Value |
|---|---|
| Raw records | 3,662 |
| After cleaning (invalid / bad quality / duplicate filename removed) | **3,657** records, **3,657** unique hospital-scoped patients |
| Official hold-out test | **300** scans (150 COVID-19, 150 NORMAL) |
| Train | **2,851** scans |
| Validation | **506** scans |
| Classes | `COVID-19` → `class_id = 1`, `NORMAL` → `class_id = 0` |
| Image formats | 16/12-bit DICOM (`.dcm`), JPEG, PNG |

**Clinical metadata fields available to the model (12 features after encoding):**

| Raw field | Encoding | Resulting features |
|---|---|---|
| `sex` | missing → "Unknown", then one-hot | one column per category seen in train |
| `smoke` | missing → "Unknown", then one-hot | one column per category seen in train |
| `age` | z-score using **train** mean/std; missing filled with train mean | 1 |
| `smoke_packyears` | z-score using **train** mean/std; missing filled with train mean | 1 |
| `age_missing`, `sex_missing`, `smoke_missing`, `smoke_packyears_missing` | 0/1 flags | 4 |

(Total = 12 features: the sex and smoking one-hot columns, the 2 scaled numbers, and the 4 missing flags. The exact one-hot columns come from the categories found in the training split and are stored in the saved preprocessing state.)

**Where the data must live** (it is *not* in this repository, which only holds split CSVs):

```
data/polcovid/metadata/metadata_COVID.tsv
data/polcovid/metadata/metadata_NORMAL.tsv
data/polcovid/raw/            <- all images, any sub-folders; matched by lower-cased filename
```

---

## 4. Leakage: what went wrong and how it is prevented

| Risk | Where it came from | How the project prevents it | Where in the code |
|---|---|---|---|
| Patient ID collisions across hospitals | `patient_id` restarts per hospital | `unique_patient_id = hospital_id + "_" + patient_id` | `preprocess_polcovid.py`, `tabular_data.py` (`_attach_unique_patient_id`) |
| Same patient in two splits | Random image-level splitting | All splitting is **by patient**, stratified by `(hospital_id, class_id)`; the code asserts zero overlap | `_validate_patient_disjointness` in `tabular_data.py` |
| Shortcut columns | `hospital_id`, `quality`, `subtype`, `patient_profile`, `split`, `filename`, `class` … | Explicit `excluded_leakage_columns` list in the config | `configs/config_official.yaml` |
| Non-comparable test set | Home-made splits | The official 300-image hold-out is preserved exactly | `preprocess_polcovid.py` |
| Test-set tuning | Choosing thresholds / epochs on test data | Everything is chosen on train/validation only; test is evaluated once | `RUNBOOK.md` rules |
| Fitting preprocessing on all data | Scaling or imputing with global statistics | Means, stds and categories are fit **on train only** and re-applied to val/test | `fit_transform_metadata` |
| Overfit CNN outputs used to train fusion | CNN has seen the train images | Fusion models are trained on **validation** outputs (which the CNN never trained on), using 5-fold out-of-fold CV | `train_all_four_fusion_models` |
| Low-quality / duplicate records | Raw metadata | Records with `quality == "Bad"` or duplicate filenames are dropped (3,662 → 3,657) | `preprocess_polcovid.py` |

---

## 5. System architecture

### 5.1 End-to-end pipeline

```mermaid
flowchart TD
    A["Raw POLCOVID<br/>3,662 records, 15 hospitals"] --> B["Clean + build unique_patient_id<br/>3,657 records"]
    B --> C["Official hold-out TEST<br/>300 scans"]
    B --> D["Patient-level split, stratified by hospital and class"]
    D --> E["TRAIN 2,851"]
    D --> F["VALIDATION 506"]

    E --> G["Image branch: train ResNet-18 CNN<br/>30 epochs, best epoch kept"]
    G --> H["Frozen CNN: 512-d embedding + logit + probability"]
    E --> I["Tabular branch: fit 7 ML baselines<br/>on 12 clinical features"]
    F --> H
    F --> I
    I --> J["Select Top-4 ML models by validation ROC-AUC"]

    H --> K["4 hybrid fusion models<br/>tuned with 5-fold out-of-fold CV on validation"]
    J --> K
    K --> L["Best: Hybrid-4 Feature-Level Fusion<br/>threshold 0.37"]

    C --> M["Final one-time evaluation<br/>metrics, ROC, confusion matrices, per-hospital"]
    L --> M
    L --> N["Flask web app Medora PulmoCare<br/>+ Grad-CAM"]
```

### 5.2 What happens at inference time (one patient)

```mermaid
flowchart LR
    U["Upload X-ray + age, sex, smoking"] --> V["Validate file type and ranges"]
    V --> P["Preprocess: DICOM/JPG to 224x224 grayscale"]
    V --> T["Encode clinical features with saved train statistics"]
    P --> C["ResNet-18: probability, logit, 512-d embedding"]
    C --> G["Grad-CAM on layer4"]
    T --> M["Top-4 ML models: probabilities"]
    C --> F["Hybrid-4 fusion"]
    M --> F
    T --> F
    F --> R["Probability >= 0.37 ? COVID-19 : NORMAL"]
    G --> O["Result page: label, probability, heatmap, guidance"]
    R --> O
```

### 5.3 Why two stages?

Training a large end-to-end network on pixels *and* tabular data tends to overfit the tabular noise. Instead, the project **decouples** the two:

1. **Representation learning** (the CNN) is trained once and then **frozen**.
2. **Combination** (the fusion model) is a small, cheap model fit on top of cached CNN outputs. Experimenting with fusion designs therefore takes seconds, not hours, and cannot damage the CNN.

---

## 6. Stage-by-stage walkthrough

### Stage 0 — Dataset audit

`src/verification/audit_active_dataset.py` (plus `dataset_audit.py`, `dataset_verification.py`, `patient_overlap.py`, `inspect_split_keys.py`) checks the active splits: file existence, label sanity, and patient overlap between splits. Run it before every new experiment. The EDA code is in `src/eda/eda_polcovid.py` (a duplicate lives in `src/analysis/`) and writes summary CSVs to `reports/eda/`; notebooks `01_dataset_audit.ipynb` and `02_eda.ipynb` show the same analysis interactively.

### Stage 1 — Cleaning and splitting

`src/preprocessing/preprocess_polcovid.py` → `build_clean_splits(...)`:

1. Read `metadata_COVID.tsv` and `metadata_NORMAL.tsv` and concatenate them.
2. Normalise filenames (trim, backslash → slash) and class names; keep only `COVID-19` and `NORMAL`; set `class_id`.
3. Convert numeric columns, replace `NA`/empty strings with missing, title-case text fields.
4. Match each filename **case-insensitively** to a real file under `data/polcovid/raw/`.
5. Flag and drop duplicates, `quality == "Bad"`, and records without a matching image (3,662 → 3,657).
6. Build `unique_patient_id`.
7. Take all rows where `set == "hold-out test"` as `test.csv` (300 rows).
8. Split the remaining 3,357 patients 85 / 15 (`--val-fraction 0.15`, seed 42), stratified by `(hospital_id, class_id)`, into `train.csv` (2,851) and `validation.csv` (506).

Output: `data/polcovid/splits_official/{train,validation,test}.csv` (committed to the repo as small CSVs).

### Stage 2 — Image pipeline

`src/data_pipeline/image_preprocessing.py`:

- **DICOM** (`pydicom`): read pixels as float32, apply `RescaleSlope` / `RescaleIntercept` if present, and invert `MONOCHROME1` images so bones/lungs have the same polarity as other files.
- **JPG/PNG**: open with Pillow and convert to grayscale.
- **Normalise** each image to [0, 1] by its own min/max; **resize** to 224×224 (bilinear).

`src/data_pipeline/transforms.py` defines the torchvision transforms:

| Split | Transforms |
|---|---|
| Train | Resize 224 → random horizontal flip (p = 0.5) → random rotation ±10° → ToTensor → Normalize(mean 0.5, std 0.5) |
| Validation / Test | Resize 224 → ToTensor → Normalize(0.5, 0.5) |

`src/data_pipeline/dataset.py` contains `POLCOVIDDataset` (a PyTorch `Dataset`) and `create_dataloaders`.

### Stage 3A — The CNN (image branch)

Model (`src/models/cnn_model.py`, class `POLCOVIDCNN`): **ResNet-18 initialised with ImageNet weights**, with `conv1` replaced by a **1-channel** convolution so it accepts grayscale radiographs, with its weights initialised as the average of the pretrained RGB filters, and the final layer replaced by dropout (0.3) + a 2-class linear layer.

Training (`src/training/train_cnn.py`):

| Setting | Value |
|---|---|
| Loss | Cross-entropy with **class weights** computed from the train CSV |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Scheduler | ReduceLROnPlateau (monitor validation loss, factor 0.5, patience 3) |
| Epochs / batch size | 30 / 32 |
| Seed | 42 |
| Model selection | Best validation checkpoint → `best_cnn_model.pt` (best epoch 21: val loss 0.2169, val acc 0.9269) |

> Note: `src/models/cnn/cnn_model.py` contains a small custom 4-block CNN. It is **not** the final model; the ResNet-18 above is. The same applies to `train_image.py` (ResNet-50) and `train.py` / `train_experiment.py`, which are earlier or alternative experiments.

**What the CNN hands to the rest of the system** (`src/models/cnn/feature_extractor.py`):

- the **logit margin** (score for COVID-19 minus score for NORMAL),
- the **probability** of COVID-19 (softmax),
- the **512-dimensional embedding**: the input to the final linear layer, captured with a forward hook.

These are computed once per split and **cached** as NPZ files in `data/processed/cnn_cache_official/`, so fusion experiments never need the GPU again.

### Stage 3B — The 7 ML baselines (tabular branch)

`src/models/baselines/ml_baselines.py` builds the models from `configs/config_official.yaml`:

| Model | Key settings |
|---|---|
| Logistic Regression | C = 1.0, balanced class weights |
| Decision Tree | depth 5, min leaf 15, balanced |
| Random Forest | 300 trees, depth 8, min leaf 5, balanced |
| Gradient Boosting | 150 trees, lr 0.05, depth 3, subsample 0.8 |
| AdaBoost | 150 estimators, lr 0.1 |
| XGBoost | 200 trees, depth 3, lr 0.05, subsample 0.8, colsample 0.8, min child weight 3 |
| Metadata MLP | hidden layers (64, 32), alpha 0.01, early stopping |

They are fit on the **train** split only. Patient-level out-of-fold predictions (5 folds) are generated for the training data. Selection uses **validation ROC-AUC**; the Top-4 were Gradient Boosting (0.7318), XGBoost (0.7312), AdaBoost (0.7223) and Metadata MLP (0.7222).

On the **test** set these models score only 0.67–0.77 accuracy (ROC-AUC 0.79–0.83). That is expected: age, sex and smoking say little about whether a specific lung has COVID. Their value is as a weak, complementary signal inside the fusion.

### Stage 4 — Hybrid fusion

`src/models/fusion/hybrid_fusion.py` and `src/training/train_hybrid_fusion.py`. See [section 7](#7-the-four-hybrid-fusion-models-in-detail). In short, for each of the four designs the training script:

1. builds the inputs from **validation** data (CNN probability / logit / embedding, 12 metadata features, Top-4 ML probabilities);
2. evaluates several hyper-parameter candidates with **5-fold stratified, patient-grouped out-of-fold CV** (seed 42);
3. picks the best candidate by ROC-AUC;
4. picks a decision **threshold** by scanning 0.25 … 0.75 (step 0.01) for the best out-of-fold F1;
5. refits on the full validation set and saves everything to a `.joblib` bundle.

### Stage 5 — Evaluation

`src/evaluation/evaluate_hybrid_fusion.py` (and `metrics.py`) loads the saved models, scores the **official 300-image test set once**, and writes:

- accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC for every model;
- confusion matrices;
- a per-hospital subgroup table;
- the ROC and confusion-matrix figures.

### Stage 6 — Deployment

`app/` — see [section 9](#9-the-medora-pulmocare-web-app).

---

## 7. The four hybrid fusion models in detail

Notation: `p_cnn` = CNN probability, `z_cnn` = CNN logit margin, `e` = 512-d CNN embedding, `m` = the 12 metadata features, `p_ml` = probabilities from the Top-4 ML models.

### Hybrid-1 — Late Fusion Blend (`LateFusionCalibratedBlend`)
Two small logistic-regression calibrators are fit on the validation set, one on the CNN score and one on the Top-4 ML scores. Their outputs are then blended, heavily favouring the CNN:
`p = w · p_cnn_calibrated + (1 − w) · p_ml_calibrated` with **w = 0.95**.
Simplest design; the ML models can only nudge the CNN slightly. Best threshold 0.26.

### Hybrid-2 — Confidence-Gated Logit Fusion (`ConfidenceGatedLogitFusion`)
Works in logit space: `z = z_cnn + a · gate · z_ml`, where `gate = exp(−|z_cnn| / τ)` and `z_ml` is the standardised ML evidence. When the CNN is very confident (large `|z_cnn|`) the gate is near 0 and the ML models change almost nothing; when the CNN is unsure (`z_cnn` near 0) the gate is near 1 and the ML models can tip the decision. Settings from the report: a = 0.6, τ = 2.5. Best threshold 0.25.

### Hybrid-3 — Residual Stacking Meta-Learner (`ResidualStackingMetaLearner`)
A strongly regularised logistic regression (C = 0.05) is trained on the Top-4 ML logits to produce a "residual" score, which is standardised and then added to the CNN logit through the same confidence gate: `z = z_cnn + a · exp(−|z_cnn| / τ) · z_res`, with a = 0.75. The stacker therefore learns a *correction* to the CNN rather than replacing it. Best threshold 0.25. (`XGBResidualStackingMetaLearner` is an alternative candidate in the same file.)

### Hybrid-4 — Feature-Level (Privileged) Fusion (`PrivilegedFeatureLevelFusion`) — **the winner**

```mermaid
flowchart LR
    E["512-d CNN embedding"] --> N["L2 normalise"] --> P["PCA to 8 dims"]
    P --> CAT["concatenate"]
    M["12 metadata features"] --> CAT
    ML["Top-4 ML probabilities"] --> CAT
    CAT --> S["StandardScaler"] --> W["multiply by gamma = 0.1"]
    Z["CNN logit z_cnn (unscaled)"] --> LR
    W --> LR["Logistic Regression (C = 0.5)"]
    LR --> PR["probability; threshold 0.37"]
```

"Privileged" means the **CNN logit is fed in unscaled and un-shrunk**, while everything else (PCA embedding, metadata, ML scores) is standardised and multiplied by a small gate **g = 0.1**. The classifier therefore starts from "trust the CNN" and can only use the other signals as small adjustments, which is exactly what stops the weak features from dragging accuracy down. Candidates tried: PCA-8 with g = 0.05 and g = 0.10; g = 0.10 won. Final threshold **0.37**, chosen on out-of-fold validation F1, not on test data.

(`configs/config_official.yaml` also sets `pca_components: 16` for other feature-level candidates in the search.)

### Why lowering the threshold helps
At 0.50 the CNN misses 24 of 150 COVID cases. Moving the threshold down to 0.37 trades a few extra false alarms (FP 4 → 7) for many fewer misses (FN 24 → 15). For a *screening* tool, missing a positive is usually costlier than a false alarm, so recall matters.

---

## 8. Results and how to read them

All numbers are on the **official 300-image hold-out test set** (150 COVID-19, 150 NORMAL), evaluated once.

### 8.1 Full comparison

| Model (* = Top-4 on validation) | Acc | Prec | Recall | Spec | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7667 | 0.7857 | 0.7333 | 0.8000 | 0.7586 | 0.8100 | 0.8267 |
| Decision Tree | 0.7033 | 0.8144 | 0.5267 | 0.8800 | 0.6397 | 0.7862 | 0.8009 |
| Random Forest | 0.7267 | 0.8400 | 0.5600 | 0.8933 | 0.6720 | 0.7874 | 0.8100 |
| Gradient Boosting* | 0.6767 | 0.9206 | 0.3867 | 0.9667 | 0.5446 | 0.8035 | 0.8257 |
| AdaBoost* | 0.6733 | 0.9063 | 0.3867 | 0.9600 | 0.5421 | 0.8314 | 0.8264 |
| XGBoost* | 0.7333 | 0.8302 | 0.5867 | 0.8800 | 0.6875 | 0.8020 | 0.8252 |
| Metadata MLP* | 0.6933 | 0.9265 | 0.4200 | 0.9667 | 0.5780 | 0.8188 | 0.8333 |
| **CNN (ResNet-18, image only)** | 0.9067 | 0.9692 | 0.8400 | 0.9733 | 0.9000 | 0.9717 | 0.9724 |
| Hybrid-1 Late Blend (t = 0.50) | 0.9100 | 0.9695 | 0.8467 | 0.9733 | 0.9039 | 0.9721 | 0.9725 |
| Hybrid-1 Late Blend (t = 0.26) | 0.9233 | 0.9379 | 0.9067 | 0.9400 | 0.9220 | 0.9721 | 0.9725 |
| Hybrid-2 Gated Logit (t = 0.50) | 0.9100 | 0.9695 | 0.8467 | 0.9733 | 0.9039 | 0.9720 | 0.9726 |
| Hybrid-2 Gated Logit (t = 0.25) | 0.9233 | 0.9568 | 0.8867 | 0.9600 | 0.9204 | 0.9720 | 0.9726 |
| Hybrid-3 Stacking (t = 0.50) | 0.9100 | 0.9695 | 0.8467 | 0.9733 | 0.9039 | 0.9720 | 0.9726 |
| Hybrid-3 Stacking (t = 0.25) | 0.9200 | 0.9565 | 0.8800 | 0.9600 | 0.9167 | 0.9720 | 0.9726 |
| Hybrid-4 Feature-Level (t = 0.50) | 0.9100 | 0.9624 | 0.8533 | 0.9667 | 0.9046 | 0.9735 | 0.9737 |
| **Hybrid-4 Feature-Level (t = 0.37) [BEST]** | **0.9267** | 0.9507 | **0.9000** | 0.9533 | **0.9247** | **0.9735** | **0.9737** |

### 8.2 Key takeaways

1. **Metadata alone is weak but not useless.** 0.79–0.83 ROC-AUC; accuracy 0.67–0.77, with very low recall (the models are cautious and miss many COVID cases).
2. **The CNN is the workhorse.** 0.9067 accuracy, 0.9717 ROC-AUC.
3. **Fusion helps even without tuning.** At the default 0.50 threshold all four hybrids match or beat the CNN on accuracy (0.9100 vs 0.9067), recall and ROC-AUC.
4. **Threshold tuning adds the rest.** Hybrid-4 at t = 0.37: accuracy +2.00 points, recall +6.00 points, F1 +0.0247 over the CNN.
5. **Confusion matrices.** CNN: TN 146, FP 4, FN 24, TP 126. Hybrid-4: TN 143, FP 7, FN 15, TP 135.

### 8.3 Per-hospital check (representative centres with both classes)

| Hospital | Test samples (COVID / NORMAL) | CNN acc | Hybrid-4 acc | CNN AUC | Hybrid-4 AUC |
|---|---|---|---|---|---|
| 1 | 69 (1 / 68) | 0.9710 | 0.9710 | 0.8529 | 0.8676 |
| 2 | 62 (49 / 13) | 0.7742 | 0.7903 | 0.8148 | 0.8226 |
| 6 | 11 (4 / 7) | 0.7273 | 0.7273 | 0.5357 | 0.5714 |
| 4 | 45 (1 / 44) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 11 | 5 (3 / 2) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 14 | 22 (21 / 1) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 15 | 18 (4 / 14) | 0.8333 | 0.8333 | 0.9821 | 0.9821 |

**Reading this honestly:** accuracy varies a lot between hospitals (Hospital 2 and 6 are clearly weaker), several hospitals contribute almost one class, and some have very few scans, so per-hospital numbers are noisy. This is why the project reports the audit instead of hiding it, and why external validation is listed as future work.

Figures: `reports/figures_official/hybrid_model_comparison_roc.png` and `reports/figures_official/hybrid_confusion_matrices.png`. Raw tables: `reports/evaluation_official/*.csv`.

---

## 9. The Medora PulmoCare web app

### 9.1 Files

| File | Role |
|---|---|
| `app/app.py` | Flask routes, input validation, temporary-file handling |
| `app/components/inference_service.py` | Loads models once (cached), runs CNN + Grad-CAM + ML + fusion, builds the JSON response |
| `app/templates/*.html` | Pages: home, about, services, departments, screening (`predict.html` + `partials/workbench.html`), contact, 404 |
| `app/static/` | Bootstrap theme, `pulmofusion.css`, `pulmofusion.js` (screening UI logic), images |

### 9.2 Routes

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Home page |
| `/about`, `/services`, `/departments`, `/contact` | GET | Information pages |
| `/screening` and `/predict` | GET | The screening form |
| `/api/predict` | POST | Run a screening and return JSON |
| `/api/contact` | POST | Dummy contact acknowledgement |

### 9.3 `/api/predict` contract

Send `multipart/form-data` with:

| Field | Required | Notes |
|---|---|---|
| `cxr_file` | one of `cxr_file` or `sample_id` | `.dcm`, `.jpg`, `.jpeg`, `.png` (report: up to 25 MB) |
| `sample_id` | one of the two | Name of a built-in official test sample |
| `age` | no | 1–120, otherwise HTTP 400 |
| `sex` | no | default `Unknown` |
| `smoke` | no | default `Unknown` |
| `smoke_packyears` | no | ≥ 0, otherwise HTTP 400 |

The server sets the four `*_missing` flags itself from whichever fields were left blank.

Response (JSON) includes: `selected_fusion` (label, probability, threshold), `all_fusions` (results from all four hybrids), `cnn_probability` and `cnn_predicted_label`, `ml_breakdown` (probability from each ML baseline, and which were used in fusion), `preview_image` and `gradcam_image` (base64 PNGs).

Errors return JSON `{"error": "..."}` with 400 (bad input) or 500 (unexpected failure). The page shows only patient-friendly guidance, not the academic internals.

### 9.4 What happens on a request

1. Validate fields and file extension (`secure_filename` is used).
2. Save the upload to a temporary file; **always delete it in a `finally` block**.
3. Load the image: DICOM or standard image → 224×224 grayscale tensor.
4. Forward + backward pass through the CNN to get the logit, probability, 512-d embedding **and** the Grad-CAM map from `backbone.layer4[-1]` for the COVID-19 class.
5. Encode the clinical inputs with the saved **training** statistics (`transform_metadata_with_state`).
6. Run the Top-4 ML models to get their probabilities.
7. Run every saved fusion bundle; the "selected" one (Hybrid-4 by default) supplies the headline answer using its own saved threshold.
8. Blend the heatmap (JET colormap, 42% opacity) over the X-ray and return everything.

### 9.5 Grad-CAM in one paragraph
Grad-CAM asks "which spatial positions in the last convolutional block made the COVID-19 score go up?" The code hooks `layer4`, backpropagates the COVID-19 logit, averages the gradients per channel to get channel weights, takes the ReLU of the weighted sum of activations, normalises to [0, 1], resizes to 224×224 and overlays it. Warm colours = regions that pushed the CNN toward COVID-19. It explains the **image model**, not the full hybrid.

### 9.6 Run it

```bash
python -m app.app            # serves on http://127.0.0.1:5000 ; set PORT=8000 to change
```

The final fusion bundle is loaded from `models/final_official/`. The app also needs `best_cnn_model.pt` and the trained baseline models from `models/checkpoints/official/`; these are git-ignored, so you must generate them (section 13) or copy them in.

---

## 10. Repository map

```
POLCOVID/
├── README.md                    Short project overview
├── PROJECT_GUIDE.md             This file
├── RUNBOOK.md                   Research protocol (no test-set tuning, etc.)
├── CONTRIBUTING.md              Contribution rules
├── .env.example                 Local settings template
├── requirements.txt             (currently empty - see section 12)
├── configs/
│   ├── config_official.yaml     MAIN config: paths, features, baselines, fusion
│   ├── config.yaml / data.yaml / model.yaml / experiment.yaml   earlier configs
├── data/
│   ├── polcovid/splits_official/   train.csv, validation.csv, test.csv (final)
│   ├── polcovid/splits/            earlier splits
│   └── splits/                     earliest splits
├── src/
│   ├── preprocessing/           build_polcovid_manifest.py, create_splits.py, preprocess_polcovid.py (FINAL)
│   ├── data_pipeline/           image_preprocessing.py, transforms.py, dataset.py, tabular_data.py
│   ├── models/
│   │   ├── cnn_model.py             POLCOVIDCNN (ResNet-18)  <- the real CNN
│   │   ├── multimodal_model.py      end-to-end image+metadata NN (benchmark)
│   │   ├── cnn/                     feature_extractor.py (+ a small custom CNN, not used)
│   │   ├── baselines/               ml_baselines.py
│   │   └── fusion/                  hybrid_fusion.py
│   ├── training/                train_cnn.py, train_hybrid_fusion.py, train_baselines.py,
│   │                            tune_baselines.py, train_experiment.py, train.py, train_image.py
│   ├── evaluation/              evaluate_hybrid_fusion.py, evaluate_cnn.py, evaluate_multimodal.py,
│   │                            evaluate_experiment.py, metrics.py
│   ├── inference/               predict_hybrid.py (command-line prediction)
│   ├── verification/            dataset audits and patient-overlap checks
│   ├── eda/ , analysis/         exploratory data analysis
│   └── utils/config.py          YAML loading, paths, seed, device, logging helpers
├── app/                         Flask web app (see section 9)
├── models/
│   ├── final_official/          hybrid_fusion_model.joblib + training_config_snapshot.json  (FINAL)
│   └── final/                   earlier version
├── notebooks/                   01 audit, 02 EDA, 03 baselines, 04 CNN, 05 metadata, 06 fusion, 07 explainability
├── reports/                     eda/, evaluation/, evaluation_official/ (FINAL), figures_official/ (FINAL), ...
├── tests/test_hybrid_pipeline.py
├── docs/                        Project report and student log book (.docx)
└── demo_samples/                Sample images for the demo
```

**Final vs earlier.** Anything with `official` in its name is the final, leakage-free, official-split work. The un-prefixed folders (`data/splits`, `models/final`, `reports/evaluation`) are earlier iterations on a non-official split (586-image test) and are kept for history.

---

## 11. Configuration reference

Everything important lives in `configs/config_official.yaml`.

| Section | Keys | Meaning |
|---|---|---|
| `project` | `name`, `seed: 42` | Global random seed |
| `paths` | `train_csv`, `validation_csv`, `test_csv` | The three official split CSVs |
| | `cnn_checkpoint` | `models/checkpoints/official/best_cnn_model.pt` |
| | `baseline_checkpoint_dir`, `fusion_checkpoint_dir`, `fusion_checkpoint` | Where trained ML and fusion models are saved |
| | `final_model_dir` | `models/final_official` (the committed final bundle) |
| | `cnn_cache_dir` | `data/processed/cnn_cache_official` (cached embeddings) |
| | `evaluation_dir`, `figures_dir` | Output tables and plots |
| `hardware` | `device: auto`, `batch_size: 32`, `num_workers: 4`, `use_amp: false`, `max_vram_gb: 6.0` | Tuned for a 6 GB laptop GPU |
| `data` | `target_column: class_id`, `categorical_columns`, `numerical_columns`, `missing_columns`, `excluded_leakage_columns` | The feature definition and the leakage block-list |
| `baselines` | `cv_folds: 5`, per-model hyper-parameters | The 7 ML models |
| `fusion` | `top_k_baselines: 4`, `cv_folds: 5`, `pca_components: 16`, `selection_metric: roc_auc`, `threshold_grid_min/max/step: 0.25 / 0.75 / 0.01` | Fusion search settings |

`.env.example` holds optional local settings (`DATA_DIR`, `RAW_DATA_DIR`, `MODEL_DIR`, `ENVIRONMENT`, `LOG_LEVEL`). Copy it to `.env`; never commit `.env`.

To run an experiment with different settings, copy the YAML, edit it, and pass `--config path/to/your.yaml` to the training and evaluation scripts.

---

## 12. Installation

**Requirements:** Python 3.12; about 45 GB disk for the full dataset; a CUDA GPU is recommended for training the CNN (development used an NVIDIA RTX 4050 Laptop GPU, 6 GB), but inference and the fusion stage run fine on CPU.

```bash
git clone https://github.com/jshardul26/POLCOVID.git
cd POLCOVID

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 1) PyTorch first - pick the right build for your machine: https://pytorch.org/get-started/locally/
pip install torch torchvision

# 2) Everything else
pip install scikit-learn==1.5.0 xgboost pandas numpy joblib pyyaml pillow pydicom opencv-python flask pytest

cp .env.example .env                 # Windows: copy .env.example .env
```

`requirements.txt` is empty in the repository. Versions used in development (from the report): Python 3.12.10, PyTorch 2.14.0+cu126, scikit-learn 1.5.0, XGBoost 3.2.0, Pandas 2.2.2, NumPy 2.5.3, Flask 2.1.2.

**Windows + Python 3.12 caveat:** import `torch` **before** `scipy` / `scikit-learn`, otherwise you can hit a `c10.dll` load error. The project's scripts already do this.

**Get the data:** download POLCOVID and arrange it as shown in [section 3](#3-the-dataset-polcovid).

---

## 13. Running the project end to end

Run everything from the repository root.

### Step 0 — Audit (optional but recommended)
```bash
python src/verification/audit_active_dataset.py
```

### Step 1 — Build the leakage-free splits
```bash
python src/preprocessing/preprocess_polcovid.py
# options: --output-dir <dir>  --val-fraction 0.15  --seed 42
```
Creates `data/polcovid/splits_official/{train,validation,test}.csv`. (These already exist in the repo; re-running reproduces them from the raw metadata.)

### Step 2 — Train the CNN (about 65 minutes on an RTX 4050)
```bash
python src/training/train_cnn.py --splits-dir data/polcovid/splits_official \
       --checkpoint-path models/checkpoints/official/best_cnn_model.pt
```
Saves the best-validation checkpoint (about 128 MB).

### Step 3 — Train the ML baselines and the four fusion models (seconds, after features are cached)
```bash
python src/training/train_hybrid_fusion.py --config configs/config_official.yaml
# options: --force-recompute-cnn   re-extract CNN features instead of using the cache
#          --skip-eval             skip the final test evaluation
```
This script: loads the splits → extracts/caches CNN features → trains the 7 baselines → selects the Top-4 → trains and tunes the 4 fusion models → saves checkpoints to `models/checkpoints/official/` and the final bundle to `models/final_official/` → (unless skipped) evaluates on test.

### Step 4 — Evaluate on the official test set
```bash
python src/evaluation/evaluate_hybrid_fusion.py --config configs/config_official.yaml
# option: --force-recompute-cnn
```
Writes tables to `reports/evaluation_official/` and plots to `reports/figures_official/`.

### Step 5 — Optional extras
```bash
python src/training/train_baselines.py              # stand-alone baseline benchmark table
python src/training/tune_baselines.py               # hyper-parameter tuning study for baselines
python src/evaluation/evaluate_cnn.py               # CNN-only evaluation and plots
python src/evaluation/evaluate_multimodal.py        # end-to-end multimodal NN evaluation
```

### Step 6 — Predict one image from the command line
```bash
python src/inference/predict_hybrid.py \
    --image path/to/xray.dcm \
    --age 54 --sex Male --smoke No --smoke-packyears 0 \
    --fusion-model feature_level_fusion \
    --config configs/config_official.yaml
# --fusion-model choices: best | late_fusion_blend | gated_logit_fusion |
#                         stacking_meta_fusion | feature_level_fusion
```

### Step 7 — Launch the web app
```bash
python -m app.app
# open http://127.0.0.1:5000/screening
```

### Just want to see the app without retraining?
You still need `best_cnn_model.pt` and the baseline checkpoints (git-ignored because of size and the `*.pt` rule). Copy them into `models/checkpoints/official/` if a teammate has them; otherwise run Steps 1–3.

### Quick command cheat-sheet

| Goal | Command |
|---|---|
| Rebuild splits | `python src/preprocessing/preprocess_polcovid.py` |
| Train CNN | `python src/training/train_cnn.py --splits-dir data/polcovid/splits_official` |
| Train ML + fusion | `python src/training/train_hybrid_fusion.py --config configs/config_official.yaml` |
| Evaluate | `python src/evaluation/evaluate_hybrid_fusion.py --config configs/config_official.yaml` |
| One prediction | `python src/inference/predict_hybrid.py --image X --age 54 --sex Male --smoke No` |
| Web app | `python -m app.app` |
| Tests | `pytest tests/test_hybrid_pipeline.py` |

---

## 14. Testing and verification

`tests/test_hybrid_pipeline.py` contains two checks:

1. **`test_leakage_free_splits_and_patient_disjointness`** — loads the three splits and asserts there are exactly 12 metadata features in each, that none of the `excluded_leakage_columns` appear among them, and that `patient_id` and `unique_patient_id` sets are disjoint across train, validation and test.
2. **`test_four_fusion_models_dry_run_on_cached_features`** — runs all four fusion models on cached CNN features and asserts each returns one probability per test row, all within [0, 1], and that the Top-K selection returned the configured number of ML models.

```bash
pytest tests/test_hybrid_pipeline.py
# or: python tests/test_hybrid_pipeline.py     (prints ALL 4-FUSION VERIFICATION TESTS PASSED.)
```

The project report also records these manual/system checks as passed: zero shared patients across splits; leakage columns excluded; upload-extension and range validation (HTTP 400); temp-file cleanup; consistent handling of `.dcm` and `.jpg/.png` (6 official demo scans scored 94.6%–99.9%); Grad-CAM generated on all six; non-diagnostic disclaimer present in the UI.

> The fusion test needs the CNN feature cache and checkpoints, so run Steps 2–3 first.
>
> **Which config?** When no `--config` is given, scripts and tests fall back to `configs/config.yaml`, which points at the *earlier, non-official* splits and `models/checkpoints/` (no `official/` sub-folder). The final results use `configs/config_official.yaml`. Always pass `--config configs/config_official.yaml` for the final pipeline (including `predict_hybrid.py`); the tests as written read the default config, so they exercise the earlier split unless you change `DEFAULT_CONFIG_PATH` in `src/utils/config.py`.

---

## 15. Outputs: where everything is saved

| Artifact | Location |
|---|---|
| Split CSVs | `data/polcovid/splits_official/` |
| Cached CNN embeddings / logits | `data/processed/cnn_cache_official/` (git-ignored) |
| CNN checkpoint | `models/checkpoints/official/best_cnn_model.pt` (git-ignored) |
| Baseline model checkpoints | `models/checkpoints/official/baselines/` (git-ignored) |
| Fusion checkpoints | `models/checkpoints/official/fusion/` (git-ignored) |
| Final deployable fusion bundle | `models/final_official/hybrid_fusion_model.joblib` (committed) + `training_config_snapshot.json` |
| Metrics tables | `reports/evaluation_official/` — `hybrid_model_comparison.csv`, `fusion_validation_cv_comparison.csv`, `per_hospital_subgroup_metrics.csv`, `hybrid_fusion_test_predictions.csv`, `all_confusion_matrices.json` |
| Figures | `reports/figures_official/` |
| EDA tables | `reports/eda/` |

---

## 16. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `OSError … c10.dll` / DLL load failed (Windows) | `scipy`/`sklearn` imported before `torch` | Import `torch` first; run the provided scripts rather than ad-hoc code |
| `FileNotFoundError … best_cnn_model.pt` | CNN checkpoint is git-ignored | Run Step 2 or copy the file to `models/checkpoints/official/` |
| `No module named cv2` | OpenCV not installed | `pip install opencv-python` |
| `No module named pydicom` | Missing DICOM reader | `pip install pydicom` |
| Preprocessing says 0 / few images matched | Images not under `data/polcovid/raw/` or metadata not under `data/polcovid/metadata/` | Check the layout in section 3 (matching is by lower-cased filename) |
| CUDA out of memory | Batch too large for the GPU | Lower `hardware.batch_size` (and `num_workers`) in the YAML |
| CNN features recomputed every run | Cache missing | Normal for the first run; otherwise check `cnn_cache_dir` and don't pass `--force-recompute-cnn` |
| Web app: "Unsupported file format" | Extension not `.dcm/.jpg/.jpeg/.png` | Convert the file |
| Web app: age / pack-years error | Age outside 1–120 or negative pack-years | Correct the input |
| Port already in use | Another process on 5000 | `PORT=8000 python -m app.app` |
| Results differ slightly from the report | Different library versions, hardware or seed handling | Use the versions listed in section 12 and seed 42 |

---

## 17. Design decisions and the reasoning behind them

| Decision | Why |
|---|---|
| Composite `(hospital_id, patient_id)` key | Raw IDs collide across hospitals; without this, patient-level splitting is silently wrong |
| Use the official 300-image test set | Makes results comparable to the published benchmark and avoids cherry-picked splits |
| Drop `hospital_id`, `quality`, `subtype`, `patient_profile` | They are shortcuts (site / label proxies), not clinical evidence |
| Freeze the CNN, then fuse | Fusion experiments become fast and can never corrupt the image model |
| Cache FP32 embeddings | Avoids repeated GPU passes across 7 baselines × 4 fusion CV sweeps; fits a 6 GB GPU and cuts hours to seconds |
| Train fusion on validation, not train | The CNN has already seen the training images, so its train-set outputs are over-confident; validation outputs are honest |
| Out-of-fold CV for fusion tuning | Prevents the meta-model from being tuned on the same rows it is scored on |
| Top-4 ML models only | Fewer, better-performing weak learners; the rest add noise |
| Gate the metadata (g = 0.1; confidence gating; residual stacking) | Keeps the strong CNN dominant and uses metadata only as a gentle correction |
| Threshold chosen on validation OOF F1 | Gives higher recall without ever looking at test data |
| Class-weighted loss for the CNN | Compensates for class imbalance in the training split |
| Grad-CAM on `layer4` | Last convolutional block: best balance of semantic meaning and spatial resolution |
| Delete uploads in `finally` | Patient images never persist on the server |

---

## 18. Limitations, ethics and future scope

### Limitations
- **Internal validation only.** There is no external, site-separated validation yet; the official split still shares hospitals between train and test.
- **Per-hospital variance.** Hospitals 2 and 6 perform noticeably worse; several hospitals have a single class or very few test scans, so subgroup figures are noisy.
- **Binary task.** COVID-19 vs NORMAL only; no non-COVID pneumonia class, no severity.
- **Weak metadata.** Age, sex and smoking add only a small gain (+2 accuracy points, mostly via recall).
- **Grad-CAM** explains the CNN, not the whole hybrid, and heatmaps are a visual aid, not proof of correct reasoning.
- **Reproducibility.** `requirements.txt` is empty and the large checkpoints are not in the repository.

### Ethics and safety (from the project report)
- Data is pre-anonymised (filenames like `Anonymous_hospital_patient_class`); no names or record numbers are stored.
- Secondary analysis of an open-access, ethically approved multi-centre dataset, used for non-commercial academic research with attribution.
- Uploaded files are deleted immediately after prediction; inputs are validated and filenames sanitised.
- The UI states that the tool is **screening support, not diagnosis**.
- Open-source, permissively licensed libraries only (PyTorch, torchvision, scikit-learn, XGBoost, Flask, pydicom).

### SDG alignment
Primary: **SDG 3 — Good Health and Well-being**. Secondary: SDG 9 (innovation and infrastructure), SDG 10 (reduced inequalities), SDG 12 (responsible consumption) and SDG 16 (accountable institutions).

### Future scope
1. Extend to **3-class triage**: COVID-19 / non-COVID pneumonia / Normal.
2. Add **lung-segmentation masks** before feature extraction to test cross-hospital invariance.
3. **Multi-centre probability calibration** and **DICOM PACS streaming** for prospective clinical evaluation.
4. Fill `requirements.txt`, add a Dockerfile, and publish checkpoints (for example as release assets) so the app runs out of the box.

---

## 19. Resource usage and cost

| Item | Value (from the report) |
|---|---|
| Hardware | NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM (about 4.5–5 GB free during runs) |
| CNN training time | ~65 min (30 epochs, 1.5–2.2 min/epoch) |
| 7 ML baselines | ~0.67 s combined |
| Hybrid-4 fit | ~0.021 s |
| CNN feature extraction, 300 test scans | ~34.9 s; fusion overhead ~0.018 s; < 0.12 s per image end to end |
| Energy for full training | ~0.12 kWh |
| Model sizes | `best_cnn_model.pt` 128 MB; Hybrid-4 `.joblib` ~22 KB; Top-4 ML models ~630 KB |
| Storage | Raw dataset 40.89 GB; checkpoints and artifacts ~135 MB |
| Software cost | Rs. 0 (open-source stack, no cloud GPU); only printing/binding ≈ Rs. 120 |

---

## 20. Glossary

| Term | Meaning |
|---|---|
| **CXR** | Chest X-ray (radiograph) |
| **DICOM (.dcm)** | Medical imaging file format with pixel data and header tags |
| **ResNet-18** | An 18-layer residual convolutional network; here pretrained on ImageNet and adapted to 1-channel input |
| **Embedding** | A fixed-length numeric summary of an image (here 512 numbers) taken from the CNN's penultimate layer |
| **Logit** | Raw model score before the sigmoid/softmax turns it into a probability |
| **Data leakage** | Information from the test set (or shortcuts) accidentally helping the model, making results look better than they are |
| **Hold-out test set** | Data set aside and used only once, for the final score |
| **Out-of-fold (OOF) CV** | Cross-validation where each row is predicted by a model that never saw it |
| **Late fusion** | Combine the final probabilities of separate models |
| **Feature-level fusion** | Combine intermediate features of the models in one final classifier |
| **Stacking** | Train a small model whose inputs are other models' outputs |
| **PCA** | Principal component analysis; reduces 512 numbers to a few |
| **ROC-AUC / PR-AUC** | Threshold-free quality of ranking COVID above NORMAL (1.0 = perfect) |
| **Recall (sensitivity)** | Of the real COVID cases, how many were caught |
| **Specificity** | Of the real NORMAL cases, how many were correctly cleared |
| **Precision** | Of the cases called COVID, how many really were |
| **F1** | Balance of precision and recall |
| **Grad-CAM** | Gradient-based heatmap showing the image regions that drove a CNN prediction |
| **Threshold** | Probability cut-off for calling a scan COVID-19 (0.37 here, instead of 0.50) |

---

## 21. Likely questions and answers (for viva / demo)

**Q1. What is new in your project compared with other COVID X-ray classifiers?**
We fixed hospital-scoped patient-ID leakage, used the official hold-out test set, benchmarked seven ML models plus a CNN, and designed four fusion models so that weak metadata helps instead of hurts. Everything is validated with out-of-fold CV and deployed with Grad-CAM.

**Q2. Why not just feed the metadata into the CNN?**
Concatenating tabular features into an end-to-end network overfits the tabular noise. Our earlier multimodal baseline did that and was evaluated on a non-official split. Decoupling the stages is cheaper, safer and easier to tune.

**Q3. Why are the fusion models trained on the validation set?**
The CNN has seen the training images, so its outputs there are over-confident. Validation outputs behave like real unseen data, so the fusion learns realistic trust levels. Out-of-fold CV prevents tuning on the same rows we score.

**Q4. Why threshold 0.37 and not 0.50?**
It was chosen by scanning thresholds for the best out-of-fold F1 on validation. For screening, missing a COVID case costs more than a false alarm, and 0.37 raises recall from 84% to 90% while keeping specificity at 95.3%.

**Q5. How do you know it is not just memorising the hospital?**
`hospital_id`, `quality`, `subtype` and `patient_profile` are excluded, splits are by patient, and we report a per-hospital audit. The audit also shows where it is weak (Hospitals 2 and 6), and external validation is listed as future work.

**Q6. Is the improvement over the CNN significant?**
It is +2 accuracy points and +6 recall points on 300 images. That is consistent and clinically relevant for recall, but the test set is small and we did not report confidence intervals, so we describe it as a measured improvement on this benchmark, not a proven universal one.

**Q7. What does the Grad-CAM heatmap prove?**
Only which regions influenced the CNN's COVID-19 score. It helps a clinician sanity-check that the model looked at the lungs; it does not prove the prediction is correct.

**Q8. Can it be used in a hospital?**
Not as-is. It needs external, prospective validation, calibration per site, and regulatory approval. The app states it is a screening aid, not a diagnosis.

**Q9. Why does the CNN use 1-channel input?**
X-rays are grayscale; replacing the 3-channel first layer with a 1-channel one avoids tripling the data and keeps the pretrained weights useful.

**Q10. How long does it take to reproduce?**
About an hour to train the CNN on a 6 GB GPU; everything after that (baselines, four fusion models, evaluation) takes seconds because CNN outputs are cached.

---

## 22. Team and references

**Group 15, TY Division C — Department of CSE (AI & ML), Vishwakarma Institute of Technology (BRACT's), Pune. Academic year 2026–27.**
Guide: **Prof. Grishma Y. Bobhate**

| Name | Roll no. |
|---|---|
| Sanvi Nitin Ingle | 3 |
| Diksha Amol Jadhav | 11 |
| Shardul Santosh Jadhav | 12 |
| Anushka Nanasaheb Jagtap | 13 |

**References**

1. W. Prazuch et al., "POLCOVID: A multi-center chest X-ray dataset and benchmark for COVID-19 screening with clinical metadata and lung segmentation," *Scientific Reports*, 2025.
2. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
3. A. J. DeGrave, J. D. Janizek, S.-I. Lee, "AI for radiographic COVID-19 detection selects shortcuts over signal," *Nature Machine Intelligence*, 3(7):610–619, 2021.
4. T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *KDD*, 2016.
5. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *ICCV*, 2017.
6. L. Wang, Z. Q. Lin, A. Wong, "COVID-Net: a tailored deep convolutional neural network design for detection of COVID-19 cases from chest X-ray images," *Scientific Reports*, vol. 10, 2020.

Further reading inside the repo: `RUNBOOK.md` (experiment rules), `docs/POLCOVID_Project_Report.docx` (full academic report), `docs/POLCOVID_Student_Project_Log_Book.docx`.
