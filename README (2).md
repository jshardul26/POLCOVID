# COVID-19 Multimodal Deep Learning Project — Final Master README

## 0. Document Purpose

This is the **single master blueprint** for the complete healthcare Deep Learning research project.

It combines:

- the original research objective;
- the research-paper requirements;
- the multimodal architecture;
- the controlled model experiments;
- the dataset strategy;
- the implementation roadmap;
- the repository structure;
- the technology stack;
- evaluation and explainability requirements;
- research risks and decision gates;
- the final paper structure.

This file should be treated as the main project reference. Implementation decisions, experiment results, dataset changes, and phase completion should be recorded here or in the linked project logs.

---

# 1. Project Identity

## Working Project Title

**Multimodal Deep Learning for COVID-19 Severity Prediction Using Chest X-Ray Images and Clinical Metadata**

## Research-Paper Working Title

**Evaluating the Contribution and Robustness of Multimodal Deep Learning for COVID-19 Severity Prediction Using Chest X-Ray and Clinical Metadata**

## Project Type

Healthcare / Medical Imaging / Deep Learning / Multimodal Machine Learning / Experimental Research

## Team

- 4 students
- 3rd-year AI/ML
- Primary development hardware: NVIDIA RTX 4050 laptop GPU

## Important Scope Rule

This is an **academic research prototype**, not a clinically validated diagnostic or treatment system.

Model outputs must be described as predictions/probabilities rather than medical diagnoses.

---

# 2. Core Research Problem

The central research problem is not simply:

> "Can a CNN classify COVID-19 from a chest X-ray?"

The actual research problem is:

> **How effectively can a Deep Learning model predict COVID-19 severity using chest X-ray images and clinical metadata, and how much additional predictive information does multimodal fusion provide compared with image-only and metadata-only models?**

A secondary research problem is:

> **Does the observed benefit of multimodal fusion remain consistent when evaluated on data from a different source or distribution?**

The project therefore treats multimodal fusion as an **experimental question**.

We must not assume that adding metadata or images will automatically improve performance.

---

# 3. Main Research Question

> **Does integrating chest X-ray representations with clinical metadata improve COVID-19 severity prediction compared with image-only and metadata-only models, and is the observed benefit robust across heterogeneous data sources?**

---

# 4. Research Hypotheses

## H1 — Modality Contribution

The predictive performance of the multimodal model will differ from image-only and metadata-only models.

## H2 — Complementary Information

If the image modality contains useful information beyond clinical metadata, adding the CXR representation should produce measurable improvement on one or more evaluation metrics.

## H3 — Dataset Robustness

The magnitude of the multimodal benefit may change when the model is evaluated on an external dataset because healthcare datasets can differ in:

- population;
- acquisition process;
- labeling;
- clinical variables;
- feature distributions;
- image characteristics.

These are hypotheses to test. The result must not be predetermined.

---

# 5. Why the Research Is Important

A chest X-ray contains visual information about pulmonary abnormalities.

Clinical metadata can contain information such as:

- age;
- sex;
- oxygen saturation;
- temperature;
- symptoms;
- laboratory measurements;
- other available patient characteristics.

An image-only model may miss patient context.

A metadata-only model may miss information visible in the radiograph.

The project therefore evaluates:

```text
Image only
     ↓
CNN
     ↓
Prediction

Metadata only
     ↓
ML / MLP
     ↓
Prediction

Image + Metadata
     ↓
CNN + MLP + Fusion
     ↓
Prediction
```

The key research question is whether the combined representation contains useful information beyond either modality individually.

---

# 6. What Is and Is Not Novel

## Do NOT claim

The project must not claim that:

> "Combining chest X-rays and clinical metadata is a new idea."

Multimodal COVID research already exists.

A particularly relevant prior study is:

**Olar et al., 2023, Scientific Reports — "Automated prediction of COVID-19 severity upon admission by chest X-ray images and clinical metadata aiming at accuracy and explainability."**

That work is important because it demonstrates that CXR + clinical metadata and ablation/explainability analysis have already been studied.

## Our research contribution

The project should instead focus on a controlled experimental analysis of:

- image-only information;
- metadata-only information;
- multimodal information;
- incremental contribution of the image modality;
- incremental contribution of metadata;
- ablation experiments;
- robustness/generalization across data sources where compatible data can be obtained;
- explainability.

The contribution is therefore an experimental study of modality contribution and robustness, not the invention of multimodal fusion itself.

---

# 7. Dataset Strategy

## Current Candidate Dataset

**POLCOVID** — a multicenter multiclass chest X-ray database (Poland, 2020–2021)

Synapse project:

- SynID: `syn50877085`
- Dataset: `syn50877092`
- Files folder: `syn50907404`

The dataset contains separate original CXR archives for:

- COVID
- PNEUMONIA
- NORMAL

It also provides metadata files and optional lung masks.

---

# 8. POLCOVID Dataset Contents Observed

## Original CXR archives

| Class | Archive | Approx. listed size |
|---|---|---|
| Normal | `Polcovid_data_normal.zip` | 17.10 GB |
| COVID | `Polcovid_data_covid.zip` | 11.70 GB |
| Pneumonia | `Polcovid_data_pneumonia.zip` | 8.16 GB |

Therefore, the original image collection is substantial.

## Preprocessed CXR archives

The dataset also provides:

- `Polcovid_data_processed_normal.zip` — approximately 4.41 GB
- `Polcovid_data_processed_covid.zip` — approximately 2.25 GB
- `Polcovid_data_processed_pneumonia.zip` — approximately 2.09 GB

For the research pipeline, original images should remain the primary source unless the preprocessing performed by the dataset creators is explicitly audited and accepted.

## Lung masks

Available masks include:

- `Polcovid_data_masks_normal.zip`
- `Polcovid_data_masks_pneumonia.zip`
- `Polcovid_data_masks_covid.zip`

These may support:

- lung-region analysis;
- optional segmentation;
- image-quality investigation;
- future controlled experiments.

They are not automatically required for the first model.

## Metadata

Available files include:

- `metadata_COVID.tsv`
- `metadata_PNEUMONIA.tsv`
- `metadata_NORMAL.tsv`
- `metadata.xlsx`

The TSV files were updated in December 2025.

This is important because the project requires patient-level clinical metadata.

---

# 9. Critical POLCOVID Dataset Decision Gate

The existence of COVID, pneumonia, normal images and metadata does not by itself prove that POLCOVID completely satisfies the research question.

Before the dataset is frozen, the following must be verified directly from the metadata:

### Gate A — Patient linkage

Can each CXR be reliably linked to its corresponding metadata/patient record?

### Gate B — Target variable

Does the metadata contain a sufficiently populated, clinically meaningful severity/outcome target, such as:

- ICU admission;
- hospitalization outcome;
- severity category;
- another defensible outcome?

### Gate C — Target completeness

Is the target available for enough patients to train and evaluate models?

### Gate D — Leakage

Do any metadata fields directly reveal the target or contain post-outcome information?

Such fields must be excluded.

### Gate E — Metadata availability

Are enough useful metadata variables populated?

### Gate F — Patient-level splitting

Can patient IDs or equivalent identifiers be used to prevent the same patient from appearing across train/validation/test?

### Gate G — Image consistency

Are the images sufficiently compatible in format and preprocessing for the planned model?

### Gate H — Research compatibility

Can the dataset support the planned image-only vs metadata-only vs multimodal comparison?

Until these gates are verified, POLCOVID is a strong candidate dataset but should not be declared scientifically final for the severity experiment.

---

# 10. Important Clarification About COVID / Normal / Pneumonia

The three POLCOVID image groups:

- COVID
- PNEUMONIA
- NORMAL

are **disease/image classes**.

They are not automatically equivalent to:

- mild
- moderate
- severe

Therefore:

**COVID vs NORMAL classification is not the project's core research target.**

The core project remains:

```text
COVID patient
      +
Chest X-ray
      +
Clinical metadata
      ↓
Severity / outcome prediction
```

The COVID/NORMAL/PNEUMONIA labels can be useful for dataset auditing or auxiliary analysis, but they must not silently replace the severity research question.

If POLCOVID does not contain a usable severity/outcome target, the dataset must either be paired with a compatible source or replaced before the main severity experiment is frozen.

---

# 11. Dataset Download Policy

The dataset acquisition process must preserve:

```text
Original source
     ↓
Raw files
     ↓
Verification
     ↓
Audit
     ↓
Patient-level split
     ↓
Processed data
```

- Do not modify raw data directly.
- Do not train directly from an unverified downloaded archive.
- Maintain checksums where available.

---

# 12. Final Dataset Directory Structure

```text
data/
├── raw/
│   └── polcovid/
│       ├── covid/
│       ├── pneumonia/
│       ├── normal/
│       ├── metadata_COVID.tsv
│       ├── metadata_PNEUMONIA.tsv
│       ├── metadata_NORMAL.tsv
│       └── metadata.xlsx
│
├── processed/
│   ├── images/
│   ├── metadata/
│   └── splits/
│
└── external/
```

Raw archives should remain untouched.

---

# 13. Core Architecture

The final conceptual architecture is:

```text
                    PATIENT
                       |
          +------------+------------+
          |                         |
          v                         v
     Chest X-Ray              Clinical Metadata
          |                         |
          v                         v
   Image Preprocessing       Metadata Processing
          |                         |
          v                         v
      ResNet-50                    MLP
          |                         |
          v                         v
    Image Embedding          Metadata Embedding
          |                         |
          +-----------+-------------+
                      |
                      v
                    Fusion
                      |
                      v
              Prediction Head
                      |
                      v
          COVID Severity / Outcome
```

---

# 14. Image Branch

## Model

Primary image encoder: **ResNet-50**

Implementation: **PyTorch + Torchvision**

Initial strategy:

1. load pretrained ResNet-50;
2. replace classification head;
3. initially freeze most of the image encoder;
4. train the required prediction/fusion layers;
5. perform limited fine-tuning after the pipeline is stable.

---

# 15. Metadata Branch

The metadata pipeline will contain:

```text
Raw clinical metadata
        ↓
Target audit
        ↓
Leakage removal
        ↓
Missing-value analysis
        ↓
Imputation
        ↓
Categorical encoding
        ↓
Numerical scaling
        ↓
Metadata representation
        ↓
MLP
        ↓
Metadata embedding
```

Only features that are sufficiently populated and non-leaky should be used.

---

# 16. Fusion Architecture

The initial fusion method should be straightforward and reproducible:

```text
Image embedding
       +
Metadata embedding
       ↓
Concatenation
       ↓
Fully Connected Fusion Layers
       ↓
Prediction Head
```

The project should not begin with unnecessarily complicated attention or transformer fusion.

The first objective is a stable, scientifically controlled baseline.

More complex fusion can only be introduced if it is justified experimentally.

---

# 17. Models to Implement

The project requires controlled comparison across multiple model families.

## Traditional ML

| Experiment | Model | Input |
|---|---|---|
| M1 | Logistic Regression | Metadata only |
| M2 | Random Forest | Metadata only |
| M3 | XGBoost | Metadata only |

## Deep Learning

| Experiment | Model | Input |
|---|---|---|
| D1 | Metadata-only MLP | Clinical metadata |
| D2 | Image-only ResNet-50 | Chest X-ray |
| D3 | Multimodal Fusion | Chest X-ray + clinical metadata |

---

# 18. Main Experimental Matrix

The central research table should contain at least:

| Model | Image | Metadata | ROC-AUC | PR-AUC | F1 | Recall | Specificity |
|---|---|---|---|---|---|---|---|
| Logistic Regression | No | Yes | TBD | TBD | TBD | TBD | TBD |
| Random Forest | No | Yes | TBD | TBD | TBD | TBD | TBD |
| XGBoost | No | Yes | TBD | TBD | TBD | TBD | TBD |
| Metadata MLP | No | Yes | TBD | TBD | TBD | TBD | TBD |
| ResNet-50 | Yes | No | TBD | TBD | TBD | TBD | TBD |
| Multimodal Fusion | Yes | Yes | TBD | TBD | TBD | TBD | TBD |

**Never fabricate results. All numbers must come from actual experiments.**

---

# 19. Required Ablation Experiments

The research paper depends heavily on controlled ablation.

## A1 — Metadata Only

```text
Metadata → MLP → Prediction
```

Purpose: determine how much predictive information exists in the clinical variables alone.

## A2 — Image Only

```text
CXR → ResNet-50 → Prediction
```

Purpose: determine how much predictive information exists in the image alone.

## A3 — Image + Metadata

```text
CXR → ResNet-50 ─┐
                 ├→ Fusion → Prediction
Metadata → MLP ──┘
```

Purpose: measure whether combining both modalities improves prediction.

## A4 — Incremental Image Contribution

Compare: **Metadata-only** vs **Multimodal**

Question: does adding the CXR provide measurable information beyond metadata?

## A5 — Incremental Metadata Contribution

Compare: **Image-only** vs **Multimodal**

Question: does adding metadata provide measurable information beyond the image?

## A6 — Fusion Robustness

Evaluate whether the multimodal advantage remains when data distribution changes.

---

# 20. External Validation / Dataset Shift

If a compatible external dataset can be obtained, it should be used for external evaluation rather than casually merging everything into one training dataset.

Preferred design:

```text
Dataset A
   ↓
Train / Validation
   ↓
Frozen Model
   ↓
Dataset B
   ↓
External Test
```

This allows investigation of:

- dataset shift;
- population differences;
- acquisition differences;
- metadata distribution differences;
- image distribution differences;
- robustness of the multimodal benefit.

External validation is valuable but is secondary to completing the primary pipeline.

---

# 21. Data Leakage Prevention

This is a strict requirement.

The project must use **patient-level splitting** rather than random image-level splitting whenever patient identity is available.

Required process:

```text
Patient IDs
   ↓
Split patients
   ↓
Train / Validation / Test
   ↓
Generate image and metadata subsets
```

- The same patient must not appear across multiple partitions.
- Target-derived variables must be removed.
- Post-outcome variables must be treated as potential leakage and investigated.

---

# 22. Preprocessing

## Images

The image pipeline should include:

- file validation;
- readable-image verification;
- dimension inspection;
- grayscale/channel handling;
- resizing;
- normalization;
- training-only augmentation;
- final tensor conversion.

Augmentation must never leak information from validation/test data.

## Metadata

The metadata pipeline should include:

- duplicate inspection;
- identifier analysis;
- missingness analysis;
- target construction;
- target leakage audit;
- categorical encoding;
- numerical scaling;
- imputation;
- feature selection;
- final feature matrix generation.

**All transformations must be fitted using training data only.**

---

# 23. EDA Requirements

The EDA phase must document:

## Dataset

- number of patients;
- number of images;
- image distribution;
- metadata records;
- missingness;
- duplicate records;
- class/target distribution.

## Clinical Variables

For every selected feature:

- type;
- missing percentage;
- distribution;
- relationship to target;
- possible leakage.

## Image Analysis

Inspect:

- image dimensions;
- grayscale distribution;
- intensity range;
- aspect ratio;
- source differences;
- obvious artifacts;
- duplicate/near-duplicate concerns.

---

# 24. Evaluation Metrics

Do not rely on accuracy alone.

At minimum report:

- ROC-AUC;
- PR-AUC where appropriate;
- F1-score;
- recall/sensitivity;
- specificity;
- precision;
- confusion matrix.

If the target is imbalanced, PR-AUC and class-specific metrics become particularly important.

---

# 25. Explainability

## Image Explainability

Use: **Grad-CAM**

Purpose:

- visualize image regions influencing the prediction;
- inspect whether the model focuses on plausible pulmonary regions;
- identify suspicious shortcuts or artifacts.

## Metadata Explainability

Use: **SHAP**

Purpose:

- identify important clinical variables;
- compare metadata contribution;
- investigate whether the multimodal result depends heavily on a small number of features.

---

# 26. Required Research Figures

Target paper figures:

1. Overall system architecture
2. Data preprocessing pipeline
3. Multimodal fusion architecture
4. Target/class distribution
5. Example chest X-rays
6. Model comparison
7. Confusion matrices
8. ROC curves
9. Grad-CAM examples
10. SHAP/metadata importance
11. External validation / dataset-shift comparison, if available

---

# 27. Research Tables

At minimum:

## Table 1 — Dataset Characteristics

Include: patient count; image count; target distribution; metadata availability; missingness.

## Table 2 — Metadata Features

Include: feature; type; missingness; preprocessing; leakage decision.

## Table 3 — Model Comparison

Include: model; modality; ROC-AUC; PR-AUC; F1; recall; specificity.

## Table 4 — Ablation

Compare: metadata-only; image-only; multimodal.

## Table 5 — External Validation

If external data is available.

---

# 28. Technology Stack

| Area | Tool |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Computer Vision | Torchvision |
| Traditional ML | scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Explainability | Grad-CAM, SHAP |
| Application | Streamlit |
| Hardware | NVIDIA RTX 4050 |

CUDA-enabled PyTorch should be used where compatible.

---

# 29. Repository Structure

```text
covid-multimodal/
│
├── data/
│   ├── raw/
│   │   └── polcovid/
│   ├── processed/
│   ├── metadata/
│   └── external/
│
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_ml_baselines.ipynb
│   ├── 04_image_model.ipynb
│   ├── 05_metadata_model.ipynb
│   └── 06_fusion_model.ipynb
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── models/
│   │   ├── baselines/
│   │   ├── image/
│   │   ├── metadata/
│   │   └── fusion/
│   ├── training/
│   └── evaluation/
│
├── models/
│   ├── image/
│   ├── metadata/
│   └── fusion/
│
├── results/
│   ├── metrics/
│   ├── figures/
│   └── explainability/
│
├── reports/
│   ├── eda/
│   ├── dataset/
│   └── experiments/
│
├── app/
│
├── paper/
│
├── tests/
│
├── requirements.txt
│
└── README.md
```

---

# 30. Phase-Wise Implementation Roadmap

## PHASE 0 — Project Freeze and Dataset Verification

**Goal:** Establish the exact dataset, target and research protocol before training.

**Tasks**

- [ ] Confirm POLCOVID source.
- [ ] Download required metadata.
- [ ] Download COVID images.
- [ ] Download NORMAL images where required for dataset analysis/baseline work.
- [ ] Determine whether pneumonia data is needed.
- [ ] Verify image-to-metadata linkage.
- [ ] Inspect all metadata columns.
- [ ] Identify patient identifiers.
- [ ] Identify candidate severity/outcome target.
- [ ] Calculate target completeness.
- [ ] Identify leakage fields.
- [ ] Decide whether POLCOVID alone supports the severity research question.

**Deliverable:** `reports/dataset/dataset_audit.md`

**Critical Gate:** Do not begin final model training until the target and patient linkage are verified.

---

## PHASE 1 — Dataset Acquisition and Verification

**Goal:** Create a reproducible raw dataset.

**Tasks**

- [ ] Store raw archives.
- [ ] Verify archive integrity.
- [ ] Record file sizes/checksums.
- [ ] Extract data.
- [ ] Count images.
- [ ] Validate readable images.
- [ ] Match images to metadata.
- [ ] Identify missing images.
- [ ] Identify metadata records without images.
- [ ] Generate dataset manifest.

**Deliverables**

```text
data/raw/
reports/dataset/
src/data/verification/
```

---

## PHASE 2 — Data Audit and Leakage-Safe Preprocessing

**Goal:** Create the scientifically valid modeling dataset.

**Tasks**

- [ ] Remove duplicates.
- [ ] Check patient uniqueness.
- [ ] Construct final target.
- [ ] Remove target leakage.
- [ ] Analyze missing metadata.
- [ ] Define imputation.
- [ ] Encode categorical variables.
- [ ] Scale numerical variables.
- [ ] Define image preprocessing.
- [ ] Create patient-level train/validation/test split.
- [ ] Freeze the split.

**Deliverables**

```text
data/processed/
reports/dataset/
src/preprocessing/
```

---

## PHASE 3 — Exploratory Data Analysis

**Goal:** Understand the dataset before model training.

**Tasks**

- [ ] Target distribution.
- [ ] Metadata missingness.
- [ ] Demographic distribution.
- [ ] Clinical feature distributions.
- [ ] Image dimensions.
- [ ] Image intensity analysis.
- [ ] Patient/image counts.
- [ ] Dataset source analysis.
- [ ] Potential shortcut/artifact analysis.

**Deliverables**

```text
reports/eda/
results/figures/
```

---

## PHASE 4 — Traditional ML Baselines

**Goal:** Establish the metadata-only baseline.

**Models**

- [ ] Logistic Regression
- [ ] Random Forest
- [ ] XGBoost

**Tasks**

- [ ] Train on training split.
- [ ] Tune only using training/validation.
- [ ] Evaluate on frozen test set.
- [ ] Save metrics.
- [ ] Save confusion matrices.
- [ ] Save ROC/PR curves.
- [ ] Run SHAP where applicable.

**Deliverable:** A reproducible metadata baseline.

---

## PHASE 5 — Metadata Deep Learning

**Goal:** Build the metadata-only neural baseline.

**Model:** MLP

**Tasks**

- [ ] Define input dimension.
- [ ] Build MLP.
- [ ] Train with validation monitoring.
- [ ] Handle imbalance where required.
- [ ] Save best checkpoint.
- [ ] Evaluate.
- [ ] Compare with traditional ML.

**Research Question:** Does a neural metadata model provide a meaningful difference from traditional metadata models?

---

## PHASE 6 — Image-Only Deep Learning

**Goal:** Build the image-only reference model.

**Model:** ResNet-50

**Tasks**

- [ ] Load pretrained model.
- [ ] Configure input pipeline.
- [ ] Freeze encoder initially.
- [ ] Train classification/prediction head.
- [ ] Evaluate.
- [ ] Generate Grad-CAM.
- [ ] Perform limited fine-tuning if stable.
- [ ] Re-evaluate.

**Deliverables**

```text
models/image/
results/metrics/
results/explainability/
```

---

## PHASE 7 — Multimodal Fusion

**Goal:** Build the main multimodal model.

**Architecture**

```text
CXR
 ↓
ResNet-50
 ↓
Image embedding
       \
        → Fusion → Prediction
       /
Metadata
 ↓
MLP
 ↓
Metadata embedding
```

**Tasks**

- [ ] Load image encoder.
- [ ] Load metadata encoder.
- [ ] Generate embeddings.
- [ ] Concatenate embeddings.
- [ ] Train fusion head.
- [ ] Evaluate.
- [ ] Save checkpoint.
- [ ] Generate explanations.

**Important:** Do not assume fusion improves performance. The result can be:

- improvement;
- no meaningful improvement;
- degradation.

All are scientifically valid findings.

---

## PHASE 8 — Controlled Ablation and Research Experiments

**Goal:** Answer the research question scientifically.

**Required experiments**

1. Metadata-only
2. Image-only
3. Image + Metadata
4. Metadata → Multimodal incremental contribution
5. Image → Multimodal incremental contribution
6. Fusion robustness
7. External validation, if compatible data exists

**Required output:** A consolidated experiment table.

---

## PHASE 9 — Explainability and Error Analysis

**Goal:** Understand why models succeed or fail.

**Image**

- [ ] Grad-CAM.
- [ ] Inspect correctly classified examples.
- [ ] Inspect incorrectly classified examples.
- [ ] Look for shortcut learning.

**Metadata**

- [ ] SHAP.
- [ ] Feature importance.
- [ ] Direction of influence.

**Error analysis** — investigate:

- false positives;
- false negatives;
- demographic patterns;
- missing metadata;
- image quality;
- source differences.

---

## PHASE 10 — Dataset Shift / External Validation

**Goal:** Test robustness.

**If a compatible external dataset is available:**

- [ ] Define external compatibility criteria.
- [ ] Map metadata fields.
- [ ] Map target definition.
- [ ] Do not retrain before primary external evaluation.
- [ ] Evaluate frozen model.
- [ ] Compare performance.
- [ ] Analyze distribution shift.

**Deliverable:** Dataset-shift analysis.

---

## PHASE 11 — Research Prototype

**Goal:** Build a simple Streamlit demonstration.

**Input**

- chest X-ray;
- required metadata.

**Output**

- predicted probability;
- predicted class/outcome;
- Grad-CAM visualization;
- important metadata features.

**Important:** The interface must clearly state that this is a research prototype and not a clinically validated medical diagnostic tool.

---

## PHASE 12 — Research Paper

**Paper Structure**

1. **Abstract** — problem, method, experiments, major findings and limitations.
2. **Introduction** — COVID-19 context; medical imaging; clinical metadata; multimodal learning; research gap; contributions.
3. **Related Work** — COVID CXR research; multimodal medical prediction; clinical metadata models; dataset bias; dataset shift; explainability; relevant severity prediction studies.
4. **Dataset** — POLCOVID; image sources; metadata; target; patient linkage; preprocessing; inclusion/exclusion criteria.
5. **Methodology** — image branch; metadata branch; ResNet-50; MLP; fusion; training procedure.
6. **Experimental Design** — metadata-only; image-only; multimodal; ablation; external validation.
7. **Results** — present actual experimental values.
8. **Explainability** — Grad-CAM; SHAP.
9. **Dataset Shift / Generalization** — present external validation where possible.
10. **Discussion** — interpret the actual findings without forcing a positive multimodal result.
11. **Limitations** — dataset size; missing metadata; selection bias; acquisition differences; label uncertainty; retrospective design; external validation constraints.
12. **Conclusion** — answer the research question based on the experimental evidence.

---

# 31. Expected Research Contribution

The final paper should attempt to answer:

> **What information actually contributes to COVID-19 severity prediction, and how robust is that contribution across data sources?**

The contribution should be stated carefully.

**If fusion improves performance:** the result may indicate complementary predictive information from the two modalities under the evaluated conditions.

**If fusion does not improve performance:** that is also a valid research finding. The paper should report the measured result rather than forcing a positive conclusion.

---

# 32. Project Success Criteria

The project is successful when the following pipeline is reproducibly demonstrated:

```text
Real healthcare data
        ↓
Dataset verification
        ↓
Leakage-safe preprocessing
        ↓
Patient-level split
        ↓
EDA
        ↓
Traditional ML baselines
        ↓
Metadata MLP
        ↓
Image ResNet-50
        ↓
Multimodal fusion
        ↓
Controlled ablation
        ↓
Quantitative comparison
        ↓
Explainability
        ↓
External validation where possible
        ↓
Research prototype
        ↓
Research paper
```

The goal is not simply maximum accuracy. The goal is to answer the research question scientifically.

---

# 33. Risks and Mitigation

| # | Risk | Mitigation |
|---|---|---|
| 1 | Dataset does not contain a usable severity target | Perform the target audit before freezing the dataset. Do not redefine the research question merely to fit the dataset without documenting the change. |
| 2 | Missing metadata | Use sufficiently populated features and document missingness. |
| 3 | Small effective sample size | Use transfer learning and carefully controlled augmentation. |
| 4 | Class imbalance | Use class weighting/sampling and report ROC-AUC, PR-AUC, F1, sensitivity, specificity. |
| 5 | Data leakage | Use patient-level splitting and explicit target-derived feature removal. |
| 6 | External dataset inaccessible | Complete the primary research pipeline first. Treat external validation as a later phase. |
| 7 | Fusion performs worse | Do not treat this as a project failure. It becomes an experimental finding. |

---

# 34. Team Division

### Member 1 — Data and Clinical Analysis

**Responsibilities:** dataset verification; metadata analysis; target construction; missing values; preprocessing; EDA; data dictionary.

**Deliverables:** `data_pipeline/`, `EDA/`, `dataset_report.md`

### Member 2 — Image Deep Learning

**Responsibilities:** image preprocessing; augmentation; ResNet-50; transfer learning; training; validation; Grad-CAM.

**Deliverables:** `image_model/`, trained image checkpoint, image results

### Member 3 — ML + Metadata Deep Learning

**Responsibilities:** Logistic Regression; Random Forest; XGBoost; metadata MLP; evaluation; SHAP.

**Deliverables:** `ml_models/`, `metadata_model/`, baseline results

### Member 4 — Multimodal Fusion + Research

**Responsibilities:** fusion architecture; image/metadata embeddings; ablation experiments; external validation; paper methodology; result tables.

**Deliverables:** `fusion_model/`, ablation results, research methodology

All members must understand the complete pipeline.

---

# 35. Integration Rules

All team members must use the same:

- patient split;
- target definition;
- evaluation protocol;
- preprocessing conventions;
- experiment naming;
- result format.

The project must remain one integrated research project, not four disconnected implementations.

---

# 36. Experiment Naming Convention

Use consistent experiment IDs.

```text
ML-01  Logistic Regression
ML-02  Random Forest
ML-03  XGBoost

DL-01  Metadata MLP
DL-02  ResNet-50 Image Only
DL-03  Multimodal Fusion

ABL-01 Metadata Only
ABL-02 Image Only
ABL-03 Image + Metadata
ABL-04 Incremental Image Contribution
ABL-05 Incremental Metadata Contribution

EXT-01 External Validation
```

Store configuration and results for every experiment.

---

# 37. Reproducibility Rules

Every experiment must record:

- dataset version;
- split version;
- target definition;
- selected features;
- preprocessing version;
- model;
- hyperparameters;
- random seed;
- training duration;
- checkpoint;
- evaluation metrics.

**Never overwrite old experimental results.**

---

# 38. What Must NOT Be Done

Do not:

- randomly split images when patient-level splitting is possible;
- use target-derived metadata;
- fit preprocessing on test data;
- tune using the test set;
- report only accuracy;
- fabricate experimental values;
- claim multimodal fusion is inherently superior;
- call the prototype clinically validated;
- silently replace severity prediction with COVID-vs-normal classification;
- merge datasets merely to increase sample size without checking compatibility;
- use external data without documenting the source and target mapping.

---

# 39. Final Frozen Concept

```text
INPUT
  Chest X-ray
  +
  Clinical metadata

PROCESS
  ResNet-50
  +
  MLP
  +
  Feature Fusion

OUTPUT
  COVID-19 severity/outcome probability

BASELINES
  Logistic Regression
  Random Forest
  XGBoost

DEEP LEARNING
  Metadata MLP
  ResNet-50
  Multimodal Fusion

RESEARCH
  Modality contribution
  +
  Ablation
  +
  Dataset shift/generalization
  +
  Explainability

APPLICATION
  Streamlit research prototype

PAPER
  Experimental analysis of multimodal
  COVID-19 severity prediction
```

---

# 40. Immediate Next Steps

The next implementation sequence is:

| Step | Action |
|---|---|
| 1 | Download POLCOVID metadata |
| 2 | Download COVID images |
| 3 | Download NORMAL images where required |
| 4 | Inspect `metadata_COVID.tsv`, `metadata_NORMAL.tsv`, `metadata_PNEUMONIA.tsv` and `metadata.xlsx` |
| 5 | Determine exact patient/image identifiers |
| 6 | Determine whether a valid severity/outcome target exists |
| 7 | Measure target completeness |
| 8 | Perform leakage audit |
| 9 | Create patient-level split |
| 10 | Build data verification script |
| 11 | Run EDA |
| 12 | Train metadata baselines |
| 13 | Train metadata MLP |
| 14 | Train ResNet-50 image model |
| 15 | Train multimodal fusion |
| 16 | Run ablation experiments |
| 17 | Run explainability |
| 18 | Run external validation if compatible |
| 19 | Build Streamlit prototype |
| 20 | Write research paper |

---

# 41. Final Dataset Decision Rule

Before significant GPU training investment, POLCOVID must pass:

- [ ] Image files accessible
- [ ] Metadata accessible
- [ ] Image ↔ metadata linkage confirmed
- [ ] Patient identifier confirmed
- [ ] Severity/outcome target confirmed
- [ ] Target sufficiently populated
- [ ] No target leakage
- [ ] Patient-level split possible
- [ ] Metadata features sufficiently populated
- [ ] Image format suitable
- [ ] Research question supported

**If all required conditions pass:** freeze POLCOVID and proceed with implementation.

**If the severity/outcome requirement fails:** do not force POLCOVID into the original research question. Reassess the dataset before model training.

---

# 42. Final Project Objective

The project ultimately asks one scientifically testable question:

> **When predicting COVID-19 severity/outcome, does combining chest X-ray information with clinical metadata provide additional predictive information compared with using either modality alone, and does that contribution remain robust under changes in data source?**

Everything in the implementation, experiments, evaluation, explainability pipeline and research paper should support answering this question.
