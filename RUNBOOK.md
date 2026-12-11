# POLCOVID research runbook

This repository is for research only.  Its target is the dataset label `COVID-19` versus `NORMAL`; it is not a severity model and must not be used for clinical diagnosis or treatment decisions.

Run the audit before every new experiment:

```powershell
python src/verification/audit_active_dataset.py
```

Train either canonical candidate.  The scripts use only train and validation data; the held-out test set is not read during training.

```powershell
python src/training/train_experiment.py --model cnn --seed 42 --epochs 30 --batch-size 24 --workers 2
python src/training/train_experiment.py --model multimodal --seed 42 --epochs 30 --batch-size 24 --workers 2
```

Each run saves an immutable directory under `models/runs/` containing the selected checkpoint, validation predictions, calibration temperature, validation-derived operating threshold, epoch history, and configuration.  Do not reuse a test result to choose a model, threshold, epoch, or hyperparameters.

Evaluate a preselected run once on test data:

```powershell
python src/evaluation/evaluate_experiment.py --run-dir models/runs/<run-directory>
```

The evaluator aggregates multiple images to a patient-level mean probability and reports a patient-bootstrap 95% ROC-AUC confidence interval.  Treat results as internal validation only until external, site-separated validation and image artifact/duplicate auditing are complete.
