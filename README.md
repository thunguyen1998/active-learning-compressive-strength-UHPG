# Active Learning Framework for Compressive Strength Prediction of UHPGC

Official implementation for the manuscript:

> **An Active Learning Framework for Modeling Compressive Strength of
> Concrete: A case study on Ultra-high Performance Geopolymer**

> DOI: [to be added upon publication]

---

## Overview

This repository benchmarks four active learning (AL) query strategies
for predicting compressive strength of ultra-high performance geopolymer
concrete (UHPGC) using Gaussian Process Regression (GPR).

Given the high cost of physical experiments, AL intelligently selects
the most informative samples to label at each iteration — minimizing
experimental effort while maximizing model performance.

**Four strategies are compared:**

| Strategy | Description |
|----------|-------------|
| Uncertainty | Selects samples with highest posterior standard deviation |
| Greedy X | Maximizes diversity in feature space (max-min distance) |
| Greedy Y | Targets under-represented output regions |
| Random | Uniform random selection (baseline) |

---

---

## Requirements

```bash
pip install -r requirements.txt
```

**`requirements.txt`:**
numpy
pandas
scikit-learn
matplotlib
seaborn
modAL-python
scipy
shap
openpyxl

Tested on Python 3.10+.

---

## Data

| File | Description | Availability |
|------|-------------|--------------|
| `data/2nd_data.xlsx` | Secondary dataset compiled from published literature; used as the initial GPR training set | ✅ Included |
| `data/Origin_data.xlsx` | Original experimental dataset; split into validation set and unlabelled AL pool | 🔒 Restricted (see below) |

### Secondary Dataset
Publicly available in this repository. Contains mix design parameters
and compressive strength values compiled from the geopolymer concrete literature.

### Experimental Dataset
`Origin_data.xlsx` is **not yet publicly available**.
It will be released upon completion of the ongoing experimental program
and once data sharing has been formally approved.

For peer review or academic collaboration, please contact
`[email]` or refer to the Data Availability Statement in the manuscript.

---

## Usage

```bash
python main.py
```

The full pipeline runs automatically in four phases:

| Phase | Description |
|-------|-------------|
| 1 | Main experiment: 20 seeds × 4 strategies × batch size 1 |
| 2 | Wilcoxon signed-rank tests between all strategy pairs |
| 3 | Batch size sweep: {1, 2, 3, 5, 10} for Uncertainty & Greedy Y |
| 4 | All figures (learning curves, PCA/t-SNE, SHAP, PDP) |

---

## Outputs

All files are saved to `outputs/`:

| File | Description |
|------|-------------|
| `results_main.xlsx` | Raw per-seed per-iteration metrics (batch=1) |
| `summary_main.xlsx` | Mean ± std aggregated across 20 seeds |
| `wilcoxon_tests.xlsx` | Pairwise Wilcoxon p-values (final R²) |
| `results_all_batches.xlsx` | Raw results for all batch sizes |
| `learning_curves_validation.pdf` | Figure 6 — learning curves, validation set |
| `learning_curves_test.pdf` | Learning curves, test set |
| `batch_comparison_validation.pdf` | Batch size comparison (Uncertainty & Greedy Y) |
| `pca_tsne_queried.pdf` | Figure 8 — PCA & t-SNE of queried samples |
| `shap_beeswarm.pdf` | Figure 12 — SHAP feature importance |
| `pdp.pdf` | Figure 13 — Partial Dependence Plots |

---

## Key Configuration

All experiment settings are centralised in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `N_SEEDS` | 20 | Number of random experiment seeds |
| `BASE_SEED` | 42 | Base random seed |
| `MAX_ITERS` | 30 | Maximum AL iterations per run |
| `BATCH_SIZE` | 1 | Default samples queried per iteration |
| `BATCH_SIZES` | [1,2,3,5,10] | Batch sizes for sweep experiment |
| `VAL_SIZE` | 10 | Samples held out for validation (from Origin) |
| `SEC_SPLIT` | 0.30 | Test fraction of Secondary dataset |
| `N_RESTARTS` | 2 | GPR kernel optimizer restarts |

---

## Data Leakage Prevention

The splitting and scaling pipeline is designed to be leakage-free:

1. `Origin_data.xlsx` is split into **validation** and **pool** before any model sees it.
2. `StandardScaler` is fit **exclusively** on the secondary training split.
3. Validation and pool sets are only **transformed**, never used to fit the scaler.
4. Pool labels are revealed **one batch at a time** during the AL loop — the model never accesses future labels.

---
