# MC-FWMO

This repository contains the implementation of **MC-FWMO** (Feature Selection via Whale Optimization and Fuzzy Membership-Based Oversampling) for multi-class imbalanced classification.

MC-FWMO first applies a binary Whale Optimization Algorithm (BWOA) to select features and then uses fuzzy membership-based sample characterization and oversampling to address class imbalance, class overlap, noise, and outliers.

## Requirements

The code has been prepared for Python 3.8 or later. Install the required packages with:

```bash
pip install numpy pandas scipy scikit-learn smote-variants
```

## Repository layout

```text
MC-FWMO/
├── BWOA.py                 # Binary Whale Optimization Algorithm for feature selection
├── algorithm.py            # MC-FWMO sampling implementation
├── constants.py            # Experimental parameters and dataset names
├── cross_valuation.py      # Workflow functions for feature selection and resampling
├── findCenter.py           # Class-center and fuzzy-membership calculations
├── ov_safe_SMOTE.py        # Oversampling routine for safe and overlapping samples
├── preprocess_data.py      # CSV data-loading utilities
└── data/
    └── original-multi/     # Original benchmark datasets
```

## Input data format

The original benchmark datasets are stored in `data/original-multi/`. Each CSV file must contain numeric feature columns followed by one class-label column; the last column is interpreted as the label.

For the experimental workflow in `cross_valuation.py`, provide pre-split training files in the following layout:

```text
data/folds/<dataset_name>/<dataset_name>.<partition>.<fold>.train.csv
```

The number of partitions and folds is controlled by `N_TIMES` and `FOLD` in `constants.py`.

## Running the workflow

The workflow entry functions are defined in `cross_valuation.py`.

1. Run feature selection for a dataset. This creates a binary feature-selection mask for each partition and fold under `data/results/best_whale/<dataset_name>/`.

```python
from cross_valuation import get_best_whale

get_best_whale("balance")
```

2. Run MC-FWMO using the saved feature-selection masks.

```python
from cross_valuation import get_cross_train_res_data

get_cross_train_res_data("balance")
```

The resampling procedure is implemented by `MC_MBRC.fit_sample(X, y)` in `algorithm.py`, which returns the resampled feature matrix and labels.

