# AI-Powered Network Intrusion Detection System (NIDS)

B.Tech Project Synopsis Implementation — Global Institute of Technology
Batch 2023–27 | Dept. of CSE (Information Technology)

## Project Structure

```
NIDS-Project/
├── data/
│   ├── raw/                # Place downloaded NSL-KDD / UNSW-NB15 CSVs here
│   └── processed/          # Cleaned, encoded, scaled datasets (auto-generated)
├── src/
│   ├── preprocessing.py    # Data Preprocessing Module
│   ├── train_models.py     # Model Training Module (RF, XGBoost, Neural Net)
│   ├── cross_dataset.py    # Cross-Dataset Generalization Module
│   ├── evaluate.py         # Evaluation Module (accuracy, precision, recall, F1, CM)
│   └── explainability.py   # Explainability Module (SHAP)
├── dashboard/
│   └── app.py               # Dashboard Module (Streamlit)
├── models/                  # Saved trained model files (.pkl / .h5)
├── reports/
│   └── figures/             # Confusion matrices, SHAP plots, EDA charts
├── notebooks/                # Optional Jupyter notebooks for EDA/experiments
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Datasets

Download and place raw CSVs in `data/raw/`:

- **NSL-KDD**: https://www.unb.ca/cic/datasets/nsl.html
  - Files needed: `KDDTrain+.txt`, `KDDTest+.txt`
- **UNSW-NB15**: https://research.unsw.edu.au/projects/unsw-nb15-dataset
  - Files needed: `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`

## Pipeline — Run in Order

```bash
# 1. Preprocess both datasets
python src/preprocessing.py --dataset nslkdd
python src/preprocessing.py --dataset unsw

# 2. Train & benchmark models (RF, XGBoost, Neural Net) on a chosen dataset
python src/train_models.py --dataset nslkdd

# 3. Evaluate the trained models
python src/evaluate.py --dataset nslkdd

# 4. Cross-dataset generalization test (train on one, test on the other)
python src/cross_dataset.py --train nslkdd --test unsw

# 5. Explainability (SHAP) on the best model
python src/explainability.py --dataset nslkdd --model xgboost

# 6. Launch the dashboard
streamlit run dashboard/app.py
```

## Notes

- Each `src/` script is runnable standalone and also importable as a module.
- Trained models are pickled into `models/` with dataset + algorithm name in the filename
  (e.g. `models/nslkdd_xgboost.pkl`) so `evaluate.py`, `cross_dataset.py`,
  `explainability.py`, and the dashboard can all load them by name.
- Attack labels are mapped into 5 classes: `Normal`, `DoS`, `DDoS`, `Brute Force`, `Malware`
  (see `ATTACK_CATEGORY_MAP` in `src/preprocessing.py` — adjust the mapping if your
  dataset version labels attacks differently).
