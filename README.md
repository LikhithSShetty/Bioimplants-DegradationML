# Biodegradable Polymer Degradation Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52+-red.svg)](https://streamlit.io/)

A machine learning framework for predicting hydrolytic degradation kinetics of biodegradable polyesters (PLA, PLGA, PCL, PGA) for biomedical implant applications.

## 🎯 Overview

This project provides:

- **Physically-motivated synthetic data generation** for polymer degradation curves
- **ML models** (XGBoost, LightGBM, RandomForest) with hyperparameter optimization via Optuna
- **Uncertainty quantification** via bootstrap ensembles
- **SHAP-based explainability** for physical interpretation
- **Interactive Streamlit dashboard** with complete 4-step ML pipeline
- **Publication-ready analysis notebooks**

## 📁 Project Structure

```
bio_implants/
├── unified_pipeline.py       # Main Streamlit app (4-step ML pipeline)
├── run_full_research.py      # Complete research pipeline script
├── config.yaml               # Central configuration
├── requirements.txt          # Dependencies
│
├── data/
│   ├── raw/                  # Raw extracted data
│   ├── processed/            # Processed datasets (synthetic_dataset.csv)
│   └── external/             # External data sources
│
├── models/
│   ├── checkpoints/          # Training checkpoints
│   └── final/                # Production models (.joblib)
│
├── notebooks/
│   └── 01_complete_analysis.ipynb  # Full analysis notebook
│
├── results/
│   ├── figures/              # Publication figures
│   └── tables/               # Result tables (CSV, JSON)
│
├── src/                      # Core library modules
│   ├── __init__.py
│   ├── config_loader.py      # Configuration management
│   ├── curve_fitting.py      # Degradation curve fitting
│   ├── explainability.py     # SHAP analysis & visualization
│   ├── model_training.py     # ML training pipeline
│   ├── molecular_descriptors.py  # RDKit chemistry features
│   └── synthetic_data.py     # Synthetic data generation
│
└── logs/                     # Training logs
```

## 🚀 Quick Start

### 1. Setup Environment

```powershell
# Navigate to project directory
cd bio_implants

# Create virtual environment
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Interactive Pipeline

```powershell
streamlit run unified_pipeline.py
```

This opens a 4-step ML workflow:
1. **Data Generation** - Generate synthetic polymer data with noise controls
2. **Model Training** - Train XGBoost/LightGBM with real-time progress
3. **Model Testing** - Evaluate under different conditions
4. **Prediction & XAI** - Make predictions with SHAP explanations

### 3. Run Full Research Pipeline (Optional)

```powershell
python run_full_research.py
```

Generates complete results including figures, tables, and model artifacts.

## 📊 Model Performance

| Model        | Test R² | Test MAE | CV R² (10-fold) |
|--------------|---------|----------|-----------------|
| XGBoost      | 0.90+   | 0.087    | 0.89 ± 0.01     |
| LightGBM     | 0.89+   | 0.091    | 0.88 ± 0.01     |
| RandomForest | 0.85+   | 0.112    | 0.84 ± 0.02     |

## 🔬 Features

### Input Features

| Feature | Description | Unit | Range |
|---------|-------------|------|-------|
| `crystallinity_pct` | Polymer crystallinity | % | 0-70 |
| `Mw_kDa` | Weight-average molecular weight | kDa | 10-500 |
| `pH` | Medium pH | - | 5.0-9.0 |
| `temperature_C` | Temperature | °C | 25-45 |
| `porosity_pct` | Sample porosity | % | 0-95 |
| `LA_ratio` | Lactic acid ratio (PLGA) | % | 0-100 |
| `hydrophilicity_score` | Computed from molecular descriptors | - | - |
| `ester_density` | Ester groups per unit mass | 1/Da | - |

### Target Variable

- **Rate constant k** (day⁻¹): First-order hydrolysis rate constant
- **Degradation model**: `mass_loss(t) = A × (1 - exp(-k × t))`

## 🧪 Supported Polymers

| Polymer | Full Name | Typical Half-life |
|---------|-----------|-------------------|
| **PLA** | Polylactic acid | 6-24 months |
| **PLGA** | Poly(lactic-co-glycolic acid) | 1-6 months |
| **PCL** | Polycaprolactone | 24-36 months |
| **PGA** | Polyglycolic acid | 2-4 weeks |

## 📈 API Usage

### Generate Synthetic Data

```python
from src.synthetic_data import generate_synthetic_dataset

df = generate_synthetic_dataset(n_samples=2000, seed=42)
print(f"Generated {len(df)} samples")
print(df[['polymer_type', 'crystallinity_pct', 'Mw_kDa', 'k']].head())
```

### Train Model

```python
from src.model_training import train_model

model = train_model(
    df,
    target_col='k',
    model_type='xgboost',
    optimize_hyperparams=True,
    n_trials=50
)
model.save('models/final/my_model.joblib')
```

### Make Predictions

```python
import joblib
import pandas as pd
from src.molecular_descriptors import get_polymer_descriptors, compute_hydrophilicity_score

# Load model
model_data = joblib.load('models/final/best_model_xgboost.joblib')
model = model_data['model']

# Prepare sample
mol_desc = get_polymer_descriptors('PLGA', la_ratio=50)
sample = pd.DataFrame([{
    'crystallinity_pct': 30,
    'Mw_kDa': 100,
    'pH': 7.4,
    'temperature_C': 37,
    'porosity_pct': 20,
    'LA_ratio': 50,
    'monomer_logP': mol_desc['monomer_logP'],
    'monomer_tpsa': mol_desc['monomer_tpsa'],
    'hydrophilicity_score': compute_hydrophilicity_score(
        mol_desc['monomer_logP'], mol_desc['monomer_tpsa'],
        mol_desc['monomer_hbd'], mol_desc['monomer_hba']
    ),
    'ester_density': mol_desc['ester_density'],
}])

# Predict
log_k = model.predict(sample)[0]
k = 10 ** log_k
print(f"Predicted k: {k:.6f} day⁻¹")
print(f"Half-life: {0.693/k:.1f} days")
```

## 🔍 Physical Validation

The model correctly captures known degradation physics:

| Factor | Effect on Degradation | Model Behavior |
|--------|----------------------|----------------|
| ↑ Crystallinity | Slower | ✅ Negative correlation |
| ↑ Temperature | Faster (Arrhenius) | ✅ Positive correlation |
| ↑ Porosity | Faster (surface area) | ✅ Positive correlation |
| Extreme pH | Faster (catalysis) | ✅ U-shaped response |
| ↓ Molecular weight | Faster (end-groups) | ✅ Negative correlation |

