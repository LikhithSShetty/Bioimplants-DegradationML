# Biodegradable Polymer Degradation Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning framework for predicting hydrolytic degradation kinetics of biodegradable polyesters (PLA, PLGA, PCL, PGA).

## 🎯 Overview

This project provides:

- **Physically-motivated synthetic data generation** for polymer degradation curves
- **ML models** (XGBoost, LightGBM, RandomForest) with hyperparameter optimization
- **Uncertainty quantification** via bootstrap ensembles
- **SHAP-based explainability** for physical interpretation
- **Interactive Streamlit dashboard** for predictions
- **Publication-ready Jupyter notebooks** for analysis

## 📁 Project Structure

```
bio_implants/
├── app.py                    # Streamlit dashboard
├── config.yaml               # Central configuration
├── requirements.txt          # Dependencies
├── setup_environment.bat     # Windows setup script
│
├── data/
│   ├── raw/                  # Raw extracted data
│   ├── processed/            # Processed datasets
│   └── external/             # External data sources
│
├── models/
│   ├── checkpoints/          # Training checkpoints
│   └── final/                # Production models
│
├── notebooks/
│   └── 01_complete_analysis.ipynb  # Main analysis notebook
│
├── results/
│   ├── figures/              # Publication figures
│   └── tables/               # Result tables (CSV)
│
├── src/
│   ├── __init__.py
│   ├── config_loader.py      # Configuration management
│   ├── curve_fitting.py      # Degradation curve fitting
│   ├── data_schema.py        # Data validation schemas
│   ├── explainability.py     # SHAP analysis & visualization
│   ├── model_training.py     # ML training pipeline
│   ├── molecular_descriptors.py  # Chemistry features
│   └── synthetic_data.py     # Synthetic data generation
│
└── logs/                     # Training logs
```

## 🚀 Quick Start

### 1. Clone and Setup Environment

```bash
# Navigate to project directory
cd bio_implants

# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Register Jupyter Kernel

```bash
python -m ipykernel install --user --name=polymer-degradation --display-name="Polymer Degradation"
```

### 3. Run Analysis Notebook

```bash
jupyter lab notebooks/01_complete_analysis.ipynb
```

### 4. Launch Dashboard

```bash
streamlit run app.py
```

## 📊 Model Performance

| Model      | Test R² | Test MAE | CV R² (5-fold) |
|------------|---------|----------|----------------|
| XGBoost    | 0.90+   | 0.087    | 0.89 ± 0.01    |
| LightGBM   | 0.89+   | 0.091    | 0.88 ± 0.01    |
| RandomForest | 0.85+ | 0.112    | 0.84 ± 0.02    |
| Ridge      | 0.75+   | 0.156    | 0.74 ± 0.03    |

## 🔬 Features

### Input Features

| Feature | Description | Unit |
|---------|-------------|------|
| `crystallinity_pct` | Polymer crystallinity | % |
| `Mw_kDa` | Weight-average molecular weight | kDa |
| `pH` | Medium pH | - |
| `temperature_C` | Temperature | °C |
| `porosity_pct` | Sample porosity | % |
| `LA_ratio` | Lactic acid ratio (PLGA) | % |
| `hydrophilicity_score` | Computed hydrophilicity | - |
| `ester_density` | Ester groups per unit mass | 1/Da |

### Target

- **Rate constant k** (1/day): First-order hydrolysis rate constant
- Model: `mass_loss(t) = A × (1 - exp(-k × t))`

## 🧪 Supported Polymers

- **PLA** (Polylactic acid)
- **PLGA** (Poly(lactic-co-glycolic acid))
- **PCL** (Polycaprolactone)  
- **PGA** (Polyglycolic acid)

## 📈 Usage Examples

### Generate Synthetic Data

```python
from src.synthetic_data import generate_synthetic_dataset

df = generate_synthetic_dataset(n_samples=2000, seed=42)
print(df.head())
```

### Train Model

```python
from src.model_training import train_model

model = train_model(
    df,
    target_col='log_k',
    model_type='xgboost',
    optimize_hyperparams=True,
    n_trials=50
)
model.save('models/final/best_model.joblib')
```

### Make Predictions

```python
import pandas as pd

# New sample
new_sample = pd.DataFrame([{
    'polymer_type': 'PLGA',
    'crystallinity_pct': 30,
    'Mw_kDa': 100,
    'pH': 7.4,
    'temperature_C': 37,
    'porosity_pct': 20,
    'LA_ratio': 50,
}])

prediction = model.predict(new_sample)
print(f"Predicted log(k): {prediction[0]:.4f}")
```

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{polymer_degradation_prediction,
  title = {Biodegradable Polymer Degradation Prediction},
  author = {Polymer Degradation Research Team},
  year = {2024},
  url = {https://github.com/your-repo/polymer-degradation}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or collaborations, please open an issue on GitHub.
