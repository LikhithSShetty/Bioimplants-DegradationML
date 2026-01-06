"""
Bio-Implants Degradation Prediction Library
============================================

A computational framework for predicting hydrolytic degradation
of biodegradable polyesters (PLA, PLGA, PCL, PGA).

Modules
-------
synthetic_data : Synthetic degradation data generation
model_training : ML model training and evaluation
molecular_descriptors : RDKit-based chemical descriptors
explainability : SHAP-based model interpretation
curve_fitting : Fit degradation curves to experimental data
config_loader : Configuration management

Example
-------
>>> from src.synthetic_data import generate_synthetic_dataset
>>> from src.model_training import train_model
>>> 
>>> df = generate_synthetic_dataset(n_samples=1000, seed=42)
>>> model = train_model(df, target_col='k', model_type='xgboost')
>>> print(f"Test R²: {model.metrics_test.r2:.4f}")
"""

__version__ = "1.0.0"
__author__ = "Likhith S"

# Public API exports
from .synthetic_data import generate_synthetic_dataset, degradation_model
from .model_training import train_model, compute_metrics, DEFAULT_FEATURES
from .molecular_descriptors import get_polymer_descriptors, compute_hydrophilicity_score
from .config_loader import get_config, load_config

__all__ = [
    # Data generation
    "generate_synthetic_dataset",
    "degradation_model",
    # Model training
    "train_model",
    "compute_metrics",
    "DEFAULT_FEATURES",
    # Molecular descriptors
    "get_polymer_descriptors",
    "compute_hydrophilicity_score",
    # Configuration
    "get_config",
    "load_config",
]