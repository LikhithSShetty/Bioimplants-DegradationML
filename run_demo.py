import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.synthetic_data import generate_synthetic_dataset
from src.model_training import train_model

def main():
    print("="*80)
    print("BIO-IMPLANT DEGRADATION MODEL - DEMO RUN")
    print("="*80)
    
    # 1. Generate Data
    print("\n[STEP 1] Generating Synthetic Data...")
    print("Simulating 1000 polymer samples with varying properties:")
    print("- Crystallinity, Molecular Weight, pH, Temperature, etc.")
    
    df = generate_synthetic_dataset(n_samples=1000, seed=42)
    print(f"Generated {len(df)} samples.")
    print("First 5 samples:")
    print(df[['crystallinity_pct', 'Mw_kDa', 'pH', 'k']].head())
    
    # 2. Train Model
    print("\n" + "="*80)
    print("[STEP 2] Training XGBoost Model")
    print("You will see 'validation_0' (Train) and 'validation_1' (Test) errors per epoch.")
    print("RMSE = Root Mean Squared Error (Lower is better)")
    print("="*80)
    
    model = train_model(
        df,
        target_col='k',
        model_type='xgboost',
        optimize_hyperparams=False, # Skip optimization for speed in demo
        n_trials=10,
        cv_folds=5
    )
    
    # 3. Results
    print("\n" + "="*80)
    print("[STEP 3] Final Evaluation")
    print("="*80)
    print(f"Training R² Score: {model.metrics_train.r2:.4f} (1.0 is perfect)")
    print(f"Testing  R² Score: {model.metrics_test.r2:.4f}  (1.0 is perfect)")
    print("-" * 40)
    print(f"Training MAE:      {model.metrics_train.mae:.6f}")
    print(f"Testing  MAE:      {model.metrics_test.mae:.6f}")
    
    print("\nDone! The model is trained and ready.")
    print("To see the interactive dashboard, run:")
    print("  .\\venv\\Scripts\\Activate.ps1; streamlit run app.py")

if __name__ == "__main__":
    main()
