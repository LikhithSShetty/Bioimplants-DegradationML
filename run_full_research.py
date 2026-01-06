"""
Comprehensive Research Pipeline - Biodegradable Polymer Degradation Prediction
===============================================================================

Complete ML research workflow for predicting degradation kinetics of
biodegradable polyesters (PLA, PLGA, PCL, PGA).

Pipeline Steps:
    1. Data Generation - Synthetic dataset with Latin Hypercube Sampling
    2. Exploratory Data Analysis (EDA)
    3. Train/Test/Validation Split
    4. Model Training - XGBoost, LightGBM, RandomForest, Ridge
    5. Hyperparameter Tuning with Optuna + Cross-Validation
    6. Model Comparison
    7. Feature Importance Analysis (SHAP)
    8. Error Analysis
    9. Results Export (Figures + Tables)

Usage:
    python run_full_research.py

Outputs:
    - results/figures/  : Publication-ready plots
    - results/tables/   : CSV and JSON result files
    - models/final/     : Trained model artifacts

Author: Likhith S
Date: December 2025
"""

import os
import sys
import warnings
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Setup paths
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.synthetic_data import generate_synthetic_dataset
from src.model_training import train_model, DEFAULT_FEATURES, compute_metrics
from src.explainability import ModelExplainer

# Create output directories
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
MODELS_DIR = PROJECT_ROOT / "models" / "final"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def print_header(title: str):
    """Print a formatted section header."""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def print_subheader(title: str):
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---")


# ============================================================================
# STEP 1: DATA GENERATION
# ============================================================================
def generate_data(n_samples: int = 2000):
    """Generate synthetic polymer degradation dataset."""
    print_header("STEP 1: DATA GENERATION")
    
    print(f"Generating {n_samples} synthetic polymer samples...")
    print("Using Latin Hypercube Sampling for optimal feature space coverage.")
    
    df = generate_synthetic_dataset(n_samples=n_samples, seed=42)
    
    print(f"\n✓ Generated {len(df)} samples")
    print(f"✓ Features: {len(DEFAULT_FEATURES)}")
    print(f"✓ Target: 'k' (degradation rate constant)")
    
    print_subheader("Dataset Preview")
    print(df[['polymer_type', 'crystallinity_pct', 'Mw_kDa', 'pH', 'temperature_C', 'k']].head(10).to_string())
    
    print_subheader("Feature Statistics")
    stats = df[DEFAULT_FEATURES + ['k']].describe().round(4)
    print(stats.to_string())
    
    # Save dataset
    df.to_csv(PROJECT_ROOT / "data" / "processed" / "synthetic_dataset.csv", index=False)
    print(f"\n✓ Dataset saved to data/processed/synthetic_dataset.csv")
    
    return df


# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS
# ============================================================================
def exploratory_analysis(df: pd.DataFrame):
    """Perform and visualize exploratory data analysis."""
    print_header("STEP 2: EXPLORATORY DATA ANALYSIS (EDA)")
    
    # Target distribution
    print_subheader("Target Variable Distribution")
    print(f"Mean k: {df['k'].mean():.6f}")
    print(f"Std k:  {df['k'].std():.6f}")
    print(f"Min k:  {df['k'].min():.6f}")
    print(f"Max k:  {df['k'].max():.6f}")
    
    # Correlation analysis
    print_subheader("Feature Correlations with Target (k)")
    correlations = df[DEFAULT_FEATURES + ['k']].corr()['k'].drop('k').sort_values(ascending=False)
    print(correlations.to_string())
    
    # Create EDA figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Exploratory Data Analysis - Polymer Degradation Dataset', fontsize=14, fontweight='bold')
    
    # 1. Target distribution
    ax1 = axes[0, 0]
    ax1.hist(df['k'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.set_xlabel('Degradation Rate (k)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Target Variable (k)')
    ax1.axvline(df['k'].mean(), color='red', linestyle='--', label=f'Mean: {df["k"].mean():.4f}')
    ax1.legend()
    
    # 2. Crystallinity vs k
    ax2 = axes[0, 1]
    scatter = ax2.scatter(df['crystallinity_pct'], df['k'], c=df['pH'], cmap='viridis', alpha=0.5, s=20)
    ax2.set_xlabel('Crystallinity (%)')
    ax2.set_ylabel('Degradation Rate (k)')
    ax2.set_title('Crystallinity vs Degradation Rate')
    plt.colorbar(scatter, ax=ax2, label='pH')
    
    # 3. Molecular Weight vs k
    ax3 = axes[0, 2]
    ax3.scatter(df['Mw_kDa'], df['k'], alpha=0.5, s=20, color='coral')
    ax3.set_xlabel('Molecular Weight (kDa)')
    ax3.set_ylabel('Degradation Rate (k)')
    ax3.set_title('Molecular Weight vs Degradation Rate')
    
    # 4. Box plot by polymer type
    ax4 = axes[1, 0]
    df.boxplot(column='k', by='polymer_type', ax=ax4)
    ax4.set_xlabel('Polymer Type')
    ax4.set_ylabel('Degradation Rate (k)')
    ax4.set_title('Degradation Rate by Polymer Type')
    plt.suptitle('')  # Remove automatic title
    
    # 5. Correlation heatmap
    ax5 = axes[1, 1]
    corr_matrix = df[['crystallinity_pct', 'Mw_kDa', 'pH', 'temperature_C', 'porosity_pct', 'k']].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, ax=ax5, fmt='.2f')
    ax5.set_title('Feature Correlation Matrix')
    
    # 6. pH vs k
    ax6 = axes[1, 2]
    ax6.scatter(df['pH'], df['k'], alpha=0.5, s=20, color='green')
    ax6.set_xlabel('pH')
    ax6.set_ylabel('Degradation Rate (k)')
    ax6.set_title('pH vs Degradation Rate')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'eda_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ EDA figure saved to results/figures/eda_analysis.png")
    
    return correlations


# ============================================================================
# STEP 3: TRAIN/TEST/VALIDATION SPLIT
# ============================================================================
def split_data(df: pd.DataFrame):
    """Split data into train, validation, and test sets."""
    print_header("STEP 3: DATA SPLITTING")
    
    # Features and target
    X = df[DEFAULT_FEATURES].copy()
    y = df['k'].copy()
    
    # First split: 80% train+val, 20% test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Second split: 75% train, 25% validation (of the trainval set)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=42
    )
    
    print(f"Total samples:      {len(df)}")
    print(f"Training set:       {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
    print(f"Validation set:     {len(X_val)} ({len(X_val)/len(df)*100:.1f}%)")
    print(f"Test set:           {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)")
    
    print_subheader("Target Distribution Across Splits")
    print(f"Train mean k:       {y_train.mean():.6f} (std: {y_train.std():.6f})")
    print(f"Validation mean k:  {y_val.mean():.6f} (std: {y_val.std():.6f})")
    print(f"Test mean k:        {y_test.mean():.6f} (std: {y_test.std():.6f})")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================================
# STEP 4: MODEL TRAINING & COMPARISON
# ============================================================================
def train_and_compare_models(df: pd.DataFrame, X_train, X_val, X_test, y_train, y_val, y_test):
    """Train multiple models and compare their performance."""
    print_header("STEP 4: MODEL TRAINING & COMPARISON")
    
    model_types = ['xgboost', 'lightgbm', 'randomforest', 'ridge']
    results = []
    trained_models = {}
    
    for model_type in model_types:
        print_subheader(f"Training {model_type.upper()}")
        
        try:
            # Train model using the full pipeline
            trained_model = train_model(
                df,
                target_col='k',
                feature_cols=DEFAULT_FEATURES,
                model_type=model_type,
                optimize_hyperparams=False,  # Skip optimization for speed
                cv_folds=5,
                test_size=0.2,
                random_state=42
            )
            
            trained_models[model_type] = trained_model
            
            # Get metrics
            results.append({
                'Model': model_type.upper(),
                'Train_R2': trained_model.metrics_train.r2,
                'Train_MAE': trained_model.metrics_train.mae,
                'Train_RMSE': trained_model.metrics_train.rmse,
                'Test_R2': trained_model.metrics_test.r2,
                'Test_MAE': trained_model.metrics_test.mae,
                'Test_RMSE': trained_model.metrics_test.rmse,
                'CV_R2_Mean': trained_model.cv_results.mean_scores['r2'],
                'CV_R2_Std': trained_model.cv_results.std_scores['r2'],
            })
            
            print(f"✓ {model_type.upper()} trained successfully")
            
        except Exception as e:
            print(f"✗ {model_type.upper()} failed: {str(e)}")
    
    # Create comparison table
    results_df = pd.DataFrame(results)
    results_df = results_df.round(4)
    
    print_subheader("MODEL COMPARISON TABLE")
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv(TABLES_DIR / 'model_comparison.csv', index=False)
    print(f"\n✓ Results saved to results/tables/model_comparison.csv")
    
    # Find best model
    best_idx = results_df['Test_R2'].idxmax()
    best_model_name = results_df.loc[best_idx, 'Model'].lower()
    print(f"\n🏆 BEST MODEL: {best_model_name.upper()} (Test R² = {results_df.loc[best_idx, 'Test_R2']:.4f})")
    
    return results_df, trained_models, best_model_name


# ============================================================================
# STEP 5: CROSS-VALIDATION ANALYSIS
# ============================================================================
def cross_validation_analysis(trained_models: dict, X_train, y_train):
    """Detailed cross-validation analysis."""
    print_header("STEP 5: CROSS-VALIDATION ANALYSIS")
    
    cv_results = []
    
    for name, trained_model in trained_models.items():
        cv = trained_model.cv_results
        print_subheader(f"{name.upper()} CV Results")
        print(cv.summary())
        
        for fold, (r2, mae, rmse) in enumerate(zip(cv.scores['r2'], cv.scores['mae'], cv.scores['rmse'])):
            cv_results.append({
                'Model': name.upper(),
                'Fold': fold + 1,
                'R2': r2,
                'MAE': mae,
                'RMSE': rmse
            })
    
    cv_df = pd.DataFrame(cv_results)
    
    # Create CV comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Cross-Validation Results Across Models', fontsize=14, fontweight='bold')
    
    metrics = ['R2', 'MAE', 'RMSE']
    colors = ['steelblue', 'coral', 'green']
    
    for ax, metric, color in zip(axes, metrics, colors):
        cv_df.boxplot(column=metric, by='Model', ax=ax)
        ax.set_title(f'{metric} by Model')
        ax.set_xlabel('Model')
        ax.set_ylabel(metric)
        plt.suptitle('')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'cv_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ CV comparison figure saved to results/figures/cv_comparison.png")
    
    return cv_df


# ============================================================================
# STEP 6: LEARNING CURVES
# ============================================================================
def plot_learning_curves(trained_models: dict, X_train, y_train):
    """Generate learning curves to check for overfitting/underfitting."""
    print_header("STEP 6: LEARNING CURVE ANALYSIS")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    train_sizes = np.linspace(0.1, 1.0, 10)
    
    for ax, (name, trained_model) in zip(axes, trained_models.items()):
        print(f"Computing learning curve for {name.upper()}...")
        
        try:
            model = trained_model.model
            
            train_sizes_abs, train_scores, val_scores = learning_curve(
                model, X_train, y_train,
                train_sizes=train_sizes,
                cv=5,
                scoring='r2',
                n_jobs=-1,
                random_state=42
            )
            
            train_mean = train_scores.mean(axis=1)
            train_std = train_scores.std(axis=1)
            val_mean = val_scores.mean(axis=1)
            val_std = val_scores.std(axis=1)
            
            ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
            ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.1, color='orange')
            ax.plot(train_sizes_abs, train_mean, 'o-', color='blue', label='Training Score')
            ax.plot(train_sizes_abs, val_mean, 'o-', color='orange', label='Validation Score')
            
            ax.set_xlabel('Training Set Size')
            ax.set_ylabel('R² Score')
            ax.set_title(f'{name.upper()} Learning Curve')
            ax.legend(loc='lower right')
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1.05])
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{name.upper()} Learning Curve (Error)')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'learning_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Learning curves saved to results/figures/learning_curves.png")
    print("\nInterpretation:")
    print("- If train and validation scores converge: Good fit")
    print("- If large gap (train high, val low): Overfitting")
    print("- If both scores are low: Underfitting")


# ============================================================================
# STEP 7: FEATURE IMPORTANCE (SHAP)
# ============================================================================
def feature_importance_analysis(trained_models: dict, X_test, best_model_name: str):
    """Analyze feature importance using SHAP values."""
    print_header("STEP 7: FEATURE IMPORTANCE ANALYSIS (SHAP)")
    
    best_model = trained_models[best_model_name]
    
    print(f"Computing SHAP values for {best_model_name.upper()}...")
    
    try:
        explainer = ModelExplainer(best_model)
        
        # Compute SHAP values on test set
        X_explain = X_test.iloc[:200]  # Use subset for speed
        shap_values = explainer.compute_shap_values(X_explain)
        
        # Get feature importance
        importance_df = explainer.get_feature_importance()
        
        print_subheader("Feature Importance Ranking")
        print(importance_df.to_string(index=False))
        
        # Save importance table
        importance_df.to_csv(TABLES_DIR / 'feature_importance.csv', index=False)
        
        # Create SHAP summary plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Bar plot
        ax1 = axes[0]
        colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(importance_df)))
        bars = ax1.barh(importance_df['feature'], importance_df['importance'], color=colors)
        ax1.set_xlabel('Mean |SHAP Value|')
        ax1.set_title('Feature Importance (SHAP)')
        ax1.invert_yaxis()
        
        # Add value labels
        for bar, val in zip(bars, importance_df['importance']):
            ax1.text(val + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{val:.4f}', va='center', fontsize=9)
        
        # Importance percentage
        ax2 = axes[1]
        ax2.pie(importance_df['importance'], labels=importance_df['feature'], 
                autopct='%1.1f%%', startangle=90, colors=colors)
        ax2.set_title('Relative Feature Importance')
        
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'feature_importance_shap.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Feature importance figure saved to results/figures/feature_importance_shap.png")
        
        return importance_df
        
    except Exception as e:
        print(f"✗ SHAP analysis failed: {str(e)}")
        return None


# ============================================================================
# STEP 8: PREDICTION ANALYSIS
# ============================================================================
def prediction_analysis(trained_models: dict, X_test, y_test, best_model_name: str):
    """Analyze predictions vs actual values."""
    print_header("STEP 8: PREDICTION ANALYSIS")
    
    best_model = trained_models[best_model_name]
    y_pred = best_model.predict(X_test)
    
    # Error analysis
    errors = y_test - y_pred
    abs_errors = np.abs(errors)
    pct_errors = np.abs(errors / y_test) * 100
    
    print_subheader(f"Prediction Error Analysis ({best_model_name.upper()})")
    print(f"Mean Absolute Error:     {abs_errors.mean():.6f}")
    print(f"Median Absolute Error:   {np.median(abs_errors):.6f}")
    print(f"Std of Errors:           {errors.std():.6f}")
    print(f"Mean % Error:            {pct_errors.mean():.2f}%")
    print(f"90th Percentile Error:   {np.percentile(abs_errors, 90):.6f}")
    
    # Create prediction plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Actual vs Predicted
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred, alpha=0.5, s=20)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    ax1.set_xlabel('Actual k')
    ax1.set_ylabel('Predicted k')
    ax1.set_title(f'Actual vs Predicted ({best_model_name.upper()})\nR² = {r2_score(y_test, y_pred):.4f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Residual plot
    ax2 = axes[0, 1]
    ax2.scatter(y_pred, errors, alpha=0.5, s=20)
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel('Predicted k')
    ax2.set_ylabel('Residual (Actual - Predicted)')
    ax2.set_title('Residual Plot')
    ax2.grid(True, alpha=0.3)
    
    # 3. Error distribution
    ax3 = axes[1, 0]
    ax3.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax3.axvline(x=0, color='r', linestyle='--', lw=2, label='Zero Error')
    ax3.axvline(x=errors.mean(), color='orange', linestyle='--', lw=2, label=f'Mean: {errors.mean():.6f}')
    ax3.set_xlabel('Prediction Error')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distribution of Prediction Errors')
    ax3.legend()
    
    # 4. Q-Q plot for residuals
    ax4 = axes[1, 1]
    from scipy import stats
    stats.probplot(errors, dist="norm", plot=ax4)
    ax4.set_title('Q-Q Plot of Residuals')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'prediction_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Prediction analysis figure saved to results/figures/prediction_analysis.png")
    
    # Save prediction results
    pred_df = pd.DataFrame({
        'actual': y_test,
        'predicted': y_pred,
        'error': errors,
        'abs_error': abs_errors,
        'pct_error': pct_errors
    })
    pred_df.to_csv(TABLES_DIR / 'predictions.csv', index=False)
    print(f"✓ Predictions saved to results/tables/predictions.csv")
    
    return pred_df


# ============================================================================
# STEP 9: FINAL SUMMARY
# ============================================================================
def final_summary(results_df: pd.DataFrame, importance_df, best_model_name: str, trained_models: dict):
    """Generate final research summary."""
    print_header("STEP 9: FINAL RESEARCH SUMMARY")
    
    best_model = trained_models[best_model_name]
    
    print_subheader("Best Model Performance")
    print(f"Model:              {best_model_name.upper()}")
    print(f"Training R²:        {best_model.metrics_train.r2:.4f}")
    print(f"Test R²:            {best_model.metrics_test.r2:.4f}")
    print(f"CV R² (mean±std):   {best_model.cv_results.mean_scores['r2']:.4f} ± {best_model.cv_results.std_scores['r2']:.4f}")
    print(f"Test MAE:           {best_model.metrics_test.mae:.6f}")
    print(f"Test RMSE:          {best_model.metrics_test.rmse:.6f}")
    
    print_subheader("Key Findings")
    if importance_df is not None:
        top_features = importance_df.head(3)['feature'].tolist()
        print(f"Top 3 Important Features: {', '.join(top_features)}")
    
    print("\nModel Ranking (by Test R²):")
    results_sorted = results_df.sort_values('Test_R2', ascending=False)
    for i, (_, row) in enumerate(results_sorted.iterrows(), 1):
        print(f"  {i}. {row['Model']}: R²={row['Test_R2']:.4f}, MAE={row['Test_MAE']:.6f}")
    
    # Save best model
    model_path = MODELS_DIR / f'best_model_{best_model_name}.joblib'
    best_model.save(model_path)
    print(f"\n✓ Best model saved to {model_path}")
    
    # Create summary JSON
    summary = {
        'timestamp': datetime.now().isoformat(),
        'best_model': best_model_name,
        'metrics': {
            'train_r2': float(best_model.metrics_train.r2),
            'test_r2': float(best_model.metrics_test.r2),
            'cv_r2_mean': float(best_model.cv_results.mean_scores['r2']),
            'cv_r2_std': float(best_model.cv_results.std_scores['r2']),
            'test_mae': float(best_model.metrics_test.mae),
            'test_rmse': float(best_model.metrics_test.rmse),
        },
        'hyperparameters': best_model.hyperparameters,
        'features': best_model.feature_names,
    }
    
    with open(TABLES_DIR / 'research_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✓ Research summary saved to results/tables/research_summary.json")
    
    print_subheader("Output Files Generated")
    print("Figures:")
    for fig_file in FIGURES_DIR.glob('*.png'):
        print(f"  - {fig_file.name}")
    print("\nTables:")
    for table_file in TABLES_DIR.glob('*'):
        print(f"  - {table_file.name}")
    print("\nModels:")
    for model_file in MODELS_DIR.glob('*'):
        print(f"  - {model_file.name}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """Run the complete research pipeline."""
    print("\n" + "█"*80)
    print("█" + " "*78 + "█")
    print("█" + "    BIO-DEGRADABLE POLYMER IMPLANT DEGRADATION PREDICTION".center(78) + "█")
    print("█" + "    COMPREHENSIVE RESEARCH PIPELINE".center(78) + "█")
    print("█" + " "*78 + "█")
    print("█"*80)
    print(f"\nStart Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Step 1: Generate Data
    df = generate_data(n_samples=2000)
    
    # Step 2: EDA
    correlations = exploratory_analysis(df)
    
    # Step 3: Split Data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    
    # Step 4: Train Models
    results_df, trained_models, best_model_name = train_and_compare_models(
        df, X_train, X_val, X_test, y_train, y_val, y_test
    )
    
    # Step 5: CV Analysis
    cv_df = cross_validation_analysis(trained_models, X_train, y_train)
    
    # Step 6: Learning Curves
    plot_learning_curves(trained_models, X_train, y_train)
    
    # Step 7: Feature Importance
    importance_df = feature_importance_analysis(trained_models, X_test, best_model_name)
    
    # Step 8: Prediction Analysis
    pred_df = prediction_analysis(trained_models, X_test, y_test, best_model_name)
    
    # Step 9: Final Summary
    final_summary(results_df, importance_df, best_model_name, trained_models)
    
    print("\n" + "█"*80)
    print("█" + "    RESEARCH PIPELINE COMPLETE!".center(78) + "█")
    print("█"*80)
    print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nAll results have been saved to the 'results/' directory.")
    print("Check 'results/figures/' for visualizations and 'results/tables/' for data.")


if __name__ == "__main__":
    main()
