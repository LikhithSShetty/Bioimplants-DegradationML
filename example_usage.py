"""
Example: How to Use the Bio-Implants Degradation Prediction System
====================================================================

This script demonstrates how to:
1. Load the trained model
2. Make predictions for custom polymer samples
3. Generate degradation curves
4. Visualize results
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add project to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.synthetic_data import degradation_model
from src.molecular_descriptors import get_polymer_descriptors, compute_hydrophilicity_score
import joblib


# ============================================================================
# EXAMPLE 1: Load Model and Make Predictions
# ============================================================================

print("="*70)
print("EXAMPLE 1: Loading Model and Making Predictions")
print("="*70)

# Load the trained model
model_path = PROJECT_ROOT / "models" / "final" / "best_model_xgboost.joblib"
model_data = joblib.load(model_path)
model = model_data['model']
feature_names = model_data['feature_names']

print(f"✓ Model loaded from: {model_path}")
print(f"✓ Features used: {feature_names}")

# Define a custom polymer sample
sample_data = {
    'polymer_type': 'PLGA',
    'crystallinity_pct': 25.0,
    'Mw_kDa': 80.0,
    'pH': 7.4,
    'temperature_C': 37.0,
    'porosity_pct': 30.0,
    'LA_ratio': 50.0,  # 50:50 PLGA
}

print(f"\n📋 Sample Properties:")
for key, value in sample_data.items():
    print(f"   {key}: {value}")

# Compute molecular descriptors
mol_desc = get_polymer_descriptors(sample_data['polymer_type'], sample_data['LA_ratio'])
hydrophilicity = compute_hydrophilicity_score(
    mol_desc['monomer_logP'],
    mol_desc['monomer_tpsa'],
    mol_desc['monomer_hbd'],
    mol_desc['monomer_hba']
)

# Prepare features for prediction
features = {
    'crystallinity_pct': sample_data['crystallinity_pct'],
    'Mw_kDa': sample_data['Mw_kDa'],
    'pH': sample_data['pH'],
    'temperature_C': sample_data['temperature_C'],
    'porosity_pct': sample_data['porosity_pct'],
    'LA_ratio': sample_data['LA_ratio'],
    'monomer_logP': mol_desc['monomer_logP'],
    'monomer_tpsa': mol_desc['monomer_tpsa'],
    'hydrophilicity_score': hydrophilicity,
    'ester_density': mol_desc['ester_density'],
}

# Create DataFrame for prediction
X = pd.DataFrame([features])

# Make prediction (model predicts log10(k))
log_k_pred = model.predict(X)[0]
k_pred = 10 ** log_k_pred

# Calculate half-life
half_life_days = np.log(2) / k_pred
half_life_months = half_life_days / 30.0

print(f"\n🎯 Prediction Results:")
print(f"   Degradation rate constant (k): {k_pred:.6f} day⁻¹")
print(f"   Half-life: {half_life_days:.1f} days ({half_life_months:.1f} months)")


# ============================================================================
# EXAMPLE 2: Generate Full Degradation Curve
# ============================================================================

print("\n" + "="*70)
print("EXAMPLE 2: Generating Degradation Curve Over Time")
print("="*70)

# Time points (0 to 365 days)
time_days = np.linspace(0, 365, 100)

# Estimate asymptotic mass loss (A)
A = 1.0 - 0.3 * (sample_data['crystallinity_pct'] / 100.0)

# Generate degradation curve
mass_loss_fraction = degradation_model(time_days, k_pred, A)
mass_loss_percent = mass_loss_fraction * 100

print(f"\n📊 Degradation Over Time:")
print(f"   At 30 days:  {mass_loss_percent[np.argmin(np.abs(time_days - 30))]:.1f}% mass loss")
print(f"   At 90 days:  {mass_loss_percent[np.argmin(np.abs(time_days - 90))]:.1f}% mass loss")
print(f"   At 180 days: {mass_loss_percent[np.argmin(np.abs(time_days - 180))]:.1f}% mass loss")
print(f"   At 365 days: {mass_loss_percent[np.argmin(np.abs(time_days - 365))]:.1f}% mass loss")


# ============================================================================
# EXAMPLE 3: Compare Multiple Polymer Types
# ============================================================================

print("\n" + "="*70)
print("EXAMPLE 3: Comparing Different Polymer Types")
print("="*70)

# Define samples for comparison (same conditions, different polymers)
polymer_samples = [
    {'name': 'PLA', 'crystallinity': 40, 'Mw': 100, 'LA_ratio': 100},
    {'name': 'PLGA 50:50', 'crystallinity': 20, 'Mw': 100, 'LA_ratio': 50},
    {'name': 'PLGA 75:25', 'crystallinity': 30, 'Mw': 100, 'LA_ratio': 75},
    {'name': 'PCL', 'crystallinity': 50, 'Mw': 100, 'LA_ratio': 0},
]

print("\nDegradation Rate Comparison (at pH 7.4, 37°C, 30% porosity):")
print("-" * 70)

results = []
for sample in polymer_samples:
    # Get descriptors
    mol_desc = get_polymer_descriptors(sample['name'].split()[0], sample['LA_ratio'])
    hydro = compute_hydrophilicity_score(
        mol_desc['monomer_logP'], mol_desc['monomer_tpsa'],
        mol_desc['monomer_hbd'], mol_desc['monomer_hba']
    )
    
    # Prepare features
    X = pd.DataFrame([{
        'crystallinity_pct': sample['crystallinity'],
        'Mw_kDa': sample['Mw'],
        'pH': 7.4,
        'temperature_C': 37.0,
        'porosity_pct': 30.0,
        'LA_ratio': sample['LA_ratio'],
        'monomer_logP': mol_desc['monomer_logP'],
        'monomer_tpsa': mol_desc['monomer_tpsa'],
        'hydrophilicity_score': hydro,
        'ester_density': mol_desc['ester_density'],
    }])
    
    # Predict
    log_k = model.predict(X)[0]
    k = 10 ** log_k
    half_life = np.log(2) / k
    
    results.append({'name': sample['name'], 'k': k, 'half_life': half_life})
    print(f"{sample['name']:15s} | k = {k:.6f} day⁻¹ | Half-life = {half_life:.1f} days")

print("-" * 70)


# ============================================================================
# EXAMPLE 4: Visualize Results
# ============================================================================

print("\n" + "="*70)
print("EXAMPLE 4: Creating Visualization")
print("="*70)

# Create figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Degradation curves for different polymers
for result in results:
    # Recalculate curve for each
    sample = [s for s in polymer_samples if s['name'] == result['name']][0]
    A = 1.0 - 0.3 * (sample['crystallinity'] / 100.0)
    mass_loss = degradation_model(time_days, result['k'], A) * 100
    ax1.plot(time_days, mass_loss, linewidth=2, label=result['name'])

ax1.set_xlabel('Time (days)', fontsize=12)
ax1.set_ylabel('Mass Loss (%)', fontsize=12)
ax1.set_title('Predicted Degradation Curves', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 365)
ax1.set_ylim(0, 100)

# Plot 2: Half-life comparison
names = [r['name'] for r in results]
half_lives = [r['half_life'] for r in results]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

bars = ax2.bar(names, half_lives, color=colors, alpha=0.7, edgecolor='black')
ax2.set_ylabel('Half-life (days)', fontsize=12)
ax2.set_title('Degradation Half-life Comparison', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, hl in zip(bars, half_lives):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{hl:.1f}d', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()

# Save figure
output_path = PROJECT_ROOT / 'results' / 'figures' / 'example_predictions.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Figure saved to: {output_path}")

plt.show()


# ============================================================================
# EXAMPLE 5: Sensitivity Analysis
# ============================================================================

print("\n" + "="*70)
print("EXAMPLE 5: Sensitivity Analysis - Effect of Crystallinity")
print("="*70)

# Vary crystallinity from 0 to 70%
crystallinity_range = np.linspace(0, 70, 15)
k_values = []

base_sample = {
    'Mw_kDa': 100,
    'pH': 7.4,
    'temperature_C': 37.0,
    'porosity_pct': 30.0,
    'LA_ratio': 50.0,
}

for cryst in crystallinity_range:
    mol_desc = get_polymer_descriptors('PLGA', 50)
    hydro = compute_hydrophilicity_score(
        mol_desc['monomer_logP'], mol_desc['monomer_tpsa'],
        mol_desc['monomer_hbd'], mol_desc['monomer_hba']
    )
    
    X = pd.DataFrame([{
        'crystallinity_pct': cryst,
        **base_sample,
        'monomer_logP': mol_desc['monomer_logP'],
        'monomer_tpsa': mol_desc['monomer_tpsa'],
        'hydrophilicity_score': hydro,
        'ester_density': mol_desc['ester_density'],
    }])
    
    log_k = model.predict(X)[0]
    k_values.append(10 ** log_k)

print("\nCrystallinity Effect on Degradation Rate (PLGA 50:50):")
print("-" * 50)
for cryst, k in zip(crystallinity_range[::3], k_values[::3]):  # Show every 3rd value
    half_life = np.log(2) / k
    print(f"  {cryst:5.1f}% crystallinity → k = {k:.6f} → t½ = {half_life:.1f} days")

print("\n" + "="*70)
print("✅ ALL EXAMPLES COMPLETED!")
print("="*70)
print("\nKey Takeaways:")
print("1. Model predicts degradation rate constant (k)")
print("2. Lower crystallinity → faster degradation")
print("3. PLGA degrades faster than PLA or PCL")
print("4. Use the Streamlit dashboard for interactive exploration")
print("5. Modify this script for your specific research needs")
