"""
Streamlit Dashboard for Polymer Degradation Prediction

Interactive web application for predicting degradation rates of
biodegradable polymers (PLA, PLGA, PCL).

Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.synthetic_data import degradation_model
from src.molecular_descriptors import get_polymer_descriptors, compute_hydrophilicity_score

# ============================================================================
# Page Configuration
# ============================================================================

st.set_page_config(
    page_title="Polymer Degradation Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .info-box {
        background-color: #e8f4f8;
        border-left: 4px solid #1f77b4;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Header
# ============================================================================

st.markdown('<p class="main-header">🧬 Biodegradable Polymer Degradation Predictor</p>', 
            unsafe_allow_html=True)

st.markdown("""
This tool predicts the hydrolytic degradation kinetics of biodegradable polyesters 
(PLA, PLGA, PCL) based on material properties and environmental conditions.
""")

# ============================================================================
# Sidebar - Input Parameters
# ============================================================================

st.sidebar.header("🔧 Material Parameters")

# Polymer type selection
polymer_type = st.sidebar.selectbox(
    "Polymer Type",
    ["PLA", "PLGA", "PCL", "PGA"],
    help="Select the polymer type"
)

# LA ratio for PLGA
if polymer_type == "PLGA":
    la_ratio = st.sidebar.slider(
        "LA:GA Ratio (%LA)",
        min_value=0, max_value=100, value=50,
        help="Lactic acid percentage in PLGA copolymer"
    )
else:
    la_ratio = 0 if polymer_type == "PGA" else 100 if polymer_type == "PLA" else None

# Material properties
st.sidebar.subheader("Material Properties")

crystallinity = st.sidebar.slider(
    "Crystallinity (%)",
    min_value=0, max_value=70, value=30,
    help="Percent crystallinity of the polymer"
)

mw = st.sidebar.slider(
    "Molecular Weight (kDa)",
    min_value=10, max_value=500, value=100,
    help="Weight-average molecular weight"
)

porosity = st.sidebar.slider(
    "Porosity (%)",
    min_value=0, max_value=95, value=20,
    help="Porosity of the sample/scaffold"
)

# Environmental conditions
st.sidebar.subheader("Environment")

temperature = st.sidebar.slider(
    "Temperature (°C)",
    min_value=25, max_value=45, value=37,
    help="Incubation temperature"
)

ph = st.sidebar.slider(
    "pH",
    min_value=5.0, max_value=9.0, value=7.4, step=0.1,
    help="pH of the degradation medium"
)

# Time range
st.sidebar.subheader("Simulation")
max_time = st.sidebar.slider(
    "Simulation Time (days)",
    min_value=30, max_value=730, value=365,
    help="Maximum time for degradation simulation"
)

# ============================================================================
# Prediction Logic
# ============================================================================

def predict_degradation(polymer_type, crystallinity, mw, ph, temperature, porosity, la_ratio):
    """
    Predict degradation rate constant based on input parameters.
    Uses the physically-motivated model from the research.
    """
    # Get molecular descriptors
    mol_desc = get_polymer_descriptors(polymer_type, la_ratio)
    
    # Compute hydrophilicity
    hydrophilicity = compute_hydrophilicity_score(
        mol_desc.get('monomer_logP', 0),
        mol_desc.get('monomer_tpsa', 50),
        mol_desc.get('monomer_hbd', 1),
        mol_desc.get('monomer_hba', 3)
    )
    
    # Degradation rate model coefficients
    a0 = -4.5  # baseline
    a1 = 0.8   # hydrophilicity effect
    a2 = 2.5   # amorphous fraction effect
    a3 = -50.0 # MW effect
    a4 = 0.5   # temperature effect
    a5 = 0.3   # pH effect
    
    # Compute log(k)
    amorphous_frac = 1 - crystallinity / 100.0
    log_k = a0
    log_k += a1 * hydrophilicity
    log_k += a2 * amorphous_frac
    log_k += a3 / max(mw, 1.0)
    log_k += a4 * (temperature - 37) / 10.0
    log_k += a5 * abs(7.4 - ph)
    
    # Porosity effect
    if porosity > 0:
        log_k += 0.5 * np.log1p(porosity / 50.0)
    
    k = np.clip(np.exp(log_k), 1e-6, 1.0)
    
    # Asymptotic mass loss
    A = 1.0 - 0.3 * (crystallinity / 100.0)
    if polymer_type == 'PCL':
        A *= 0.9
    A = np.clip(A, 0.3, 1.0)
    
    return k, A, hydrophilicity, mol_desc

# ============================================================================
# Main Content
# ============================================================================

# Run prediction
k, A, hydrophilicity, mol_desc = predict_degradation(
    polymer_type, crystallinity, mw, ph, temperature, porosity, la_ratio
)

# Generate degradation curve
time_points = np.linspace(0, max_time, 200)
mass_loss = degradation_model(time_points, k, A) * 100

# Half-life calculation
half_life = np.log(2) / k if k > 0 else np.inf

# Time to 90% degradation
t90 = -np.log(1 - 0.9/A) / k if k > 0 and A > 0.9 else np.inf

# ============================================================================
# Results Display
# ============================================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Rate Constant (k)",
        f"{k:.6f} day⁻¹",
        help="First-order degradation rate constant"
    )

with col2:
    if half_life < 365:
        st.metric(
            "Half-Life",
            f"{half_life:.1f} days",
            help="Time for 50% mass loss"
        )
    else:
        st.metric(
            "Half-Life",
            f"{half_life/365:.1f} years",
            help="Time for 50% mass loss"
        )

with col3:
    if t90 < 365:
        st.metric(
            "90% Degradation Time",
            f"{t90:.0f} days",
            help="Time to reach 90% of maximum mass loss"
        )
    elif t90 < np.inf:
        st.metric(
            "90% Degradation Time",
            f"{t90/365:.1f} years",
            help="Time to reach 90% of maximum mass loss"
        )
    else:
        st.metric("90% Degradation Time", "N/A")

# ============================================================================
# Degradation Curve Plot
# ============================================================================

st.subheader("📈 Predicted Degradation Curve")

fig = go.Figure()

# Main curve
fig.add_trace(go.Scatter(
    x=time_points,
    y=mass_loss,
    mode='lines',
    name=f'{polymer_type}',
    line=dict(color='#1f77b4', width=3)
))

# Add uncertainty band (simulated)
noise_factor = 0.1
lower = mass_loss * (1 - noise_factor)
upper = np.minimum(mass_loss * (1 + noise_factor), 100)

fig.add_trace(go.Scatter(
    x=np.concatenate([time_points, time_points[::-1]]),
    y=np.concatenate([upper, lower[::-1]]),
    fill='toself',
    fillcolor='rgba(31, 119, 180, 0.2)',
    line=dict(color='rgba(255,255,255,0)'),
    name='Uncertainty (±10%)'
))

# Add markers for key timepoints
markers_x = [half_life] if half_life < max_time else []
markers_y = [50] if half_life < max_time else []

if markers_x:
    fig.add_trace(go.Scatter(
        x=markers_x,
        y=markers_y,
        mode='markers',
        name='Half-life',
        marker=dict(size=12, color='red', symbol='star')
    ))

fig.update_layout(
    xaxis_title='Time (days)',
    yaxis_title='Mass Loss (%)',
    yaxis_range=[0, 100],
    xaxis_range=[0, max_time],
    legend=dict(x=0.7, y=0.3),
    height=500,
    template='plotly_white'
)

st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# Comparison with Different Conditions
# ============================================================================

st.subheader("🔬 Sensitivity Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Effect of Crystallinity**")
    
    cryst_values = [10, 30, 50, 70]
    fig_cryst = go.Figure()
    
    for c in cryst_values:
        k_c, A_c, _, _ = predict_degradation(polymer_type, c, mw, ph, temperature, porosity, la_ratio)
        ml_c = degradation_model(time_points, k_c, A_c) * 100
        fig_cryst.add_trace(go.Scatter(
            x=time_points, y=ml_c,
            mode='lines', name=f'{c}%'
        ))
    
    fig_cryst.update_layout(
        xaxis_title='Time (days)',
        yaxis_title='Mass Loss (%)',
        yaxis_range=[0, 100],
        height=350,
        template='plotly_white'
    )
    st.plotly_chart(fig_cryst, use_container_width=True)

with col2:
    st.markdown("**Effect of Molecular Weight**")
    
    mw_values = [50, 100, 200, 400]
    fig_mw = go.Figure()
    
    for m in mw_values:
        k_m, A_m, _, _ = predict_degradation(polymer_type, crystallinity, m, ph, temperature, porosity, la_ratio)
        ml_m = degradation_model(time_points, k_m, A_m) * 100
        fig_mw.add_trace(go.Scatter(
            x=time_points, y=ml_m,
            mode='lines', name=f'{m} kDa'
        ))
    
    fig_mw.update_layout(
        xaxis_title='Time (days)',
        yaxis_title='Mass Loss (%)',
        yaxis_range=[0, 100],
        height=350,
        template='plotly_white'
    )
    st.plotly_chart(fig_mw, use_container_width=True)

# ============================================================================
# Material Properties Summary
# ============================================================================

st.subheader("📋 Material Summary")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Input Parameters**")
    params_df = pd.DataFrame({
        'Parameter': ['Polymer Type', 'Crystallinity', 'Molecular Weight', 
                     'Porosity', 'Temperature', 'pH'],
        'Value': [
            polymer_type + (f" ({la_ratio}:{100-la_ratio})" if polymer_type == "PLGA" else ""),
            f"{crystallinity}%",
            f"{mw} kDa",
            f"{porosity}%",
            f"{temperature}°C",
            f"{ph}"
        ]
    })
    st.table(params_df)

with col2:
    st.markdown("**Computed Properties**")
    props_df = pd.DataFrame({
        'Property': ['Hydrophilicity Score', 'Monomer LogP', 'Monomer TPSA',
                    'Max Mass Loss (A)', 'Rate Constant (k)'],
        'Value': [
            f"{hydrophilicity:.3f}",
            f"{mol_desc.get('monomer_logP', 'N/A'):.2f}" if mol_desc.get('monomer_logP') else 'N/A',
            f"{mol_desc.get('monomer_tpsa', 'N/A'):.1f}" if mol_desc.get('monomer_tpsa') else 'N/A',
            f"{A:.3f}",
            f"{k:.6f} day⁻¹"
        ]
    })
    st.table(props_df)

# ============================================================================
# Polymer Comparison
# ============================================================================

st.subheader("🧪 Polymer Type Comparison")

comparison_data = []
for pt in ['PLA', 'PLGA', 'PCL', 'PGA']:
    la = 50 if pt == 'PLGA' else (100 if pt == 'PLA' else 0)
    k_pt, A_pt, h_pt, _ = predict_degradation(pt, crystallinity, mw, ph, temperature, porosity, la)
    hl_pt = np.log(2) / k_pt if k_pt > 0 else np.inf
    comparison_data.append({
        'Polymer': pt,
        'Rate Constant (day⁻¹)': f"{k_pt:.6f}",
        'Half-Life (days)': f"{hl_pt:.1f}" if hl_pt < 1000 else ">1000",
        'Hydrophilicity': f"{h_pt:.3f}",
        'Max Mass Loss (%)': f"{A_pt*100:.1f}"
    })

comparison_df = pd.DataFrame(comparison_data)
st.table(comparison_df)

# ============================================================================
# Footer
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.8rem;'>
    <p>Polymer Degradation Predictor v1.0 | Based on physically-motivated ML models</p>
    <p>For research purposes only. Validate predictions with experimental data.</p>
</div>
""", unsafe_allow_html=True)
