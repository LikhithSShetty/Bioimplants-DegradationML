"""
Unified ML Pipeline - Bio-Implants Polymer Degradation Prediction
==================================================================

Interactive Streamlit application for the complete machine learning workflow
to predict degradation rates of biodegradable polymer implants.

Pipeline Steps:
    1. DATA GENERATION    - Generate synthetic data with noise controls
    2. MODEL TRAINING     - Train XGBoost/LightGBM with real-time progress
    3. MODEL TESTING      - Evaluate under different conditions
    4. PREDICTION & XAI   - Make predictions with SHAP explanations

Usage:
    streamlit run unified_pipeline.py

Author: Likhith S
Version: 1.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import io
import sys
from contextlib import redirect_stdout
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Bio-Implants ML Pipeline",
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
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .step-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2ca02c;
        padding: 0.5rem;
        background: linear-gradient(90deg, rgba(44,160,44,0.1) 0%, rgba(44,160,44,0) 100%);
        border-left: 4px solid #2ca02c;
        margin: 1rem 0;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .success-box {
        background: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 1rem;
        border-radius: 0.5rem;
        color: #155724;
    }
    .info-box {
        background: #cce5ff;
        border: 1px solid #b8daff;
        padding: 1rem;
        border-radius: 0.5rem;
        color: #004085;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# INITIALIZATION & SESSION STATE
# ============================================================================

def init_session_state():
    """Initialize all session state variables"""
    defaults = {
        'current_step': 1,
        'data_generated': False,
        'model_trained': False,
        'model_tested': False,
        'df': None,
        'model': None,
        'feature_names': None,
        'training_metrics': None,
        'test_metrics': None,
        'shap_values': None,
        'training_log': [],
        'X_train': None,
        'X_test': None,
        'y_train': None,
        'y_test': None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()


# ============================================================================
# SIDEBAR - PIPELINE PROGRESS
# ============================================================================

st.sidebar.markdown("## 🧬 ML Pipeline Progress")
st.sidebar.markdown("---")

steps = [
    ("📊", "Data Generation", st.session_state.data_generated),
    ("🎯", "Model Training", st.session_state.model_trained),
    ("🧪", "Model Testing", st.session_state.model_tested),
    ("🔮", "Prediction & XAI", st.session_state.model_tested),
]

for i, (icon, name, completed) in enumerate(steps, 1):
    status = "✅" if completed else ("🔄" if i == st.session_state.current_step else "⬜")
    st.sidebar.markdown(f"{status} **Step {i}:** {icon} {name}")

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Actions")

if st.sidebar.button("🔄 Reset Pipeline", use_container_width=True):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("""
This unified pipeline demonstrates the complete ML workflow for 
predicting biodegradable polymer degradation rates.

All 4 steps in ONE interface!
""")


# ============================================================================
# MAIN CONTENT - TABS
# ============================================================================

st.markdown('<div class="main-header">🧬 Bio-Implants ML Pipeline</div>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center;">Complete ML workflow: Data → Train → Test → Predict</p>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Data Generation", 
    "🎯 2. Model Training", 
    "🧪 3. Model Testing",
    "🔮 4. Prediction & XAI"
])


# ============================================================================
# TAB 1: DATA GENERATION
# ============================================================================

with tab1:
    st.markdown('<div class="step-header">Step 1: Generate Synthetic Training Data</div>', unsafe_allow_html=True)
    
    st.markdown("""
    Generate synthetic polymer degradation data with **realistic noise** to simulate
    experimental variability. This uses:
    - **Latin Hypercube Sampling (LHS)** for efficient parameter space coverage
    - **Parameter noise** to simulate material batch variation
    - **Measurement noise** to simulate experimental error
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Data Parameters")
        n_samples = st.slider("Number of Samples", 100, 5000, 1000, 100,
                              help="More samples = better model, but slower training")
        
        param_noise = st.slider("Parameter Noise (%)", 0, 30, 15,
                                help="Simulates batch-to-batch material variation")
        
        meas_noise = st.slider("Measurement Noise (%)", 0, 10, 2,
                               help="Simulates experimental measurement error")
        
        seed = st.number_input("Random Seed", 0, 9999, 42,
                               help="For reproducible results")
    
    with col2:
        st.markdown("### 🧪 Polymer Types")
        st.markdown("""
        The dataset will include these biodegradable polymers:
        - **PLA** (Polylactic Acid)
        - **PGA** (Polyglycolic Acid)  
        - **PLGA** (Poly lactic-co-glycolic Acid)
        - **PCL** (Polycaprolactone)
        - **PHB** (Polyhydroxybutyrate)
        """)
        
        st.markdown("### 📐 Parameter Ranges")
        st.markdown("""
        | Parameter | Range |
        |-----------|-------|
        | Crystallinity | 0-70% |
        | Molecular Weight | 10-200 kDa |
        | Temperature | 25-45°C |
        | pH | 6.5-8.0 |
        | Porosity | 0-80% |
        """)
    
    st.markdown("---")
    
    if st.button("🚀 Generate Data", type="primary", use_container_width=True):
        with st.spinner("Generating synthetic data with noise..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Import here to show we're using the actual modules
            from src.synthetic_data import generate_synthetic_dataset
            
            status_text.text("🔧 Initializing Latin Hypercube Sampler...")
            progress_bar.progress(10)
            time.sleep(0.3)
            
            status_text.text(f"📊 Generating {n_samples} samples with {param_noise}% parameter noise...")
            progress_bar.progress(30)
            
            # Generate data with custom noise levels
            df = generate_synthetic_dataset(
                n_samples=n_samples,
                seed=seed,
                noise_level=param_noise / 100.0,  # Convert percentage
                measurement_noise=meas_noise / 100.0
            )
            
            progress_bar.progress(70)
            status_text.text("🔬 Adding measurement noise and validating...")
            time.sleep(0.3)
            
            progress_bar.progress(100)
            status_text.text("✅ Data generation complete!")
            
            # Store in session state
            st.session_state.df = df
            st.session_state.data_generated = True
            st.session_state.current_step = 2
            
        st.success(f"✅ Generated {len(df)} samples successfully!")
        
        # Show data preview
        st.markdown("### 📊 Data Preview (First 50 rows)")
        st.dataframe(df.head(50), use_container_width=True)
        
        # Download button for full dataset
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download Full Dataset (CSV)",
            csv,
            "synthetic_polymer_data.csv",
            "text/csv",
            key='download-csv'
        )
        
        # Show noise effect
        st.markdown("### 🎯 Noise Effect Demonstration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df, x='k', nbins=50, 
                              title="Distribution of Degradation Rate (k)",
                              color_discrete_sequence=['#1f77b4'])
            fig.update_layout(xaxis_title="k (day⁻¹)", yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(df, x='crystallinity_pct', y='k', color='polymer_type',
                            title="k vs Crystallinity (shows noise spread)",
                            opacity=0.6)
            fig.update_layout(xaxis_title="Crystallinity (%)", yaxis_title="k (day⁻¹)")
            st.plotly_chart(fig, use_container_width=True)
    
    # Show existing data if already generated
    elif st.session_state.data_generated and st.session_state.df is not None:
        st.markdown('<div class="success-box">✅ Data already generated! You can proceed to Training or regenerate.</div>', unsafe_allow_html=True)
        
        df = st.session_state.df
        st.markdown("### 📊 Current Dataset")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Samples", len(df))
        col2.metric("Features", len(df.columns) - 1)
        col3.metric("Polymers", df['polymer_type'].nunique())
        col4.metric("k Range", f"{df['k'].min():.3f} - {df['k'].max():.3f}")
        
        # Show full dataframe with scrolling (display first 50 rows by default)
        st.dataframe(df.head(50), use_container_width=True, height=400)
        st.caption(f"Showing first 50 of {len(df)} samples. Download CSV for complete dataset.")
        
        # Add download button for full dataset
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download Full Dataset (CSV)",
            csv,
            "synthetic_polymer_data.csv",
            "text/csv",
            key='download-existing-csv'
        )


# ============================================================================
# TAB 2: MODEL TRAINING
# ============================================================================

with tab2:
    st.markdown('<div class="step-header">Step 2: Train Machine Learning Model</div>', unsafe_allow_html=True)
    
    if not st.session_state.data_generated:
        st.warning("⚠️ Please generate data in Step 1 first!")
    else:
        st.markdown("""
        Train a gradient boosting model to predict degradation rate (k) from polymer properties.
        Watch the training progress in real-time!
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎛️ Model Configuration")
            
            model_type = st.selectbox("Model Type", 
                                      ["XGBoost", "LightGBM", "Random Forest"],
                                      help="XGBoost typically works best")
            
            n_estimators = st.slider("Number of Trees (Epochs)", 50, 500, 200, 50,
                                     help="More trees = more training iterations shown")
            
            max_depth = st.slider("Max Tree Depth", 3, 15, 6,
                                  help="Deeper trees = more complex patterns")
            
            learning_rate = st.slider("Learning Rate", 0.01, 0.3, 0.1, 0.01,
                                      help="Lower = slower but potentially better")
            
            test_size = st.slider("Test Set Size (%)", 10, 40, 20,
                                  help="Percentage of data held out for testing")
        
        with col2:
            st.markdown("### 📋 Features Used")
            feature_info = {
                'crystallinity_pct': 'Crystal structure percentage',
                'Mw_kDa': 'Molecular weight in kDa',
                'temperature_C': 'Temperature in Celsius',
                'pH': 'Solution pH',
                'porosity_pct': 'Material porosity',
                'hydrophilicity_score': 'Water affinity (0-1)',
                'ester_density': 'Ester bonds per unit'
            }
            
            for feat, desc in feature_info.items():
                st.markdown(f"- **{feat}**: {desc}")
        
        st.markdown("---")
        
        if st.button("🚀 Train Model", type="primary", use_container_width=True):
            df = st.session_state.df
            
            # Prepare features
            feature_cols = ['crystallinity_pct', 'Mw_kDa', 'temperature_C', 'pH', 
                           'porosity_pct', 'hydrophilicity_score', 'ester_density']
            
            X = df[feature_cols].values
            y = df['k'].values
            
            # Train/test split
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size/100, random_state=42
            )
            
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            st.session_state.feature_names = feature_cols
            
            st.markdown("### 🔄 Training Progress")
            
            progress_bar = st.progress(0)
            epoch_display = st.empty()
            metrics_display = st.empty()
            chart_placeholder = st.empty()
            
            # Training logs for live chart
            train_errors = []
            test_errors = []
            epochs = []
            
            if model_type == "XGBoost":
                import xgboost as xgb
                
                # Create DMatrix for eval
                dtrain = xgb.DMatrix(X_train, label=y_train)
                dtest = xgb.DMatrix(X_test, label=y_test)
                
                params = {
                    'objective': 'reg:squarederror',
                    'max_depth': max_depth,
                    'learning_rate': learning_rate,
                    'eval_metric': 'rmse',
                    'verbosity': 0
                }
                
                # Train incrementally to show progress
                evals = [(dtrain, 'train'), (dtest, 'test')]
                evals_result = {}
                
                for i in range(0, n_estimators, 10):
                    model = xgb.train(
                        params,
                        dtrain,
                        num_boost_round=min(i + 10, n_estimators),
                        evals=evals,
                        evals_result=evals_result,
                        verbose_eval=False,
                        xgb_model=model if i > 0 else None
                    )
                    
                    # Update progress
                    progress = min((i + 10) / n_estimators, 1.0)
                    progress_bar.progress(progress)
                    
                    train_rmse = evals_result['train']['rmse'][-1]
                    test_rmse = evals_result['test']['rmse'][-1]
                    
                    train_errors.append(train_rmse)
                    test_errors.append(test_rmse)
                    epochs.append(i + 10)
                    
                    epoch_display.markdown(f"""
                    **Epoch [{i+10}/{n_estimators}]**
                    - Training RMSE: `{train_rmse:.5f}`
                    - Test RMSE: `{test_rmse:.5f}`
                    """)
                    
                    # Update live chart
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=epochs, y=train_errors, name='Train RMSE', 
                                            line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=epochs, y=test_errors, name='Test RMSE',
                                            line=dict(color='red')))
                    fig.update_layout(
                        title="Training Progress (Live)",
                        xaxis_title="Epochs (Trees)",
                        yaxis_title="RMSE",
                        height=300
                    )
                    chart_placeholder.plotly_chart(fig, use_container_width=True)
                    
                    time.sleep(0.05)  # Small delay for visualization (XGBoost is too fast!)
                
                st.session_state.model = model
                
            elif model_type == "LightGBM":
                import lightgbm as lgb
                
                train_data = lgb.Dataset(X_train, label=y_train)
                test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
                
                params = {
                    'objective': 'regression',
                    'metric': 'rmse',
                    'max_depth': max_depth,
                    'learning_rate': learning_rate,
                    'verbosity': -1
                }
                
                evals_result = {}
                
                for i in range(0, n_estimators, 10):
                    model = lgb.train(
                        params,
                        train_data,
                        num_boost_round=min(i + 10, n_estimators),
                        valid_sets=[train_data, test_data],
                        valid_names=['train', 'test'],
                        callbacks=[lgb.record_evaluation(evals_result)],
                        init_model=model if i > 0 else None
                    )
                    
                    progress = min((i + 10) / n_estimators, 1.0)
                    progress_bar.progress(progress)
                    
                    train_rmse = evals_result['train']['rmse'][-1]
                    test_rmse = evals_result['test']['rmse'][-1]
                    
                    train_errors.append(train_rmse)
                    test_errors.append(test_rmse)
                    epochs.append(i + 10)
                    
                    epoch_display.markdown(f"""
                    **Epoch [{i+10}/{n_estimators}]**
                    - Training RMSE: `{train_rmse:.5f}`
                    - Test RMSE: `{test_rmse:.5f}`
                    """)
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=epochs, y=train_errors, name='Train RMSE',
                                            line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=epochs, y=test_errors, name='Test RMSE',
                                            line=dict(color='red')))
                    fig.update_layout(title="Training Progress (Live)",
                                     xaxis_title="Epochs", yaxis_title="RMSE", height=300)
                    chart_placeholder.plotly_chart(fig, use_container_width=True)
                    
                    time.sleep(0.1)
                
                st.session_state.model = model
                
            else:  # Random Forest
                from sklearn.ensemble import RandomForestRegressor
                from sklearn.metrics import mean_squared_error
                
                for i in range(10, n_estimators + 1, 10):
                    model = RandomForestRegressor(
                        n_estimators=i,
                        max_depth=max_depth,
                        random_state=42,
                        n_jobs=-1
                    )
                    model.fit(X_train, y_train)
                    
                    progress = i / n_estimators
                    progress_bar.progress(progress)
                    
                    train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
                    test_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
                    
                    train_errors.append(train_rmse)
                    test_errors.append(test_rmse)
                    epochs.append(i)
                    
                    epoch_display.markdown(f"""
                    **Trees [{i}/{n_estimators}]**
                    - Training RMSE: `{train_rmse:.5f}`
                    - Test RMSE: `{test_rmse:.5f}`
                    """)
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=epochs, y=train_errors, name='Train RMSE',
                                            line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=epochs, y=test_errors, name='Test RMSE',
                                            line=dict(color='red')))
                    fig.update_layout(title="Training Progress (Live)",
                                     xaxis_title="Trees", yaxis_title="RMSE", height=300)
                    chart_placeholder.plotly_chart(fig, use_container_width=True)
                
                st.session_state.model = model
            
            # Store training info
            st.session_state.model_trained = True
            st.session_state.current_step = 3
            st.session_state.training_metrics = {
                'final_train_rmse': train_errors[-1],
                'final_test_rmse': test_errors[-1],
                'epochs': epochs,
                'train_errors': train_errors,
                'test_errors': test_errors,
                'model_type': model_type
            }
            
            st.success(f"✅ Model trained successfully! Final Test RMSE: {test_errors[-1]:.5f}")
        
        # Show existing model info
        elif st.session_state.model_trained:
            st.markdown('<div class="success-box">✅ Model already trained! You can proceed to Testing or retrain.</div>', unsafe_allow_html=True)
            
            metrics = st.session_state.training_metrics
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Model Type", metrics['model_type'])
            col2.metric("Final Train RMSE", f"{metrics['final_train_rmse']:.5f}")
            col3.metric("Final Test RMSE", f"{metrics['final_test_rmse']:.5f}")
            
            # Show training curve
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=metrics['epochs'], y=metrics['train_errors'], 
                                    name='Train RMSE', line=dict(color='blue')))
            fig.add_trace(go.Scatter(x=metrics['epochs'], y=metrics['test_errors'],
                                    name='Test RMSE', line=dict(color='red')))
            fig.update_layout(title="Training History", xaxis_title="Epochs", yaxis_title="RMSE")
            st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# TAB 3: MODEL TESTING
# ============================================================================

with tab3:
    st.markdown('<div class="step-header">Step 3: Test Model Under Different Conditions</div>', unsafe_allow_html=True)
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Please train a model in Step 2 first!")
    else:
        st.markdown("""
        Test how the model performs under various conditions and evaluate its reliability.
        """)
        
        model = st.session_state.model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        X_train = st.session_state.X_train
        y_train = st.session_state.y_train
        feature_names = st.session_state.feature_names
        model_type = st.session_state.training_metrics['model_type']
        
        # Make predictions
        if model_type == "XGBoost":
            import xgboost as xgb
            y_pred_test = model.predict(xgb.DMatrix(X_test))
            y_pred_train = model.predict(xgb.DMatrix(X_train))
        elif model_type == "LightGBM":
            y_pred_test = model.predict(X_test)
            y_pred_train = model.predict(X_train)
        else:
            y_pred_test = model.predict(X_test)
            y_pred_train = model.predict(X_train)
        
        from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
        
        # Calculate metrics
        r2_test = r2_score(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)
        mae_test = mean_absolute_error(y_test, y_pred_test)
        rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        st.markdown("### 📊 Overall Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Train R²", f"{r2_train:.4f}")
        col2.metric("Test R²", f"{r2_test:.4f}", delta=f"{r2_test - r2_train:.4f}")
        col3.metric("Test MAE", f"{mae_test:.5f}")
        col4.metric("Test RMSE", f"{rmse_test:.5f}")
        
        st.markdown("---")
        
        # Prediction vs Actual plot
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎯 Predicted vs Actual")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_test, y=y_pred_test, mode='markers',
                                    name='Test Data', opacity=0.6))
            fig.add_trace(go.Scatter(x=[y_test.min(), y_test.max()],
                                    y=[y_test.min(), y_test.max()],
                                    mode='lines', name='Perfect Prediction',
                                    line=dict(color='red', dash='dash')))
            fig.update_layout(xaxis_title="Actual k", yaxis_title="Predicted k",
                             height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📉 Residual Distribution")
            residuals = y_test - y_pred_test
            fig = px.histogram(residuals, nbins=50, 
                              title="Residual Distribution (should be centered at 0)")
            fig.add_vline(x=0, line_dash="dash", line_color="red")
            fig.update_layout(xaxis_title="Residual (Actual - Predicted)", 
                             yaxis_title="Count", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 🧪 Test Under Different Conditions")
        st.markdown("See how predictions change as you vary each parameter:")
        
        # Sensitivity analysis
        test_param = st.selectbox("Select Parameter to Vary", feature_names)
        
        # Get parameter index and range
        param_idx = feature_names.index(test_param)
        param_min = X_test[:, param_idx].min()
        param_max = X_test[:, param_idx].max()
        
        # Create test conditions
        test_values = np.linspace(param_min, param_max, 20)
        base_sample = X_test.mean(axis=0)  # Average sample as baseline
        
        predictions = []
        for val in test_values:
            test_sample = base_sample.copy()
            test_sample[param_idx] = val
            
            if model_type == "XGBoost":
                pred = model.predict(xgb.DMatrix([test_sample]))[0]
            else:
                pred = model.predict([test_sample])[0]
            predictions.append(pred)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=test_values, y=predictions, mode='lines+markers',
                                name='Predicted k'))
        fig.update_layout(
            title=f"Effect of {test_param} on Degradation Rate",
            xaxis_title=test_param,
            yaxis_title="Predicted k (day⁻¹)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Physical validation
        st.markdown("### ✅ Physical Validation")
        
        # Test crystallinity effect (should decrease k)
        cryst_idx = feature_names.index('crystallinity_pct')
        low_cryst = base_sample.copy()
        low_cryst[cryst_idx] = 10
        high_cryst = base_sample.copy()
        high_cryst[cryst_idx] = 60
        
        if model_type == "XGBoost":
            k_low = model.predict(xgb.DMatrix([low_cryst]))[0]
            k_high = model.predict(xgb.DMatrix([high_cryst]))[0]
        else:
            k_low = model.predict([low_cryst])[0]
            k_high = model.predict([high_cryst])[0]
        
        if k_high < k_low:
            st.success("✅ **Physical validation passed:** Higher crystallinity → slower degradation (lower k)")
        else:
            st.warning("⚠️ Physical validation: Unexpected relationship between crystallinity and k")
        
        st.markdown(f"""
        | Condition | Crystallinity | Predicted k | Half-life |
        |-----------|---------------|-------------|-----------|
        | Low Crystal | 10% | {k_low:.4f} | {0.693/k_low:.1f} days |
        | High Crystal | 60% | {k_high:.4f} | {0.693/k_high:.1f} days |
        """)
        
        st.session_state.model_tested = True
        st.session_state.current_step = 4
        st.session_state.test_metrics = {
            'r2_test': r2_test,
            'r2_train': r2_train,
            'mae': mae_test,
            'rmse': rmse_test
        }


# ============================================================================
# TAB 4: PREDICTION & XAI
# ============================================================================

with tab4:
    st.markdown('<div class="step-header">Step 4: Make Predictions with XAI Explanations</div>', unsafe_allow_html=True)
    
    if not st.session_state.model_tested:
        st.warning("⚠️ Please complete testing in Step 3 first!")
    else:
        st.markdown("""
        Make predictions for custom polymer compositions and understand **why** the model
        makes each prediction using SHAP (SHapley Additive exPlanations).
        """)
        
        model = st.session_state.model
        feature_names = st.session_state.feature_names
        model_type = st.session_state.training_metrics['model_type']
        X_train = st.session_state.X_train
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 🎚️ Configure Polymer Properties")
            
            crystallinity = st.slider("Crystallinity (%)", 0, 70, 30)
            mw = st.slider("Molecular Weight (kDa)", 10, 200, 100)
            temperature = st.slider("Temperature (°C)", 25, 45, 37)
            ph = st.slider("pH", 6.5, 8.0, 7.4, 0.1)
            porosity = st.slider("Porosity (%)", 0, 80, 40)
            hydrophilicity = st.slider("Hydrophilicity Score", 0.0, 1.0, 0.5, 0.05)
            ester_density = st.slider("Ester Density", 0.0, 1.0, 0.5, 0.05)
            
            # Create sample
            sample = np.array([[crystallinity, mw, temperature, ph, 
                               porosity, hydrophilicity, ester_density]])
        
        with col2:
            st.markdown("### 🔮 Prediction Result")
            
            if model_type == "XGBoost":
                import xgboost as xgb
                k_pred = model.predict(xgb.DMatrix(sample))[0]
            else:
                k_pred = model.predict(sample)[0]
            
            half_life = 0.693 / k_pred if k_pred > 0 else float('inf')
            time_90 = 2.303 / k_pred if k_pred > 0 else float('inf')
            
            st.metric("Predicted Degradation Rate (k)", f"{k_pred:.5f} day⁻¹")
            st.metric("Half-life (t₁/₂)", f"{half_life:.1f} days")
            st.metric("90% Degradation Time", f"{time_90:.1f} days")
            
            # Degradation curve
            st.markdown("### 📈 Predicted Degradation Curve")
            t = np.linspace(0, min(time_90 * 1.5, 365), 100)
            mass = 100 * np.exp(-k_pred * t)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t, y=mass, mode='lines', name='Mass Remaining',
                                    fill='tozeroy', fillcolor='rgba(31, 119, 180, 0.3)'))
            fig.add_hline(y=50, line_dash="dash", line_color="red", 
                         annotation_text="50% (Half-life)")
            fig.add_hline(y=10, line_dash="dash", line_color="orange",
                         annotation_text="10% (90% degraded)")
            fig.update_layout(xaxis_title="Time (days)", yaxis_title="Mass Remaining (%)",
                             height=350, yaxis_range=[0, 105])
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 🧠 XAI: Why This Prediction?")
        st.markdown("SHAP values show how each feature contributes to the prediction:")
        
        # Compute SHAP values
        try:
            import shap
            
            with st.spinner("Computing SHAP explanations..."):
                if model_type == "XGBoost":
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(sample)
                elif model_type == "LightGBM":
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(sample)
                else:
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(sample)
                
                # Feature contributions
                contributions = pd.DataFrame({
                    'Feature': feature_names,
                    'Value': sample[0],
                    'SHAP Value': shap_values[0],
                    'Abs SHAP': np.abs(shap_values[0])
                }).sort_values('Abs SHAP', ascending=False)
                
                st.markdown("#### Feature Contributions to This Prediction")
                
                # Waterfall-style chart
                fig = go.Figure()
                
                colors = ['#ff7f0e' if v > 0 else '#1f77b4' for v in contributions['SHAP Value']]
                
                fig.add_trace(go.Bar(
                    y=contributions['Feature'],
                    x=contributions['SHAP Value'],
                    orientation='h',
                    marker_color=colors,
                    text=[f"{v:.4f}" for v in contributions['SHAP Value']],
                    textposition='outside'
                ))
                
                fig.update_layout(
                    title="SHAP Values (Feature Impact on Prediction)",
                    xaxis_title="Impact on k prediction",
                    yaxis_title="Feature",
                    height=400,
                    yaxis={'categoryorder': 'total ascending'}
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Explanation text
                top_feature = contributions.iloc[0]
                direction = "increases" if top_feature['SHAP Value'] > 0 else "decreases"
                
                st.markdown(f"""
                <div class="info-box">
                <strong>Interpretation:</strong><br>
                The most influential feature is <strong>{top_feature['Feature']}</strong> (value: {top_feature['Value']:.2f}), 
                which {direction} the predicted degradation rate by {abs(top_feature['SHAP Value']):.4f}.
                </div>
                """, unsafe_allow_html=True)
                
                # Global feature importance
                st.markdown("---")
                st.markdown("### 📊 Global Feature Importance")
                st.markdown("Based on SHAP values across all training data:")
                
                # Compute for subset of training data
                sample_idx = np.random.choice(len(X_train), min(100, len(X_train)), replace=False)
                X_sample = X_train[sample_idx]
                
                if model_type == "XGBoost":
                    global_shap = explainer.shap_values(xgb.DMatrix(X_sample))
                else:
                    global_shap = explainer.shap_values(X_sample)
                
                importance = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': np.abs(global_shap).mean(axis=0)
                }).sort_values('Importance', ascending=False)
                
                importance['Percentage'] = importance['Importance'] / importance['Importance'].sum() * 100
                
                fig = px.bar(importance, x='Feature', y='Percentage',
                            title="Feature Importance (%)",
                            color='Percentage',
                            color_continuous_scale='Viridis')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
                # Summary table
                st.markdown("#### Feature Importance Summary")
                st.dataframe(importance.style.format({'Importance': '{:.4f}', 'Percentage': '{:.1f}%'}),
                            use_container_width=True)
                
        except Exception as e:
            st.error(f"Error computing SHAP values: {e}")
            st.info("SHAP explanations require the 'shap' package. The prediction is still valid!")


# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <strong>Bio-Implants ML Pipeline</strong> | Unified Interface for Complete ML Workflow<br>
    📊 Data → 🎯 Train → 🧪 Test → 🔮 Predict<br>
    <em>All steps visible in one place!</em>
</div>
""", unsafe_allow_html=True)
