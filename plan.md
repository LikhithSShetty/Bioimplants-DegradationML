# In‑silico Research Plan — Predicting Hydrolytic Degradation of Biodegradable Polymers (PLA/PLGA/PCL)

>

---

## Executive summary

You will build a computational research study that predicts hydrolytic degradation (mass loss/time) of biodegradable polymers (PLA, PLGA, PCL and similar polyesters) from **chemical descriptors, molecular weight, crystallinity, and environmental conditions** (pH, temperature). The workflow uses: , synthetic curve generation (physically motivated parametric models), feature engineering (simple descriptors + fingerprints), ML training (tree ensembles), explainable AI (SHAP), and a Streamlit dashboard. The final deliverables are:

*
* Reproducible code to preprocess, train, explain and serve models.
* Figures and tables for a research paper (performance, feature importance, case studies).
* An interactive dashboard (Streamlit) to demonstrate tool usability.

---

## Top-level plan (phases)

1. **Project setup**: repo, environment, data schema
2. **Synthetic dataset generation**: build parametric degradation models and sample feature space
3. **Feature engineering**: chemical descriptors + microstructure + environment
4. **Modeling**: baseline + tuned models + uncertainty estimation
5. **Explainability & analysis**: SHAP, partial dependence plots, local explanations
6. **Validation & case studies**: leave-materials-out, real paper comparisons
7. **Paper writing & artifacts**: figures, methods, reproducibility
8. **Interactive Dashboard**: Streamlit app for visualization

---

## 1. Project setup (what to do, how, from where)

### 1.1 Create a repository structure (local or GitHub)

Suggested structure (use this exact tree in your repo):

```
polymer-degradation/
├─ data/
│  ├─ raw/                # PDFs, raw csvs, digitized curves
│  ├─ extracted/          # intermediate CSVs
│  └─ processed/          # final training CSV
├─ notebooks/             # EDA & experiments
├─ src/
│  ├─ data_pipeline.py
│  ├─ synthetic.py
│  ├─ features.py
│  ├─ train.py
│  ├─ explain.py
│  └─ dashboard.py        # Streamlit app
├─ models/                # saved models (joblib / pickle)
├─ papers/                # writing drafts and figures
├─ requirements.txt
└─ README.md
```

### 1.2 Create reproducible environment (Python)

Put this in `requirements.txt` (minimum):

```
numpy
pandas
scikit-learn
xgboost
joblib
matplotlib
seaborn
shap
rdkit-pypi
streamlit
pdfplumber
requests
plotly
jupyterlab
```

Install with `pip install -r requirements.txt` inside a venv.

> Note: `rdkit-pypi` is a pip distribution that often works. If installation on your OS fails, use conda: `conda install -c conda-forge rdkit`.

---

## 2. Data schema (the single most important artifact)

Create a `data/schema.csv` example (CSV headers). This will define how you extract data.

**CSV headers (column names)**:

```
paper_id, sample_id, material_label, polymer_type, monomer_ratio, composition_text, Mw_kDa, Mn_kDa, crystallinity_pct, tacticity, porosity_pct, sample_shape, processing_notes, pH, temperature_C, medium, mechanical_loading, time_days, mass_loss_pct, volume_loss_pct, residual_strength_pct, measurement_method, source_url_or_doi, notes
```

**Field explanations**:

* `paper_id`: short key e.g., `Smith2020`.
* `sample_id`: unique within paper, e.g., `Smith2020_S1`.
* `material_label`: human name like `PLGA_50_50`.
* `polymer_type`: PLA / PLGA / PCL / copolymer.
* `monomer_ratio`: for PLGA, `50:50` etc.
* `Mw_kDa`, `Mn_kDa`: molecular weights in kDa.
* `crystallinity_pct`: from DSC / XRD.
* `tacticity`: atactic / isotactic / syndiotactic (if reported).
* `porosity_pct`: if porous scaffold.
* `pH`, `temperature_C`, `medium`: experimental conditions.
* `mass_loss_pct`: mass lost at `time_days`.
* `measurement_method`: e.g., `gravimetric`, `μCT`.

**Important**: Each paper's degradation curve will create *multiple rows*, one per (sample, time point).

---

## 4. Synthetic data generation (how & why)

You will generate synthetic degradation curves using simple parametric models that encode general physical trends. Synthetic data addresses sparse coverage of feature space and helps ML learn continuous relationships.

### Parametric model (recommended starter)

Two useful forms:

**Exponential‑asymptotic**:

```
mass_loss(t) = A * (1 - exp(-k * t))
```

**Power law**:

```
mass_loss(t) = k * t^n
```

We will use the exponential model and map `k` and `A` to polymer features.

### Mapping features → model parameters (example functional forms)

Set `k` to depend on hydrophilicity, crystallinity, and Mw roughly as:

```
log(k) = α0 + α1*(1 - crystallinity_pct/100) + α2*hydrophilicity_score - α3*(Mw_kDa/100) + α4*(7.4 - pH)
```

* `hydrophilicity_score`: a numeric proxy computed from monomer descriptors (e.g., number of ester bonds, monomer logP inverted). Larger hydrophilicity ⇒ faster water uptake ⇒ larger k.
* `A` can be set to a max possible mass loss (like 100% for fully soluble polymers) scaled by crystallinity: `A = A0 * (1 - crystallinity_pct/100)`.

These are not claims of truth — they are physically motivated formulas to produce plausible synthetic curves.

### Synthetic generation code (save as `src/synthetic.py`)

```python
import numpy as np
import pandas as pd

def hydrophilicity_score(monomer_logP, ester_count):
    # simple proxy: lower logP more hydrophilic; ester_count increases hydrophilicity
    return -0.5*monomer_logP + 0.3*ester_count

def generate_curve(features, t_array):
    # features: dict with keys: crystallinity_pct, Mw_kDa, monomer_logP, ester_count, pH
    hs = hydrophilicity_score(features['monomer_logP'], features['ester_count'])
    logk = -3.0 + 2.0*(1 - features['crystallinity_pct']/100) + 1.2*hs - 0.01*(features['Mw_kDa']) + 0.3*(7.4 - features['pH'])
    k = max(1e-5, np.exp(logk))
    A0 = 1.0
    A = A0*(1 - features['crystallinity_pct']/100)
    mass_loss = A*(1 - np.exp(-k * t_array))
    return mass_loss

# Example sample
if __name__ == '__main__':
    t = np.linspace(1, 365, 50)  # days
    feats = {'crystallinity_pct': 15, 'Mw_kDa': 100, 'monomer_logP': 1.2, 'ester_count': 1, 'pH': 7.4}
    y = generate_curve(feats, t)
    df = pd.DataFrame({'time_days': t, 'mass_loss_frac': y})
    df.to_csv('data/processed/example_synthetic_curve.csv', index=False)
```

### Sampling the feature space

* Use Latin Hypercube sampling (or random sampling) across realistic ranges of features: crystallinity 0–60%, Mw 10–300 kDa, pH 6.5–8.0, monomer_logP range from -1 to 3.
* Generate many samples (hundreds to thousands). Save each as rows (sample metadata + time series).

**Important**: tag synthetic rows with `source = synthetic` so they’re never confused with literature rows.

---

## 5. Feature engineering (step‑by‑step)

### Chemical descriptors for polymers

Polymers are repeating units; we will use monomer‑level descriptors and composition ratios as proxies.

**Inputs to compute**:

* Monomer SMILES (for PLA: lactic acid monomer SMILES, for caprolactone etc.)
* RDKit to compute: molecular weight, logP (Crippen), number of H-bond donors/acceptors, number of ester bonds (count substructure), topological polar surface area (TPSA)

Example code (save as `src/features.py`):

```python
from rdkit import Chem
from rdkit.Chem import Descriptors

def monomer_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return {
        'mol_w': Descriptors.MolWt(mol),
        'logp': Descriptors.MolLogP(mol),
        'tpsa': Descriptors.TPSA(mol),
        'hbd': Descriptors.NumHDonors(mol),
        'hba': Descriptors.NumHAcceptors(mol)
    }

# Example: lactic acid monomer (simplified)
if __name__ == '__main__':
    smiles = 'CC(=O)O'  # placeholder: use correct monomer SMILES
    print(monomer_descriptors(smiles))
```

**Composite polymer features** for copolymers (e.g., PLGA 75:25)

* Weighted averages of monomer descriptors using monomer ratio
* Additional engineered features: `ester_density` = number of ester bonds per monomer * (monomer fraction)

### Microstructure & experimental features

* `crystallinity_pct` (numeric)
* `Mw_kDa` (numeric)
* `porosity_pct` (numeric or NA)
* `pH`, `temperature_C` (numeric)
* `mechanical_loading` (0/1 or categorical)

---

## 6. Modeling pipeline (complete)

This section provides the full, runnable approach to training models, saving artifacts, and handling time‑series vs scalar targets.

### 6.1 Two modeling strategies (pick one or do both)

**A — Direct time‑point prediction (tabular)**

* Create target columns for fixed horizons: e.g., `mass_loss_30d`, `mass_loss_90d`, `mass_loss_180d`.
* Each sample row corresponds to a material + condition, with targets filled from curves (literature or synthetic).
* Models: XGBoost / LightGBM / RandomForest for each horizon (or multi‑output models).

**B — Parametric fit + coefficient prediction (recommended)**

* Fit the parametric exponential model `mass_loss(t) = A*(1 - exp(-k*t))` to each experimental curve and extract `k` and `A` (nonlinear least squares).
* Treat `k` (rate constant) and `A` (asymptotic loss) as scalar targets and predict them from features. This reduces data dimensionality and improves sample efficiency.

### 6.2 Fitting the parametric model to curves (example)

```python
# src/data_pipeline.py (snippet)
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

def expo_model(t, A, k):
    return A * (1 - np.exp(-k * t))

def fit_curve(time_arr, mass_loss_arr):
    # initial guesses
    p0 = [max(mass_loss_arr), 0.01]
    try:
        popt, _ = curve_fit(expo_model, time_arr, mass_loss_arr, p0=p0, bounds=([0,1e-6],[1.5,10]))
        return {'A': float(popt[0]), 'k': float(popt[1])}
    except Exception as e:
        return {'A': np.nan, 'k': np.nan}
```

After applying this to every curve (literature + synthetic), you will have a table where each sample has features and targets `k` and `A`.

### 6.3 Training a predictive model for k (example full script)

Save as `src/train.py` (full example):

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error
import xgboost as xgb
import joblib

DF = pd.read_csv('data/processed/final_dataset_parametric.csv')
DF = DF.dropna(subset=['k'])

# Features to use (expandable)
feature_cols = ['monomer_logP', 'ester_count', 'crystallinity_pct', 'Mw_kDa', 'pH', 'temperature_C']
X = DF[feature_cols].fillna(DF[feature_cols].median())
y = DF['k']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBRegressor(objective='reg:squarederror', n_jobs=4, random_state=42)
param_grid = {
    'n_estimators': [100, 300],
    'max_depth': [3, 6],
    'learning_rate': [0.01, 0.1]
}
clf = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_absolute_error', n_jobs=4)
clf.fit(X_train, y_train)
best = clf.best_estimator_

y_pred = best.predict(X_test)
print('R2:', r2_score(y_test, y_pred))
print('MAE:', mean_absolute_error(y_test, y_pred))

joblib.dump({'model': best, 'features': feature_cols}, 'models/xgb_k_model.joblib')
```

### 6.4 Uncertainty quantification (UQ)

* **Ensemble methods**: train an ensemble of models (bootstrap sampling) and compute prediction intervals from model spread.
* **Quantile regression**: XGBoost supports quantile approximations via objective proxies — or use `GradientBoostingRegressor` with `loss='quantile'` for lower/upper quantiles.

### 6.5 Model selection checklist

* Baseline: linear regression / ridge
* Strong baseline: RandomForest/XGBoost
* Evaluate using k-fold CV and leave‑group‑out tests (group by `paper_id` or `polymer_type`)

---

## 7. Explainability & analysis (complete)

Explainability is central to your research contribution. Use both global and local XAI.

### 7.1 SHAP (global & local)

* Use `shap.TreeExplainer` for tree models (fast and accurate). Generate:

  * `summary_plot` (global ranking)
  * `dependence_plot` for top 3 features (visualize effect and interaction)
  * `force_plot` or `waterfall_plot` for representative local explanations

### 7.2 Partial dependence and ALE plots

* Partial Dependence Plots (PDPs) show the marginal effect of a feature on the target.
* Accumulated Local Effects (ALE) plots are preferable when features are correlated.
* Use `pdpbox` or `sklearn.inspection.partial_dependence`.

### 7.3 Counterfactual and sensitivity tests

* Perturb key features (e.g., vary crystallinity from 10%→50%) for fixed sample and show how predicted `k` changes.
* This provides mechanistically interpretable results for materials scientists.

---

## 8. Validation & benchmarking (complete)

Validation is where your computational study proves its worth. Include several complementary tests.

### 8.1 Cross-validation and holdout

* Perform 5‑ or 10‑fold CV for overall estimates. Report mean ± std for R² and MAE.
* Use a held‑out test set (20%) for final reporting.

### 8.2 Leave‑group‑out (by paper or polymer family)

* Hold out all samples from several papers or an entire polymer subfamily (e.g., PCL) and test.
* This simulates performance on truly unseen materials/labs and is a strong generalization test.

### 8.3 Synthetic→Real experiments

* Train on synthetic + subset of real data and test on held‑out real data to quantify whether synthetic data improves predictive power.

### 8.4 Physical sanity checks

* Confirm model-predicted directions match physics (e.g., increased crystallinity → lower k).
* If model contradicts, inspect for dataset bias or missing covariates.

### 8.5 Case studies

* Pick 3–5 well‑reported experimental curves and show model predictions vs actual curves. If using parametric approach, compare predicted `k`/`A` and reconstructed curves.

---

## 9. Results reporting & figures (ready list)

Prepare the following visuals for the paper and supplementary:

1. Workflow diagram showing dataset sources (literature, synthetic), features, models, XAI, and demo.
2. Dataset summary table (counts by polymer type, pH ranges, timepoints).
3. Parity plots for `k` predictions (predicted vs measured) with R².
4. SHAP summary plot (global feature importance).
5. Dependence/ALE plots for top features (crystallinity, monomer_logP, pH).
6. Example reconstructed mass loss curves (3 case studies).
7. Ablation plots showing effect of synthetic data, feature sets, and model families.
8. Uncertainty bands from ensemble predictions for selected samples.

Include captions that explicitly state whether curves are literature or synthetic.

---

## 10. Paper writing: structure and text guidance

### 10.1 Suggested section headings

* Abstract
* Introduction (motivation, challenges, prior work)
* Methods

  * Data collection (literature mining + digitization)
  * Synthetic data generation (parametric forms and parameter sampling)
  * Feature engineering
  * Model architectures & training
  * Explainability & UQ methods
* Results

  * Model performance
  * Feature importance and physical interpretation
  * Case studies
* Discussion (limitations, implications)
* Conclusion
* Supplementary Information (dataset, code link, extra plots)

### 10.2 Methods details to include (must-have for reproducibility)

* Exact `requirements.txt` and package versions
* Data schema and a short README describing column definitions
* Scripts used for digitizing plots (or manual notes if done by hand)
* Random seeds and CV splits used
* Hyperparameter grids for model tuning

### 10.3 Writing tips

* Be explicit when synthetic data is used — provide rationale and limitations.
* Emphasize explainability results: identify which material features most strongly control degradation.
* Discuss how this computational pipeline could guide experimentalists (e.g., suggest compositions likely to degrade slower/faster).

---

## 11. Interactive Dashboard (Streamlit)

Instead of a complex web app, use Streamlit to create a research dashboard in a single Python file.

### 11.1 Dashboard features (`src/dashboard.py`)

* **Sidebar**: Input sliders for material properties (Crystallinity, Mw, pH, Temperature).
* **Main Panel**:
    * Plot the predicted degradation curve (Mass Loss vs Time).
    * Display predicted parameters (`k`, `A`).
    * Show SHAP force plot explaining *why* the model predicted that rate.

### 11.2 Implementation sketch

```python
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load model
model_data = joblib.load('models/xgb_k_model.joblib')
model = model_data['model']
feats = model_data['features']

st.title("Biodegradable Polymer Degradation Predictor")

# Inputs
cryst = st.sidebar.slider("Crystallinity (%)", 0, 100, 30)
mw = st.sidebar.slider("Molecular Weight (kDa)", 10, 500, 100)
ph = st.sidebar.slider("pH", 1.0, 14.0, 7.4)
# ... add other features ...

# Predict
input_df = pd.DataFrame([[cryst, mw, ph]], columns=['crystallinity_pct', 'Mw_kDa', 'pH']) # ensure cols match training
k_pred = model.predict(input_df)[0]

# Visualize
t = np.linspace(0, 365, 100)
mass_loss = 100 * (1 - np.exp(-k_pred * t))

fig, ax = plt.subplots()
ax.plot(t, mass_loss)
ax.set_xlabel("Time (days)")
ax.set_ylabel("Mass Loss (%)")
st.pyplot(fig)
```

### 11.3 Deployment

* Run locally: `streamlit run src/dashboard.py`
* Share: Push to GitHub and connect to Streamlit Cloud (free) for a public URL.

---

## 12. Reproducibility checklist (must include these files in repo)

* `data/processed/final_dataset.csv` or a link to a persistent storage (Zenodo/OSF)
* `src/` scripts for extraction, synthetic generation, feature engineering, training, and explaining
* `models/` saved model artifacts
* `requirements.txt` (exact versions preferred)
* `notebooks/` showing EDA and main experiments
* `papers/` with figures and manuscript draft
* `README.md` with a single command to reproduce the main result (e.g., `python src/train.py`)

---

## 13. Publication & data sharing suggestions

* Upload dataset and code to Zenodo/ Figshare with DOI and include link in paper
* Choose journals that accept computational materials work and datasets: *Materials & Design*, *Acta Biomaterialia*, *npj Materials Degradation*, *Scientific Reports* (open access), *Journal of Biomedical Materials Research*.
* Prepare a concise README describing license (MIT/Apache) and citation instructions.

---

## 14. Project management (task checklist you can tick off)

* [ ] Create repo and environment
* [ ] Pilot extract 10 papers and populate schema.csv
* [ ] Implement synthetic data generator and produce N samples
* [ ] Compute monomer descriptors with RDKit
* [ ] Create processed dataset and run EDA
* [ ] Fit parametric curves (A, k) to all time-series
* [ ] Train baseline models (RF/XGBoost)
* [ ] Generate SHAP analysis and produce plots
* [ ] Run validation experiments & ablation
* [ ] Draft paper figures & methods
* [ ] Prepare supplementary dataset and upload
* [ ] Submit paper

---

## 15. Example dataset snippet (CSV rows)

```
paper_id,sample_id,material_label,polymer_type,monomer_ratio,Mw_kDa,crystallinity_pct,pH,temperature_C,medium,time_days,mass_loss_pct,measurement_method,source_url_or_doi,source
Smith2020,Smith2020_S1,PLGA_50_50,PLGA,50:50,100,12,7.4,37,PBS,30,4.2,gravimetric,10.1000/smith2020,literature
Smith2020,Smith2020_S1,PLGA_50_50,PLGA,50:50,100,12,7.4,37,PBS,90,9.8,gravimetric,10.1000/smith2020,literature
SyntheticSim1,SYN1_PLGA5050,PLGA_50_50,PLGA,50:50,100,12,7.4,37,PBS,30,5.0,simulated,,synthetic
```

---

## 16. Feedback loop — reflection, assumptions, and verification (required)

This section explains how I designed this plan, the assumptions made, where it might fail, and how you should verify at each stage.

### How the plan was chosen

* You asked for a code‑only workflow. That forces us to rely on **existing experimental data** and **synthetic simulation**. The pipeline emphasizes high‑quality data curation and feature engineering, because ML success in materials is dominated by data quality.
* I selected polymer hydrolysis as the single domain (PLA/PLGA/PCL) because literature coverage is relatively rich and descriptors at monomer level are tractable with RDKit.

### Key assumptions

* **Accessible, extractable literature data**: we assume papers report sufficient numerical information (Mw, crystallinity, pH, timepoints). If most studies omit key properties, progress will be hampered.
* **Synthetic model plausibility**: synthetic curves derived from our parametric model are physically plausible but simplified; they help ML learn trends but cannot replace real experiments.
* **Feature sufficiency**: using monomer descriptors + crystallinity + Mw will capture dominant variance in degradation behavior. Reality may include additional drivers (additives, residual catalysts, specific morphology) not captured here.

### Failure modes and how to detect them

* **Failure mode**: Model shows poor generalization (low R² on held‑out real data).

  * **Detection**: large train/test gap; ablation shows synthetic-only training poor.
  * **Mitigation**: increase literature extraction, fit parametric model to curves first (predict k rather than full curve), or group materials into narrower families.

* **Failure mode**: Data heterogeneity (different labs) creates noise and confounds ML.

  * **Detection**: manual EDA shows significant clustering by `paper_id` and lab-specific offsets.
  * **Mitigation**: include `paper_id` or `lab` as random effect in models (mixed models) or normalize per-study using calibration samples.

* **Failure mode**: Missing key features for many samples (e.g., crystallinity not reported).

  * **Detection**: fraction of missingness > 40% for crucial features.
  * **Mitigation**: imputation with caution, or reduce model scope to features that are commonly reported.

### How to verify your results (concrete checks)

* **Physical sanity**: ensure highest‑ranked features in SHAP align with known physical trends.
* **Case study check**: pick 3 well‑reported experimental curves from different sources and compare predicted vs actual curves visually.
* **Robustness**: repeat with different random seeds and CV splits; results should be stable.
* **Ablation**: remove synthetic data — does performance drop? If synthetic data helps, quantify that improvement.
* **Reproducibility**: run the entire pipeline on a fresh machine using only repo instructions; results should be close.

### Resources to validate choices

* Cross-check polymer descriptor calculations in RDKit with literature property values
* Compare your `k` parameter ranges to reported kinetics in a few review papers
* If possible, contact an experimental collaborator to test 1–2 predictions — even a single experimental validation strengthens the paper

---

## 17. Next immediate actions (concrete commands you can copy/paste)

1. Initialize repo and venv

```bash
mkdir polymer-degradation && cd polymer-degradation
git init
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. Create `data/raw/papers_list.csv` and paste your initial 10–30 paper DOIs/paths. Begin extracting.

3. Run the `src/synthetic.py` to generate an example synthetic curve.

4. Populate `data/processed/final_dataset.csv` with your first 50–200 rows (literature + synthetic).

5. Run `src/train.py` to train a baseline model and generate performance numbers.

---

## 18. Final notes and expectations

* The project is data‑heavy and requires careful bookkeeping. The most publishable output is often the curated dataset + analysis rather than the final web demo.
* Include full provenance for each datapoint (paper DOI, figure number, digitization notes).
* Keep the synthetic vs literature distinction explicit; reviewers must not be misled.

---

## 19. Offer: ready-to-run starter files I can produce now

The user asked to complete the doc; we must update canvas with the completed content. The instruction said to call create_textdoc earlier but update was used. Now respond in chat confirming completion and offer to generate starter files. Let's update the doc and then reply.
