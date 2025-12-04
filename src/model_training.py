"""
Machine Learning Training Pipeline for Polymer Degradation Prediction.

Features:
- Multiple model architectures (XGBoost, LightGBM, RandomForest, Ridge)
- Hyperparameter optimization via Optuna
- Uncertainty quantification via bootstrap ensembles
- Cross-validation with group-aware splits
- Comprehensive metrics and logging
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
import joblib
from dataclasses import dataclass, field
from datetime import datetime
import json

from sklearn.model_selection import KFold, GroupKFold, cross_val_score, train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet

import xgboost as xgb
import lightgbm as lgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class ModelMetrics:
    """Container for model evaluation metrics."""
    r2: float
    mae: float
    rmse: float
    mape: float
    
    def to_dict(self) -> Dict:
        return {'r2': self.r2, 'mae': self.mae, 'rmse': self.rmse, 'mape': self.mape}
    
    def __str__(self):
        return f"R²={self.r2:.4f}, MAE={self.mae:.6f}, RMSE={self.rmse:.6f}, MAPE={self.mape:.2f}%"


@dataclass
class CVResults:
    """Cross-validation results container."""
    scores: Dict[str, List[float]]
    mean_scores: Dict[str, float]
    std_scores: Dict[str, float]
    
    def summary(self) -> str:
        lines = []
        for metric in self.mean_scores:
            lines.append(f"{metric}: {self.mean_scores[metric]:.4f} ± {self.std_scores[metric]:.4f}")
        return "\n".join(lines)


@dataclass
class TrainedModel:
    """Container for trained model and metadata."""
    model: Any
    feature_names: List[str]
    target_name: str
    scaler: Optional[Any]
    imputer: Optional[Any]
    metrics_train: ModelMetrics
    metrics_test: ModelMetrics
    cv_results: Optional[CVResults]
    hyperparameters: Dict
    training_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def save(self, path: Union[str, Path]):
        """Save model artifacts to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'scaler': self.scaler,
            'imputer': self.imputer,
            'metrics_train': self.metrics_train,
            'metrics_test': self.metrics_test,
            'cv_results': self.cv_results,
            'hyperparameters': self.hyperparameters,
            'training_timestamp': self.training_timestamp,
        }, path)
        print(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'TrainedModel':
        """Load model artifacts from file."""
        data = joblib.load(path)
        return cls(**data)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with preprocessing."""
        X_proc = X[self.feature_names].copy()
        if self.imputer:
            X_proc = pd.DataFrame(
                self.imputer.transform(X_proc),
                columns=self.feature_names,
                index=X_proc.index
            )
        if self.scaler:
            X_proc = pd.DataFrame(
                self.scaler.transform(X_proc),
                columns=self.feature_names,
                index=X_proc.index
            )
        return self.model.predict(X_proc)


# ============================================================================
# Feature Configuration
# ============================================================================

DEFAULT_FEATURES = [
    'crystallinity_pct',
    'Mw_kDa',
    'pH',
    'temperature_C',
    'porosity_pct',
    'LA_ratio',
    'monomer_logP',
    'monomer_tpsa',
    'hydrophilicity_score',
    'ester_density',
]


# ============================================================================
# Metrics Computation
# ============================================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> ModelMetrics:
    """Compute comprehensive regression metrics."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Handle edge cases
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]
    
    if len(y_true) == 0:
        return ModelMetrics(r2=np.nan, mae=np.nan, rmse=np.nan, mape=np.nan)
    
    # MAPE with protection against division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, np.nan))) * 100
        mape = np.nanmean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-10, None))) * 100
    
    return ModelMetrics(
        r2=float(r2_score(y_true, y_pred)),
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        mape=float(mape)
    )


# ============================================================================
# Data Preparation
# ============================================================================

def prepare_data(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
    group_col: Optional[str] = None,
    scale_features: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, SimpleImputer, Optional[RobustScaler], List[str]]:
    """
    Prepare features for training with proper preprocessing.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data
    feature_cols : List[str]
        Feature column names
    target_col : str
        Target column name
    test_size : float
        Fraction for test set
    random_state : int
        Random seed
    group_col : str, optional
        Column for group-aware splitting
    scale_features : bool
        Whether to scale features
        
    Returns
    -------
    Tuple containing X_train, X_test, y_train, y_test, imputer, scaler, used_features
    """
    # Filter to available features
    available_features = [c for c in feature_cols if c in df.columns]
    missing = set(feature_cols) - set(available_features)
    if missing:
        warnings.warn(f"Missing features (will be ignored): {missing}")
    
    if not available_features:
        raise ValueError("No valid features found in dataframe")
    
    # Prepare X and y
    X = df[available_features].copy()
    y = df[target_col].copy()
    
    # Remove rows with missing target
    valid_idx = y.notna() & np.isfinite(y)
    X = X[valid_idx]
    y = y[valid_idx]
    
    if len(X) < 10:
        raise ValueError(f"Insufficient data: only {len(X)} valid samples")
    
    # Split data
    if group_col and group_col in df.columns:
        groups = df.loc[valid_idx.index[valid_idx], group_col]
        unique_groups = groups.unique()
        np.random.seed(random_state)
        shuffled_groups = np.random.permutation(unique_groups)
        split_idx = int(len(shuffled_groups) * (1 - test_size))
        train_groups = set(shuffled_groups[:split_idx])
        
        train_mask = groups.isin(train_groups)
        X_train, X_test = X[train_mask], X[~train_mask]
        y_train, y_test = y[train_mask], y[~train_mask]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    
    # Imputation (fit on train only)
    imputer = SimpleImputer(strategy='median')
    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=available_features,
        index=X_train.index
    )
    X_test_imp = pd.DataFrame(
        imputer.transform(X_test),
        columns=available_features,
        index=X_test.index
    )
    
    # Scaling (fit on train only)
    scaler = None
    if scale_features:
        scaler = RobustScaler()
        X_train_final = pd.DataFrame(
            scaler.fit_transform(X_train_imp),
            columns=available_features,
            index=X_train.index
        )
        X_test_final = pd.DataFrame(
            scaler.transform(X_test_imp),
            columns=available_features,
            index=X_test.index
        )
    else:
        X_train_final = X_train_imp
        X_test_final = X_test_imp
    
    return X_train_final, X_test_final, y_train, y_test, imputer, scaler, available_features


# ============================================================================
# Cross-Validation
# ============================================================================

def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
    groups: Optional[pd.Series] = None
) -> CVResults:
    """
    Perform cross-validation and return comprehensive results.
    """
    if groups is not None:
        cv = GroupKFold(n_splits=cv_folds)
        cv_iter = cv.split(X, y, groups)
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_iter = cv.split(X, y)
    
    scores = {'r2': [], 'mae': [], 'rmse': []}
    
    for train_idx, val_idx in cv_iter:
        X_train_cv, X_val_cv = X.iloc[train_idx], X.iloc[val_idx]
        y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]
        
        # Clone and fit model
        model_clone = model.__class__(**model.get_params())
        model_clone.fit(X_train_cv, y_train_cv)
        
        y_pred = model_clone.predict(X_val_cv)
        
        scores['r2'].append(r2_score(y_val_cv, y_pred))
        scores['mae'].append(mean_absolute_error(y_val_cv, y_pred))
        scores['rmse'].append(np.sqrt(mean_squared_error(y_val_cv, y_pred)))
    
    mean_scores = {k: np.mean(v) for k, v in scores.items()}
    std_scores = {k: np.std(v) for k, v in scores.items()}
    
    return CVResults(scores=scores, mean_scores=mean_scores, std_scores=std_scores)


# ============================================================================
# Hyperparameter Optimization
# ============================================================================

def optimize_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 50,
    cv_folds: int = 5,
    random_state: int = 42,
    timeout: int = 300
) -> Dict:
    """
    Optimize XGBoost hyperparameters using Optuna.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    n_trials : int
        Number of optimization trials
    cv_folds : int
        Cross-validation folds
    random_state : int
        Random seed
    timeout : int
        Maximum optimization time in seconds
        
    Returns
    -------
    Dict
        Best hyperparameters
    """
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 800),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10, log=True),
            'random_state': random_state,
            'n_jobs': -1,
        }
        
        model = xgb.XGBRegressor(**params)
        scores = cross_val_score(
            model, X_train, y_train,
            cv=cv_folds, scoring='neg_mean_absolute_error', n_jobs=-1
        )
        return -scores.mean()
    
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    
    best_params = study.best_params
    best_params['random_state'] = random_state
    best_params['n_jobs'] = -1
    
    return best_params


def optimize_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 50,
    cv_folds: int = 5,
    random_state: int = 42,
    timeout: int = 300
) -> Dict:
    """Optimize LightGBM hyperparameters using Optuna."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 800),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 15, 127),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10, log=True),
            'random_state': random_state,
            'n_jobs': -1,
            'verbose': -1,
        }
        
        model = lgb.LGBMRegressor(**params)
        scores = cross_val_score(
            model, X_train, y_train,
            cv=cv_folds, scoring='neg_mean_absolute_error', n_jobs=-1
        )
        return -scores.mean()
    
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    
    best_params = study.best_params
    best_params['random_state'] = random_state
    best_params['n_jobs'] = -1
    best_params['verbose'] = -1
    
    return best_params


# ============================================================================
# Model Training
# ============================================================================

def train_model(
    df: pd.DataFrame,
    target_col: str = 'k',
    feature_cols: Optional[List[str]] = None,
    model_type: str = 'xgboost',
    optimize_hyperparams: bool = True,
    n_trials: int = 50,
    cv_folds: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
    group_col: Optional[str] = None
) -> TrainedModel:
    """
    Train a model with full pipeline.
    
    Parameters
    ----------
    df : pd.DataFrame
        Training data
    target_col : str
        Target column name (default: 'k' for rate constant)
    feature_cols : List[str], optional
        Feature columns (default: DEFAULT_FEATURES)
    model_type : str
        Model type: 'xgboost', 'lightgbm', 'randomforest', 'ridge'
    optimize_hyperparams : bool
        Whether to optimize hyperparameters
    n_trials : int
        Optuna trials for optimization
    cv_folds : int
        Cross-validation folds
    test_size : float
        Test set fraction
    random_state : int
        Random seed
    group_col : str, optional
        Column for group-aware splitting
        
    Returns
    -------
    TrainedModel
        Trained model with metrics and metadata
    """
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURES
    
    print(f"Training {model_type} model for target '{target_col}'")
    print(f"Dataset size: {len(df)} samples")
    
    # Prepare data
    X_train, X_test, y_train, y_test, imputer, scaler, used_features = prepare_data(
        df, feature_cols, target_col, test_size, random_state, group_col,
        scale_features=(model_type == 'ridge')
    )
    
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    print(f"Features used: {used_features}")
    
    # Get hyperparameters
    if optimize_hyperparams and model_type in ['xgboost', 'lightgbm']:
        print(f"Optimizing hyperparameters ({n_trials} trials)...")
        if model_type == 'xgboost':
            best_params = optimize_xgboost(X_train, y_train, n_trials, cv_folds, random_state)
        else:
            best_params = optimize_lightgbm(X_train, y_train, n_trials, cv_folds, random_state)
        print(f"Best params: {best_params}")
    else:
        best_params = {'random_state': random_state}
    
    # Create model
    if model_type == 'xgboost':
        model = xgb.XGBRegressor(**best_params)
    elif model_type == 'lightgbm':
        model = lgb.LGBMRegressor(**best_params)
    elif model_type == 'randomforest':
        model = RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            random_state=random_state, n_jobs=-1
        )
        best_params = model.get_params()
    elif model_type == 'ridge':
        model = Ridge(alpha=1.0)
        best_params = model.get_params()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Cross-validation
    print("Running cross-validation...")
    cv_results = cross_validate_model(model, X_train, y_train, cv_folds)
    print(f"CV Results:\n{cv_results.summary()}")
    
    # Train final model
    print("Training final model...")
    if model_type == 'xgboost':
        # Enable verbose output for XGBoost
        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_test, y_test)],
            verbose=50  # Print progress every 50 rounds
        )
    elif model_type == 'lightgbm':
        # LightGBM uses callbacks for verbose output in newer versions
        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_test, y_test)],
        )
    else:
        model.fit(X_train, y_train)
    
    # Evaluate
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    metrics_train = compute_metrics(y_train, y_train_pred)
    metrics_test = compute_metrics(y_test, y_test_pred)
    
    print(f"\nTrain metrics: {metrics_train}")
    print(f"Test metrics: {metrics_test}")
    
    return TrainedModel(
        model=model,
        feature_names=used_features,
        target_name=target_col,
        scaler=scaler,
        imputer=imputer,
        metrics_train=metrics_train,
        metrics_test=metrics_test,
        cv_results=cv_results,
        hyperparameters=best_params
    )


# ============================================================================
# Ensemble and Uncertainty Quantification
# ============================================================================

class BootstrapEnsemble:
    """
    Bootstrap ensemble for uncertainty quantification.
    
    Trains multiple models on bootstrap samples to estimate prediction intervals.
    """
    
    def __init__(
        self,
        base_model_type: str = 'xgboost',
        n_estimators: int = 20,
        random_state: int = 42
    ):
        self.base_model_type = base_model_type
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.models: List[Any] = []
        self.feature_names: List[str] = []
        self.imputer = None
        self.scaler = None
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_cols: Optional[List[str]] = None
    ):
        """Train ensemble on bootstrap samples."""
        if feature_cols is None:
            feature_cols = DEFAULT_FEATURES
        
        available_features = [c for c in feature_cols if c in X.columns]
        self.feature_names = available_features
        
        X_data = X[available_features].copy()
        
        # Fit imputer
        self.imputer = SimpleImputer(strategy='median')
        X_imputed = pd.DataFrame(
            self.imputer.fit_transform(X_data),
            columns=available_features,
            index=X_data.index
        )
        
        self.models = []
        np.random.seed(self.random_state)
        
        for i in range(self.n_estimators):
            # Bootstrap sample
            indices = np.random.choice(len(X_imputed), size=len(X_imputed), replace=True)
            X_boot = X_imputed.iloc[indices]
            y_boot = y.iloc[indices]
            
            # Create model
            if self.base_model_type == 'xgboost':
                model = xgb.XGBRegressor(
                    n_estimators=200, max_depth=6, learning_rate=0.1,
                    random_state=self.random_state + i, n_jobs=-1
                )
            elif self.base_model_type == 'lightgbm':
                model = lgb.LGBMRegressor(
                    n_estimators=200, max_depth=6, learning_rate=0.1,
                    random_state=self.random_state + i, n_jobs=-1, verbose=-1
                )
            else:
                model = RandomForestRegressor(
                    n_estimators=100, max_depth=8,
                    random_state=self.random_state + i, n_jobs=-1
                )
            
            model.fit(X_boot, y_boot)
            self.models.append(model)
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict mean of ensemble."""
        predictions = self.predict_all(X)
        return np.mean(predictions, axis=0)
    
    def predict_all(self, X: pd.DataFrame) -> np.ndarray:
        """Get predictions from all ensemble members."""
        X_data = X[self.feature_names].copy()
        X_imputed = pd.DataFrame(
            self.imputer.transform(X_data),
            columns=self.feature_names,
            index=X_data.index
        )
        
        predictions = np.array([m.predict(X_imputed) for m in self.models])
        return predictions
    
    def predict_with_uncertainty(
        self,
        X: pd.DataFrame,
        confidence: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with uncertainty intervals.
        
        Returns
        -------
        Tuple of (mean, lower_bound, upper_bound)
        """
        predictions = self.predict_all(X)
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        # Percentile-based intervals
        alpha = 1 - confidence
        lower = np.percentile(predictions, alpha/2 * 100, axis=0)
        upper = np.percentile(predictions, (1 - alpha/2) * 100, axis=0)
        
        return mean_pred, lower, upper
    
    def save(self, path: Union[str, Path]):
        """Save ensemble to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'models': self.models,
            'feature_names': self.feature_names,
            'imputer': self.imputer,
            'base_model_type': self.base_model_type,
            'n_estimators': self.n_estimators,
        }, path)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'BootstrapEnsemble':
        """Load ensemble from file."""
        data = joblib.load(path)
        ensemble = cls(
            base_model_type=data['base_model_type'],
            n_estimators=data['n_estimators']
        )
        ensemble.models = data['models']
        ensemble.feature_names = data['feature_names']
        ensemble.imputer = data['imputer']
        return ensemble


# ============================================================================
# Utility Functions
# ============================================================================

def compare_models(
    df: pd.DataFrame,
    target_col: str = 'k',
    feature_cols: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Compare multiple model types on the same data.
    
    Returns a DataFrame with metrics for each model type.
    """
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURES
    
    results = []
    model_types = ['ridge', 'randomforest', 'xgboost', 'lightgbm']
    
    for model_type in model_types:
        print(f"\n{'='*50}")
        print(f"Training {model_type}...")
        print('='*50)
        
        try:
            trained = train_model(
                df, target_col, feature_cols,
                model_type=model_type,
                optimize_hyperparams=False,  # Quick comparison
                test_size=test_size,
                random_state=random_state
            )
            
            results.append({
                'model': model_type,
                'train_r2': trained.metrics_train.r2,
                'train_mae': trained.metrics_train.mae,
                'test_r2': trained.metrics_test.r2,
                'test_mae': trained.metrics_test.mae,
                'cv_r2_mean': trained.cv_results.mean_scores['r2'],
                'cv_r2_std': trained.cv_results.std_scores['r2'],
            })
        except Exception as e:
            print(f"Error training {model_type}: {e}")
            results.append({
                'model': model_type,
                'train_r2': np.nan, 'train_mae': np.nan,
                'test_r2': np.nan, 'test_mae': np.nan,
                'cv_r2_mean': np.nan, 'cv_r2_std': np.nan,
            })
    
    return pd.DataFrame(results)


if __name__ == '__main__':
    # Test with synthetic data
    print("Testing model training pipeline...")
    
    # Create dummy data for testing
    np.random.seed(42)
    n = 500
    test_df = pd.DataFrame({
        'crystallinity_pct': np.random.uniform(0, 70, n),
        'Mw_kDa': np.random.uniform(10, 300, n),
        'pH': np.random.uniform(5, 9, n),
        'temperature_C': np.random.uniform(25, 45, n),
        'porosity_pct': np.random.uniform(0, 80, n),
        'LA_ratio': np.random.uniform(0, 100, n),
        'monomer_logP': np.random.uniform(-1, 2, n),
        'monomer_tpsa': np.random.uniform(20, 80, n),
        'hydrophilicity_score': np.random.uniform(-0.5, 1.5, n),
        'ester_density': np.random.uniform(0.01, 0.02, n),
    })
    
    # Synthetic target (rate constant)
    test_df['k'] = 0.01 * np.exp(
        -0.02 * test_df['crystallinity_pct'] 
        - 0.005 * test_df['Mw_kDa']
        + 0.1 * test_df['hydrophilicity_score']
        + np.random.normal(0, 0.1, n)
    )
    
    # Train model
    model = train_model(
        test_df, 
        target_col='k',
        model_type='xgboost',
        optimize_hyperparams=False,
        cv_folds=3
    )
    
    print("\nModel training complete!")
    print(f"Test R²: {model.metrics_test.r2:.4f}")
