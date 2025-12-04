"""
Model Explainability Module using SHAP.

Provides:
- SHAP value computation for tree-based models
- Feature importance analysis
- Visualization utilities for publication-quality figures
- Physical interpretation validation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not available. Explainability features will be limited.")


# ============================================================================
# SHAP Analysis
# ============================================================================

class ModelExplainer:
    """
    SHAP-based model explainer for polymer degradation models.
    
    Provides comprehensive feature importance analysis and visualization.
    """
    
    def __init__(self, model, feature_names: List[str]):
        """
        Initialize explainer.
        
        Parameters
        ----------
        model : trained model
            XGBoost, LightGBM, or sklearn model
        feature_names : List[str]
            Names of features used by model
        """
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
        self.X_explain = None
        
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required for model explanation")
    
    def compute_shap_values(
        self, 
        X: pd.DataFrame,
        sample_size: Optional[int] = None,
        random_state: int = 42
    ) -> np.ndarray:
        """
        Compute SHAP values for dataset.
        
        Parameters
        ----------
        X : pd.DataFrame
            Data to explain
        sample_size : int, optional
            If provided, sample this many points
        random_state : int
            Random seed for sampling
            
        Returns
        -------
        np.ndarray
            SHAP values array
        """
        X_data = X[self.feature_names].copy()
        
        # Sample if requested
        if sample_size and len(X_data) > sample_size:
            X_data = X_data.sample(n=sample_size, random_state=random_state)
        
        self.X_explain = X_data
        
        # Create appropriate explainer
        model_type = type(self.model).__name__
        
        if 'XGB' in model_type or 'LGBM' in model_type or 'LightGBM' in model_type:
            self.explainer = shap.TreeExplainer(self.model)
        elif 'RandomForest' in model_type or 'GradientBoosting' in model_type:
            self.explainer = shap.TreeExplainer(self.model)
        else:
            # Fallback to kernel explainer (slower)
            background = shap.sample(X_data, min(100, len(X_data)))
            self.explainer = shap.KernelExplainer(self.model.predict, background)
        
        self.shap_values = self.explainer.shap_values(X_data)
        
        return self.shap_values
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get mean absolute SHAP values as feature importance.
        
        Returns
        -------
        pd.DataFrame
            Feature importance ranked by mean |SHAP|
        """
        if self.shap_values is None:
            raise ValueError("Must call compute_shap_values first")
        
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': mean_abs_shap,
            'importance_pct': mean_abs_shap / mean_abs_shap.sum() * 100
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def plot_summary(
        self,
        max_display: int = 10,
        figsize: Tuple[int, int] = (10, 8),
        save_path: Optional[Path] = None
    ):
        """
        Create SHAP summary plot (beeswarm).
        
        Parameters
        ----------
        max_display : int
            Maximum features to display
        figsize : tuple
            Figure size
        save_path : Path, optional
            If provided, save figure to path
        """
        if self.shap_values is None:
            raise ValueError("Must call compute_shap_values first")
        
        plt.figure(figsize=figsize)
        shap.summary_plot(
            self.shap_values,
            self.X_explain,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False
        )
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        return plt.gcf()
    
    def plot_bar(
        self,
        max_display: int = 10,
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[Path] = None
    ):
        """Create SHAP bar plot of feature importance."""
        if self.shap_values is None:
            raise ValueError("Must call compute_shap_values first")
        
        plt.figure(figsize=figsize)
        shap.summary_plot(
            self.shap_values,
            self.X_explain,
            feature_names=self.feature_names,
            max_display=max_display,
            plot_type='bar',
            show=False
        )
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def plot_dependence(
        self,
        feature: str,
        interaction_feature: Optional[str] = None,
        figsize: Tuple[int, int] = (8, 6),
        save_path: Optional[Path] = None
    ):
        """
        Create SHAP dependence plot for a feature.
        
        Parameters
        ----------
        feature : str
            Feature to plot
        interaction_feature : str, optional
            Feature to color by for interaction
        figsize : tuple
            Figure size
        save_path : Path, optional
            Save path
        """
        if self.shap_values is None:
            raise ValueError("Must call compute_shap_values first")
        
        if feature not in self.feature_names:
            raise ValueError(f"Feature '{feature}' not found")
        
        plt.figure(figsize=figsize)
        
        if interaction_feature:
            shap.dependence_plot(
                feature,
                self.shap_values,
                self.X_explain,
                feature_names=self.feature_names,
                interaction_index=interaction_feature,
                show=False
            )
        else:
            shap.dependence_plot(
                feature,
                self.shap_values,
                self.X_explain,
                feature_names=self.feature_names,
                show=False
            )
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()
    
    def validate_physical_relationships(self) -> Dict[str, Dict]:
        """
        Validate that learned relationships match physical expectations.
        
        Expected relationships for degradation rate k:
        - crystallinity_pct: negative (higher crystallinity = slower)
        - Mw_kDa: negative (higher MW = slower)
        - temperature_C: positive (higher temp = faster)
        - pH: complex (deviation from neutral = faster)
        - hydrophilicity_score: positive (more hydrophilic = faster)
        - porosity_pct: positive (more porous = faster)
        
        Returns
        -------
        Dict
            Validation results for each feature
        """
        if self.shap_values is None:
            raise ValueError("Must call compute_shap_values first")
        
        expected_signs = {
            'crystallinity_pct': 'negative',
            'Mw_kDa': 'negative',
            'temperature_C': 'positive',
            'hydrophilicity_score': 'positive',
            'porosity_pct': 'positive',
            'ester_density': 'positive',
            'monomer_logP': 'negative',  # Higher logP = less hydrophilic
            'monomer_tpsa': 'positive',  # Higher TPSA = more polar
        }
        
        results = {}
        
        for i, feature in enumerate(self.feature_names):
            if feature not in expected_signs:
                continue
            
            # Compute correlation between feature and SHAP value
            feature_values = self.X_explain[feature].values
            shap_vals = self.shap_values[:, i]
            
            # Remove NaN
            valid = ~(np.isnan(feature_values) | np.isnan(shap_vals))
            if valid.sum() < 10:
                continue
            
            correlation = np.corrcoef(feature_values[valid], shap_vals[valid])[0, 1]
            
            expected = expected_signs[feature]
            observed = 'positive' if correlation > 0 else 'negative'
            matches = expected == observed
            
            results[feature] = {
                'expected_sign': expected,
                'observed_sign': observed,
                'correlation': correlation,
                'matches_physics': matches
            }
        
        return results


# ============================================================================
# Visualization Utilities
# ============================================================================

def plot_feature_importance_comparison(
    importance_dict: Dict[str, pd.DataFrame],
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[Path] = None
):
    """
    Compare feature importance across multiple models.
    
    Parameters
    ----------
    importance_dict : Dict[str, pd.DataFrame]
        Dictionary mapping model names to importance DataFrames
    figsize : tuple
        Figure size
    save_path : Path, optional
        Save path
    """
    # Combine importance scores
    all_features = set()
    for df in importance_dict.values():
        all_features.update(df['feature'].values)
    
    combined = pd.DataFrame({'feature': list(all_features)})
    for name, df in importance_dict.items():
        merged = combined.merge(
            df[['feature', 'importance_pct']].rename(columns={'importance_pct': name}),
            on='feature', how='left'
        )
        combined = merged
    
    combined = combined.fillna(0)
    combined['mean_importance'] = combined.iloc[:, 1:].mean(axis=1)
    combined = combined.sort_values('mean_importance', ascending=True)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(combined))
    width = 0.8 / len(importance_dict)
    
    for i, name in enumerate(importance_dict.keys()):
        offset = (i - len(importance_dict)/2 + 0.5) * width
        ax.barh(x + offset, combined[name], width, label=name, alpha=0.8)
    
    ax.set_yticks(x)
    ax.set_yticklabels(combined['feature'])
    ax.set_xlabel('Feature Importance (%)')
    ax.set_title('Feature Importance Comparison Across Models')
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_prediction_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lower: Optional[np.ndarray] = None,
    y_upper: Optional[np.ndarray] = None,
    title: str = 'Predicted vs Actual',
    xlabel: str = 'Actual',
    ylabel: str = 'Predicted',
    figsize: Tuple[int, int] = (8, 8),
    save_path: Optional[Path] = None
):
    """
    Create publication-quality prediction vs actual plot.
    
    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
    y_lower, y_upper : np.ndarray, optional
        Prediction intervals
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    figsize : tuple
        Figure size
    save_path : Path, optional
        Save path
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    margin = (max_val - min_val) * 0.05
    
    ax.plot(
        [min_val - margin, max_val + margin],
        [min_val - margin, max_val + margin],
        'k--', lw=1.5, alpha=0.7, label='Perfect prediction'
    )
    
    # Uncertainty bands
    if y_lower is not None and y_upper is not None:
        # Sort by y_true for proper line plot
        sort_idx = np.argsort(y_true)
        ax.fill_between(
            y_true[sort_idx],
            y_lower[sort_idx],
            y_upper[sort_idx],
            alpha=0.2, color='blue', label='95% CI'
        )
    
    # Scatter points
    ax.scatter(y_true, y_pred, alpha=0.6, s=30, c='steelblue', edgecolors='white', linewidth=0.5)
    
    # Metrics annotation
    from sklearn.metrics import r2_score, mean_absolute_error
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    textstr = f'$R^2$ = {r2:.3f}\nMAE = {mae:.4f}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='lower right')
    
    ax.set_xlim(min_val - margin, max_val + margin)
    ax.set_ylim(min_val - margin, max_val + margin)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[Path] = None
):
    """
    Create residual analysis plots.
    
    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
    figsize : tuple
        Figure size
    save_path : Path, optional
        Save path
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Residuals vs predicted
    axes[0].scatter(y_pred, residuals, alpha=0.5, s=30)
    axes[0].axhline(y=0, color='r', linestyle='--', lw=1.5)
    axes[0].set_xlabel('Predicted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residuals vs Predicted')
    
    # Histogram of residuals
    axes[1].hist(residuals, bins=30, edgecolor='white', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--', lw=1.5)
    axes[1].set_xlabel('Residual Value')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Residual Distribution')
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[2])
    axes[2].set_title('Q-Q Plot')
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_degradation_curves(
    time: np.ndarray,
    curves: Dict[str, np.ndarray],
    uncertainty: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    experimental_data: Optional[pd.DataFrame] = None,
    xlabel: str = 'Time (days)',
    ylabel: str = 'Mass Loss (%)',
    title: str = 'Degradation Curves',
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[Path] = None
):
    """
    Plot degradation curves with optional uncertainty bands and experimental data.
    
    Parameters
    ----------
    time : np.ndarray
        Time points
    curves : Dict[str, np.ndarray]
        Dictionary mapping curve names to mass loss arrays
    uncertainty : Dict[str, Tuple], optional
        Dictionary mapping curve names to (lower, upper) bounds
    experimental_data : pd.DataFrame, optional
        Experimental data with 'time' and 'mass_loss' columns
    xlabel, ylabel : str
        Axis labels
    title : str
        Plot title
    figsize : tuple
        Figure size
    save_path : Path, optional
        Save path
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.tab10.colors
    
    for i, (name, curve) in enumerate(curves.items()):
        color = colors[i % len(colors)]
        
        ax.plot(time, curve * 100, label=name, color=color, lw=2)
        
        if uncertainty and name in uncertainty:
            lower, upper = uncertainty[name]
            ax.fill_between(time, lower * 100, upper * 100, 
                           color=color, alpha=0.2)
    
    if experimental_data is not None:
        ax.scatter(
            experimental_data['time'],
            experimental_data['mass_loss'],
            s=50, c='black', marker='o', label='Experimental',
            zorder=10, edgecolors='white', linewidth=0.5
        )
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax.set_xlim(0, time.max())
    ax.set_ylim(0, None)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


if __name__ == '__main__':
    print("Explainability module loaded successfully!")
    if SHAP_AVAILABLE:
        print("SHAP is available for model explanation.")
    else:
        print("Warning: SHAP not installed. Install with: pip install shap")
