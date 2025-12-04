"""
Curve fitting module for extracting degradation parameters from experimental data.

Fits the parametric model to time-series data and extracts k (rate) and A (asymptote)
parameters that become the ML prediction targets.
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, differential_evolution
from scipy.stats import pearsonr
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import warnings


@dataclass
class FitResult:
    """Results from curve fitting."""
    k: float
    A: float
    k_std: float  # Standard error
    A_std: float
    r_squared: float
    rmse: float
    n_points: int
    success: bool
    message: str = ""


def exponential_model(t: np.ndarray, A: float, k: float) -> np.ndarray:
    """Standard exponential degradation model."""
    return A * (1 - np.exp(-k * t))


def stretched_exponential_model(t: np.ndarray, A: float, k: float, n: float) -> np.ndarray:
    """Stretched exponential (Kohlrausch) model for heterogeneous degradation."""
    return A * (1 - np.exp(-(k * t) ** n))


def fit_degradation_curve(
    time: np.ndarray,
    mass_loss: np.ndarray,
    model: str = 'exponential',
    bounds: Optional[Dict] = None
) -> FitResult:
    """
    Fit degradation model to experimental data.
    
    Parameters
    ----------
    time : array-like
        Time points in days.
    mass_loss : array-like
        Mass loss fraction (0-1) or percentage (0-100).
    model : str
        Model type: 'exponential' or 'stretched'.
    bounds : dict, optional
        Parameter bounds {'A': (min, max), 'k': (min, max)}.
        
    Returns
    -------
    FitResult
        Fitted parameters and quality metrics.
    """
    time = np.asarray(time, dtype=float)
    mass_loss = np.asarray(mass_loss, dtype=float)
    
    # Convert to fraction if needed
    if mass_loss.max() > 1.5:
        mass_loss = mass_loss / 100.0
    
    # Remove NaN and invalid points
    valid = np.isfinite(time) & np.isfinite(mass_loss) & (time >= 0) & (mass_loss >= 0)
    time = time[valid]
    mass_loss = mass_loss[valid]
    
    if len(time) < 3:
        return FitResult(
            k=np.nan, A=np.nan, k_std=np.nan, A_std=np.nan,
            r_squared=np.nan, rmse=np.nan, n_points=len(time),
            success=False, message="Insufficient data points"
        )
    
    # Set bounds
    if bounds is None:
        bounds = {
            'A': (0.01, 1.5),
            'k': (1e-6, 2.0)
        }
    
    # Initial guess from data
    A_init = min(mass_loss.max() * 1.2, 1.0)
    # Estimate k from half-life approximation
    half_max_idx = np.argmin(np.abs(mass_loss - A_init / 2))
    if time[half_max_idx] > 0:
        k_init = np.log(2) / time[half_max_idx]
    else:
        k_init = 0.01
    
    k_init = np.clip(k_init, bounds['k'][0], bounds['k'][1])
    
    try:
        if model == 'exponential':
            popt, pcov = curve_fit(
                exponential_model,
                time, mass_loss,
                p0=[A_init, k_init],
                bounds=([bounds['A'][0], bounds['k'][0]], 
                       [bounds['A'][1], bounds['k'][1]]),
                maxfev=5000
            )
            A, k = popt
            
            # Standard errors from covariance
            perr = np.sqrt(np.diag(pcov))
            A_std, k_std = perr
            
            # Compute predictions
            pred = exponential_model(time, A, k)
            
        elif model == 'stretched':
            # Use differential evolution for global optimization
            def objective(params):
                A, k, n = params
                pred = stretched_exponential_model(time, A, k, n)
                return np.sum((mass_loss - pred) ** 2)
            
            result = differential_evolution(
                objective,
                bounds=[(bounds['A'][0], bounds['A'][1]),
                       (bounds['k'][0], bounds['k'][1]),
                       (0.5, 2.0)],  # n bounds
                seed=42
            )
            A, k, n = result.x
            A_std = k_std = np.nan  # DE doesn't provide covariance
            pred = stretched_exponential_model(time, A, k, n)
        else:
            raise ValueError(f"Unknown model: {model}")
        
        # Quality metrics
        ss_res = np.sum((mass_loss - pred) ** 2)
        ss_tot = np.sum((mass_loss - mass_loss.mean()) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        rmse = np.sqrt(ss_res / len(mass_loss))
        
        return FitResult(
            k=float(k),
            A=float(A),
            k_std=float(k_std),
            A_std=float(A_std),
            r_squared=float(r_squared),
            rmse=float(rmse),
            n_points=len(time),
            success=True
        )
        
    except Exception as e:
        return FitResult(
            k=np.nan, A=np.nan, k_std=np.nan, A_std=np.nan,
            r_squared=np.nan, rmse=np.nan, n_points=len(time),
            success=False, message=str(e)
        )


def fit_all_curves(
    df: pd.DataFrame,
    sample_col: str = 'sample_id',
    time_col: str = 'time_days',
    loss_col: str = 'mass_loss_frac',
    model: str = 'exponential',
    min_r2: float = 0.5
) -> pd.DataFrame:
    """
    Fit degradation model to all samples in a time-series dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Time-series data with multiple samples.
    sample_col : str
        Column identifying unique samples.
    time_col : str
        Column with time values.
    loss_col : str
        Column with mass loss values.
    model : str
        Model type for fitting.
    min_r2 : float
        Minimum R² for a fit to be considered valid.
        
    Returns
    -------
    pd.DataFrame
        One row per sample with fitted parameters.
    """
    results = []
    
    for sample_id, group in df.groupby(sample_col):
        time = group[time_col].values
        loss = group[loss_col].values
        
        fit = fit_degradation_curve(time, loss, model=model)
        
        # Get sample metadata (first row)
        meta = group.iloc[0].to_dict()
        
        # Combine
        result = {
            sample_col: sample_id,
            'k': fit.k,
            'A': fit.A,
            'k_std': fit.k_std,
            'A_std': fit.A_std,
            'fit_r2': fit.r_squared,
            'fit_rmse': fit.rmse,
            'n_timepoints': fit.n_points,
            'fit_success': fit.success,
            'fit_message': fit.message,
        }
        
        # Add metadata columns
        exclude_cols = {time_col, loss_col, 'mass_loss_pct'}
        for col, val in meta.items():
            if col not in result and col not in exclude_cols:
                result[col] = val
        
        results.append(result)
    
    result_df = pd.DataFrame(results)
    
    # Filter poor fits
    n_before = len(result_df)
    result_df = result_df[
        (result_df['fit_success'] == True) & 
        (result_df['fit_r2'] >= min_r2)
    ]
    n_after = len(result_df)
    
    if n_before > n_after:
        warnings.warn(f"Filtered {n_before - n_after} samples with poor fits (R² < {min_r2})")
    
    return result_df


def reconstruct_curve(
    k: float,
    A: float,
    time_points: np.ndarray = None,
    max_time: float = 365,
    n_points: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct degradation curve from fitted parameters.
    
    Parameters
    ----------
    k : float
        Rate constant.
    A : float
        Asymptotic mass loss.
    time_points : array, optional
        Specific time points. If None, generates evenly spaced.
    max_time : float
        Maximum time if generating points.
    n_points : int
        Number of points if generating.
        
    Returns
    -------
    tuple
        (time_array, mass_loss_array)
    """
    if time_points is None:
        time_points = np.linspace(0, max_time, n_points)
    
    mass_loss = exponential_model(time_points, A, k)
    
    return time_points, mass_loss
