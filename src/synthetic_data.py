"""
Synthetic degradation curve generation using physically-motivated models.

The synthetic data serves to:
1. Fill sparse regions of the experimental feature space
2. Help ML learn continuous physical relationships
3. Provide training data for model development before literature extraction

All synthetic data is explicitly labeled and validated against known degradation physics.
"""

import numpy as np
import pandas as pd
from scipy.stats import qmc
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings

from .config_loader import get_config
from .molecular_descriptors import get_polymer_descriptors, compute_hydrophilicity_score


@dataclass
class DegradationParameters:
    """Parameters for the degradation kinetic model."""
    k: float  # Rate constant (1/days)
    A: float  # Asymptotic mass loss fraction (0-1)
    n: float  # Shape parameter for flexibility (default 1)
    lag: float  # Lag time before onset (days)


def degradation_model(
    t: np.ndarray,
    k: float,
    A: float,
    n: float = 1.0,
    lag: float = 0.0
) -> np.ndarray:
    """
    Compute mass loss fraction over time using modified exponential model.
    
    Model: mass_loss(t) = A * (1 - exp(-(k * max(t-lag, 0))^n))
    
    This model captures:
    - Asymptotic behavior (mass loss plateaus)
    - Rate dependence on material/environment
    - Optional lag phase (induction period)
    - Flexible shape via exponent n
    
    Parameters
    ----------
    t : array-like
        Time points in days.
    k : float
        Rate constant (1/days). Higher = faster degradation.
    A : float
        Asymptotic mass loss fraction (0-1). Maximum achievable mass loss.
    n : float
        Shape parameter. n=1 gives standard exponential, n>1 gives sigmoidal.
    lag : float
        Lag time before degradation onset (days).
        
    Returns
    -------
    np.ndarray
        Mass loss fraction at each time point.
    """
    t = np.asarray(t)
    t_effective = np.maximum(t - lag, 0)
    mass_loss = A * (1 - np.exp(-(k * t_effective) ** n))
    return np.clip(mass_loss, 0, 1)


def compute_rate_constant(
    crystallinity_pct: float,
    Mw_kDa: float,
    pH: float,
    temperature_C: float,
    hydrophilicity_score: float,
    porosity_pct: float = 0.0,
    config: Optional[Dict] = None
) -> float:
    """
    Compute degradation rate constant from material/environmental features.
    
    Based on established degradation physics:
    - Amorphous regions degrade faster than crystalline
    - Lower MW chains have more end groups, faster hydrolysis
    - pH affects catalysis (both acid and base)
    - Temperature follows Arrhenius-like behavior
    - Hydrophilic materials absorb water faster
    - Porosity increases surface area
    
    Parameters
    ----------
    crystallinity_pct : float
        Percent crystallinity (0-100).
    Mw_kDa : float
        Weight-average molecular weight in kDa.
    pH : float
        Medium pH.
    temperature_C : float
        Temperature in Celsius.
    hydrophilicity_score : float
        Computed hydrophilicity score.
    porosity_pct : float
        Sample porosity percentage.
    config : dict, optional
        Override default coefficients.
        
    Returns
    -------
    float
        Rate constant k (1/days).
    """
    if config is None:
        cfg = get_config()
        coef = cfg.degradation_model['coefficients']
    else:
        coef = config
    
    # Compute log(k) as sum of contributions
    log_k = coef['a0']  # Baseline
    
    # Amorphous fraction effect (more amorphous = faster)
    amorphous_frac = 1 - crystallinity_pct / 100.0
    log_k += coef['a2'] * amorphous_frac
    
    # Molecular weight effect (inverse relationship, end-group effect)
    # Normalize by 100 kDa reference
    log_k += coef['a3'] / max(Mw_kDa, 1.0)
    
    # Temperature effect (Arrhenius-like, reference 37°C)
    log_k += coef['a4'] * (temperature_C - 37) / 10.0
    
    # pH effect (deviation from neutral accelerates degradation)
    # Both acid and base catalyzed hydrolysis
    log_k += coef['a5'] * abs(7.4 - pH)
    
    # Hydrophilicity effect
    log_k += coef['a1'] * hydrophilicity_score
    
    # Porosity effect (more surface area)
    if porosity_pct > 0:
        log_k += 0.5 * np.log1p(porosity_pct / 50.0)
    
    k = np.exp(log_k)
    
    # Physical bounds
    k = np.clip(k, 1e-6, 1.0)  # Between ~1000 years and 1 day half-life
    
    return float(k)


def compute_asymptotic_loss(
    crystallinity_pct: float,
    polymer_type: str
) -> float:
    """
    Compute asymptotic mass loss fraction.
    
    Crystalline regions may not fully degrade in typical timeframes.
    
    Parameters
    ----------
    crystallinity_pct : float
        Percent crystallinity.
    polymer_type : str
        Polymer type identifier.
        
    Returns
    -------
    float
        Asymptotic mass loss fraction (0-1).
    """
    # Base: fully amorphous material can degrade completely
    # Crystalline regions resist degradation
    # Some polymers (like PCL) have slower crystalline degradation
    
    base_A = 1.0 - 0.3 * (crystallinity_pct / 100.0)
    
    # PCL crystalline regions are more resistant
    if polymer_type.upper() == 'PCL':
        base_A *= 0.9
    
    return float(np.clip(base_A, 0.3, 1.0))


def generate_single_sample(
    polymer_type: str,
    crystallinity_pct: float,
    Mw_kDa: float,
    pH: float,
    temperature_C: float,
    porosity_pct: float = 0.0,
    LA_ratio: Optional[float] = None,
    time_points: np.ndarray = None,
    add_noise: bool = True,
    k_noise_std: float = 0.15,
    measurement_noise_std: float = 0.02,
    seed: int = None
) -> Tuple[Dict, pd.DataFrame]:
    """
    Generate a single synthetic degradation curve with metadata.
    
    Parameters
    ----------
    polymer_type : str
        Polymer type (PLA, PLGA, PCL, etc.)
    crystallinity_pct : float
        Percent crystallinity.
    Mw_kDa : float
        Molecular weight in kDa.
    pH : float
        Medium pH.
    temperature_C : float
        Temperature in Celsius.
    porosity_pct : float
        Sample porosity.
    LA_ratio : float, optional
        Lactic acid ratio for PLGA.
    time_points : array, optional
        Time points to evaluate. Default: 0-365 days.
    add_noise : bool
        Add realistic measurement noise.
    k_noise_std : float
        Standard deviation for parameter noise (log-normal on k). Default 0.15.
    measurement_noise_std : float
        Standard deviation for measurement noise. Default 0.02.
    seed : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    tuple
        (metadata_dict, curve_dataframe)
    """
    if seed is not None:
        np.random.seed(seed)
    
    config = get_config()
    
    if time_points is None:
        time_points = np.linspace(0, 365, 50)
    
    # Get molecular descriptors
    mol_desc = get_polymer_descriptors(polymer_type, LA_ratio)
    
    hydrophilicity = compute_hydrophilicity_score(
        mol_desc.get('monomer_logP', 0),
        mol_desc.get('monomer_tpsa', 0),
        mol_desc.get('monomer_hbd', 0),
        mol_desc.get('monomer_hba', 0)
    )
    
    # Compute degradation parameters
    k = compute_rate_constant(
        crystallinity_pct=crystallinity_pct,
        Mw_kDa=Mw_kDa,
        pH=pH,
        temperature_C=temperature_C,
        hydrophilicity_score=hydrophilicity,
        porosity_pct=porosity_pct
    )
    
    A = compute_asymptotic_loss(crystallinity_pct, polymer_type)
    
    # Add parameter noise for realism
    if add_noise:
        k *= np.exp(np.random.normal(0, k_noise_std))
        k = np.clip(k, 1e-6, 1.0)
    
    # Generate curve
    mass_loss = degradation_model(time_points, k, A)
    
    # Add measurement noise
    if add_noise:
        noise = np.random.normal(0, measurement_noise_std, len(time_points))
        mass_loss = np.clip(mass_loss + noise, 0, 1)
    
    # Metadata
    metadata = {
        'polymer_type': polymer_type,
        'crystallinity_pct': crystallinity_pct,
        'Mw_kDa': Mw_kDa,
        'pH': pH,
        'temperature_C': temperature_C,
        'porosity_pct': porosity_pct,
        'LA_ratio': LA_ratio,
        'k': k,
        'A': A,
        'hydrophilicity_score': hydrophilicity,
        **mol_desc,
    }
    
    # Curve data
    curve_df = pd.DataFrame({
        'time_days': time_points,
        'mass_loss_frac': mass_loss,
        'mass_loss_pct': mass_loss * 100,
    })
    
    return metadata, curve_df


def generate_synthetic_dataset(
    n_samples: int = 1000,
    seed: int = 42,
    include_time_series: bool = False,
    noise_level: float = 0.15,
    measurement_noise: float = 0.02
) -> pd.DataFrame:
    """
    Generate complete synthetic dataset using Latin Hypercube Sampling.
    
    Parameters
    ----------
    n_samples : int
        Number of synthetic samples to generate.
    seed : int
        Random seed for reproducibility.
    include_time_series : bool
        If True, return time-series format. If False, return parametric format.
    noise_level : float
        Standard deviation for parameter noise (log-normal on k). Default 0.15 (15%).
    measurement_noise : float
        Standard deviation for measurement noise. Default 0.02 (2%).
        
    Returns
    -------
    pd.DataFrame
        Synthetic dataset with all features and degradation data.
    """
    np.random.seed(seed)
    config = get_config()
    ranges = config.data['synthetic']['feature_ranges']
    
    # Latin Hypercube Sampling for better coverage
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    samples = sampler.random(n=n_samples)
    
    # Scale samples to feature ranges
    # Dimensions: crystallinity, Mw, pH, temperature, porosity, LA_ratio
    crystallinity = qmc.scale(samples[:, 0:1], ranges['crystallinity_pct'][0], ranges['crystallinity_pct'][1]).flatten()
    Mw = qmc.scale(samples[:, 1:2], ranges['Mw_kDa'][0], ranges['Mw_kDa'][1]).flatten()
    pH = qmc.scale(samples[:, 2:3], ranges['pH'][0], ranges['pH'][1]).flatten()
    temperature = qmc.scale(samples[:, 3:4], ranges['temperature_C'][0], ranges['temperature_C'][1]).flatten()
    porosity = qmc.scale(samples[:, 4:5], ranges['porosity_pct'][0], ranges['porosity_pct'][1]).flatten()
    LA_ratio = qmc.scale(samples[:, 5:6], ranges['LA_ratio'][0], ranges['LA_ratio'][1]).flatten()
    
    # Assign polymer types with realistic distribution
    polymer_types = np.random.choice(
        ['PLA', 'PLGA', 'PCL', 'PGA'],
        size=n_samples,
        p=[0.35, 0.40, 0.20, 0.05]  # PLGA most common
    )
    
    # Generate samples
    all_metadata = []
    all_curves = []
    
    time_points = np.linspace(0, config.data['synthetic']['max_time_days'],
                              config.data['synthetic']['time_points'])
    
    for i in range(n_samples):
        # Only use LA_ratio for PLGA
        la_val = LA_ratio[i] if polymer_types[i] == 'PLGA' else None
        
        metadata, curve = generate_single_sample(
            polymer_type=polymer_types[i],
            crystallinity_pct=crystallinity[i],
            Mw_kDa=Mw[i],
            pH=pH[i],
            temperature_C=temperature[i],
            porosity_pct=porosity[i],
            LA_ratio=la_val,
            time_points=time_points,
            add_noise=True,
            k_noise_std=noise_level,
            measurement_noise_std=measurement_noise,
            seed=seed + i
        )
        
        # Add identifiers
        sample_id = f"SYN_{i:05d}"
        metadata['sample_id'] = sample_id
        metadata['paper_id'] = 'SYNTHETIC'
        metadata['source'] = 'synthetic'
        metadata['n_timepoints'] = len(time_points)
        
        all_metadata.append(metadata)
        
        if include_time_series:
            curve['sample_id'] = sample_id
            all_curves.append(curve)
    
    if include_time_series:
        # Return time-series format (multiple rows per sample)
        metadata_df = pd.DataFrame(all_metadata)
        curves_df = pd.concat(all_curves, ignore_index=True)
        result = curves_df.merge(metadata_df, on='sample_id')
        return result
    else:
        # Return parametric format (one row per sample)
        return pd.DataFrame(all_metadata)


if __name__ == '__main__':
    # Test generation
    print("Generating synthetic dataset...")
    df = generate_synthetic_dataset(n_samples=100, seed=42)
    print(f"Generated {len(df)} samples")
    print(df.head())
    print("\nFeature statistics:")
    print(df.describe())
