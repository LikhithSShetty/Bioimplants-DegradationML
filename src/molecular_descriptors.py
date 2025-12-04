"""
Molecular descriptor computation using RDKit.
Computes polymer-relevant descriptors from monomer structures.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import warnings

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    warnings.warn("RDKit not available. Molecular descriptors will use fallback values.")


@dataclass
class MonomerDescriptors:
    """Container for monomer-level molecular descriptors."""
    mol_weight: float
    logP: float  # Crippen LogP
    tpsa: float  # Topological Polar Surface Area
    hbd: int     # H-bond donors
    hba: int     # H-bond acceptors
    rotatable_bonds: int
    aromatic_rings: int
    ester_count: int
    
    def to_dict(self) -> Dict:
        return {
            'monomer_mw': self.mol_weight,
            'monomer_logP': self.logP,
            'monomer_tpsa': self.tpsa,
            'monomer_hbd': self.hbd,
            'monomer_hba': self.hba,
            'monomer_rotatable': self.rotatable_bonds,
            'monomer_aromatic': self.aromatic_rings,
            'ester_count': self.ester_count,
        }


# Pre-computed descriptors for common monomers (fallback)
KNOWN_MONOMERS = {
    'PLA': MonomerDescriptors(
        mol_weight=72.06, logP=-0.18, tpsa=46.53,
        hbd=1, hba=3, rotatable_bonds=1, aromatic_rings=0, ester_count=1
    ),
    'PGA': MonomerDescriptors(
        mol_weight=58.04, logP=-1.07, tpsa=46.53,
        hbd=1, hba=3, rotatable_bonds=1, aromatic_rings=0, ester_count=1
    ),
    'PCL': MonomerDescriptors(
        mol_weight=114.14, logP=1.02, tpsa=26.30,
        hbd=0, hba=2, rotatable_bonds=5, aromatic_rings=0, ester_count=1
    ),
}


def compute_monomer_descriptors(smiles: str) -> Optional[MonomerDescriptors]:
    """
    Compute molecular descriptors from SMILES string.
    
    Parameters
    ----------
    smiles : str
        SMILES representation of monomer.
        
    Returns
    -------
    MonomerDescriptors or None
        Computed descriptors, or None if computation fails.
    """
    if not RDKIT_AVAILABLE:
        return None
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        warnings.warn(f"Failed to parse SMILES: {smiles}")
        return None
    
    # Count ester groups (C(=O)O pattern)
    ester_pattern = Chem.MolFromSmarts('[CX3](=O)[OX2]')
    ester_count = len(mol.GetSubstructMatches(ester_pattern)) if ester_pattern else 0
    
    return MonomerDescriptors(
        mol_weight=Descriptors.MolWt(mol),
        logP=Crippen.MolLogP(mol),
        tpsa=Descriptors.TPSA(mol),
        hbd=Lipinski.NumHDonors(mol),
        hba=Lipinski.NumHAcceptors(mol),
        rotatable_bonds=Descriptors.NumRotatableBonds(mol),
        aromatic_rings=Descriptors.NumAromaticRings(mol),
        ester_count=ester_count,
    )


def get_polymer_descriptors(
    polymer_type: str,
    la_ratio: Optional[float] = None,
    smiles: Optional[str] = None
) -> Dict[str, float]:
    """
    Get molecular descriptors for a polymer, handling copolymers.
    
    Parameters
    ----------
    polymer_type : str
        Polymer type (PLA, PLGA, PCL, etc.)
    la_ratio : float, optional
        Lactic acid ratio for PLGA (0-100). Required for PLGA.
    smiles : str, optional
        Custom SMILES for the monomer.
        
    Returns
    -------
    dict
        Dictionary of descriptor names to values.
    """
    polymer_type = polymer_type.upper()
    
    # Handle copolymers (PLGA)
    if polymer_type == 'PLGA':
        if la_ratio is None:
            la_ratio = 50.0  # Default to 50:50
        
        pla_desc = KNOWN_MONOMERS['PLA']
        pga_desc = KNOWN_MONOMERS['PGA']
        
        # Weighted average based on molar ratio
        la_frac = la_ratio / 100.0
        ga_frac = 1.0 - la_frac
        
        return {
            'monomer_mw': la_frac * pla_desc.mol_weight + ga_frac * pga_desc.mol_weight,
            'monomer_logP': la_frac * pla_desc.logP + ga_frac * pga_desc.logP,
            'monomer_tpsa': la_frac * pla_desc.tpsa + ga_frac * pga_desc.tpsa,
            'monomer_hbd': la_frac * pla_desc.hbd + ga_frac * pga_desc.hbd,
            'monomer_hba': la_frac * pla_desc.hba + ga_frac * pga_desc.hba,
            'ester_count': 1,  # Per repeat unit
            'ester_density': 1.0 / (la_frac * pla_desc.mol_weight + ga_frac * pga_desc.mol_weight),
        }
    
    # Single polymer types
    if smiles and RDKIT_AVAILABLE:
        desc = compute_monomer_descriptors(smiles)
        if desc:
            result = desc.to_dict()
            result['ester_density'] = desc.ester_count / desc.mol_weight
            return result
    
    # Fallback to known values
    if polymer_type in KNOWN_MONOMERS:
        desc = KNOWN_MONOMERS[polymer_type]
        result = desc.to_dict()
        result['ester_density'] = desc.ester_count / desc.mol_weight
        return result
    
    # Unknown polymer - return NaN
    warnings.warn(f"Unknown polymer type: {polymer_type}")
    return {
        'monomer_mw': np.nan,
        'monomer_logP': np.nan,
        'monomer_tpsa': np.nan,
        'monomer_hbd': np.nan,
        'monomer_hba': np.nan,
        'ester_count': np.nan,
        'ester_density': np.nan,
    }


def compute_hydrophilicity_score(
    logP: float,
    tpsa: float,
    hbd: float,
    hba: float
) -> float:
    """
    Compute composite hydrophilicity score.
    
    Higher values indicate more hydrophilic (faster water uptake).
    
    Parameters
    ----------
    logP : float
        Crippen LogP (lower = more hydrophilic)
    tpsa : float
        Topological polar surface area (higher = more polar)
    hbd : float
        Number of H-bond donors
    hba : float
        Number of H-bond acceptors
        
    Returns
    -------
    float
        Normalized hydrophilicity score (typically 0-1 range).
    """
    # Combine factors with empirically chosen weights
    # Normalize each component to similar scales
    logP_term = -logP / 5.0  # Invert: lower logP = higher hydrophilicity
    tpsa_term = tpsa / 150.0  # Normalize by typical max TPSA
    hb_term = (hbd + 0.5 * hba) / 10.0  # H-bonding capacity
    
    score = 0.4 * logP_term + 0.3 * tpsa_term + 0.3 * hb_term
    
    # Clamp to reasonable range
    return float(np.clip(score, -1, 2))


def add_molecular_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add molecular descriptor columns to a dataframe.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'polymer_type' column, optionally 'LA_ratio'.
        
    Returns
    -------
    pd.DataFrame
        DataFrame with added molecular descriptor columns.
    """
    df = df.copy()
    
    # Compute descriptors for each row
    desc_records = []
    for idx, row in df.iterrows():
        polymer_type = row.get('polymer_type', 'OTHER')
        la_ratio = row.get('LA_ratio', None)
        
        desc = get_polymer_descriptors(polymer_type, la_ratio)
        desc_records.append(desc)
    
    desc_df = pd.DataFrame(desc_records, index=df.index)
    
    # Add hydrophilicity score
    desc_df['hydrophilicity_score'] = desc_df.apply(
        lambda r: compute_hydrophilicity_score(
            r.get('monomer_logP', 0),
            r.get('monomer_tpsa', 0),
            r.get('monomer_hbd', 0),
            r.get('monomer_hba', 0)
        ),
        axis=1
    )
    
    # Merge with original dataframe
    for col in desc_df.columns:
        if col not in df.columns:
            df[col] = desc_df[col]
    
    return df
