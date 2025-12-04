"""
Data schema definitions and validation using Pandera.
Ensures data quality and consistency across the pipeline.
"""

import pandera as pa
from pandera import Column, Check, DataFrameSchema
from pandera.typing import Series
import pandas as pd
from enum import Enum
from typing import Optional


class PolymerType(str, Enum):
    """Valid polymer types."""
    PLA = "PLA"
    PLGA = "PLGA"
    PCL = "PCL"
    PGA = "PGA"
    PDLLA = "PDLLA"
    PLLA = "PLLA"
    OTHER = "OTHER"


class DataSource(str, Enum):
    """Data source categories."""
    LITERATURE = "literature"
    SYNTHETIC = "synthetic"
    EXPERIMENTAL = "experimental"


# Schema for raw extracted data (time-series format)
RawDataSchema = DataFrameSchema(
    columns={
        "paper_id": Column(str, nullable=False),
        "sample_id": Column(str, nullable=False),
        "material_label": Column(str, nullable=True),
        "polymer_type": Column(str, Check.isin([e.value for e in PolymerType]), nullable=False),
        "monomer_ratio": Column(str, nullable=True),  # e.g., "50:50" for PLGA
        "LA_ratio": Column(float, Check.in_range(0, 100), nullable=True),
        "Mw_kDa": Column(float, Check.greater_than(0), nullable=True),
        "Mn_kDa": Column(float, Check.greater_than(0), nullable=True),
        "PDI": Column(float, Check.greater_than(1), nullable=True),  # Polydispersity
        "crystallinity_pct": Column(float, Check.in_range(0, 100), nullable=True),
        "tacticity": Column(str, nullable=True),
        "porosity_pct": Column(float, Check.in_range(0, 100), nullable=True),
        "sample_shape": Column(str, nullable=True),
        "pH": Column(float, Check.in_range(0, 14), nullable=False),
        "temperature_C": Column(float, Check.in_range(0, 100), nullable=False),
        "medium": Column(str, nullable=True),
        "time_days": Column(float, Check.greater_than_or_equal_to(0), nullable=False),
        "mass_loss_pct": Column(float, Check.in_range(0, 100), nullable=True),
        "mass_loss_frac": Column(float, Check.in_range(0, 1), nullable=True),
        "Mw_retention_pct": Column(float, Check.in_range(0, 100), nullable=True),
        "measurement_method": Column(str, nullable=True),
        "source": Column(str, Check.isin([e.value for e in DataSource]), nullable=False),
        "doi": Column(str, nullable=True),
        "notes": Column(str, nullable=True),
    },
    checks=[
        # At least one of mass_loss_pct or mass_loss_frac must be present
        Check(lambda df: df['mass_loss_pct'].notna() | df['mass_loss_frac'].notna(),
              error="Either mass_loss_pct or mass_loss_frac must be provided"),
    ],
    coerce=True,
)


# Schema for processed parametric data (one row per sample)
ParametricDataSchema = DataFrameSchema(
    columns={
        "sample_id": Column(str, nullable=False, unique=True),
        "polymer_type": Column(str, nullable=False),
        "LA_ratio": Column(float, nullable=True),
        "Mw_kDa": Column(float, nullable=True),
        "Mn_kDa": Column(float, nullable=True),
        "crystallinity_pct": Column(float, nullable=True),
        "porosity_pct": Column(float, nullable=True),
        "pH": Column(float, nullable=False),
        "temperature_C": Column(float, nullable=False),
        
        # Computed molecular descriptors
        "monomer_logP": Column(float, nullable=True),
        "monomer_tpsa": Column(float, nullable=True),
        "monomer_hbd": Column(float, nullable=True),
        "monomer_hba": Column(float, nullable=True),
        "ester_density": Column(float, nullable=True),
        "hydrophilicity_score": Column(float, nullable=True),
        
        # Fitted degradation parameters (targets)
        "k": Column(float, Check.greater_than(0), nullable=False),
        "A": Column(float, Check.in_range(0, 1.5), nullable=False),
        "fit_r2": Column(float, Check.in_range(-1, 1), nullable=True),
        
        # Metadata
        "source": Column(str, nullable=False),
        "n_timepoints": Column(int, Check.greater_than(0), nullable=False),
    },
    coerce=True,
)


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw data against schema."""
    return RawDataSchema.validate(df)


def validate_parametric_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate parametric data against schema."""
    return ParametricDataSchema.validate(df)
