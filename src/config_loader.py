"""
Configuration loader with validation and path resolution.
"""

import yaml
from pathlib import Path
from typing import Any, Dict
from dataclasses import dataclass
import numpy as np


@dataclass
class Config:
    """Type-safe configuration container."""
    
    project: Dict[str, Any]
    data: Dict[str, Any]
    polymers: Dict[str, Any]
    model: Dict[str, Any]
    degradation_model: Dict[str, Any]
    evaluation: Dict[str, Any]
    
    _base_path: Path = None
    
    def get_path(self, *parts: str) -> Path:
        """Resolve path relative to project root."""
        return self._base_path / Path(*parts)
    
    @property
    def seed(self) -> int:
        return self.project.get('random_seed', 42)
    
    def set_seed(self):
        """Set random seeds for reproducibility."""
        np.random.seed(self.seed)
        try:
            import torch
            torch.manual_seed(self.seed)
        except ImportError:
            pass


def load_config(config_path: str = None) -> Config:
    """
    Load configuration from YAML file.
    
    Parameters
    ----------
    config_path : str, optional
        Path to config file. If None, uses default location.
        
    Returns
    -------
    Config
        Validated configuration object.
    """
    if config_path is None:
        # Find config relative to this file
        base_path = Path(__file__).parent.parent
        config_path = base_path / "config.yaml"
    else:
        config_path = Path(config_path)
        base_path = config_path.parent
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        raw_config = yaml.safe_load(f)
    
    config = Config(
        project=raw_config.get('project', {}),
        data=raw_config.get('data', {}),
        polymers=raw_config.get('polymers', {}),
        model=raw_config.get('model', {}),
        degradation_model=raw_config.get('degradation_model', {}),
        evaluation=raw_config.get('evaluation', {}),
    )
    config._base_path = base_path
    
    return config


# Singleton pattern for global config access
_CONFIG: Config = None

def get_config() -> Config:
    """Get global configuration instance."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG
