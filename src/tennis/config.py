"""
Configuration management for T-OMA.

Settings can be loaded from:
1. Environment variables (prefixed with TOMA_)
2. YAML config files
3. Default values
"""
from __future__ import annotations

from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path
from typing import Optional, Dict, Any
import yaml
import os


class Settings(BaseSettings):
    """Main settings class with environment variable support."""
    
    # Paths
    data_dir: str = Field(default="data", description="Root data directory")
    processed_dir: str = Field(default="data/processed", description="Processed data directory")
    raw_dir: str = Field(default="data/raw", description="Raw data directory")
    external_dir: str = Field(default="external", description="External repos directory")
    
    # Data settings
    tour: str = Field(default="both", description="Tour: 'atp', 'wta', or 'both'")
    include_market_features: bool = Field(default=False, description="Include betting odds features")
    exclude_retirements: bool = Field(default=True, description="Exclude retirement matches")
    
    # Model settings
    seed: int = Field(default=42, description="Random seed for reproducibility")
    calibrator: str = Field(default="platt", description="Calibration method: 'platt', 'isotonic', 'auto'")
    
    # Elo settings
    elo_k_base: float = Field(default=32.0, description="Base K-factor for Elo")
    elo_initial: float = Field(default=1500.0, description="Initial Elo rating")
    elo_decay_half_life: float = Field(default=365.0, description="Days for Elo decay")
    elo_surface_blend: float = Field(default=0.7, description="Weight for surface Elo vs overall")
    
    # Feature settings
    form_window_days: int = Field(default=30, description="Days for form features")
    serve_window: int = Field(default=10, description="Matches for rolling serve stats")
    surface_window: int = Field(default=20, description="Matches for surface form")
    
    # Training settings
    default_folds: int = Field(default=5, description="Default number of CV folds")
    early_stopping_rounds: int = Field(default=50, description="Early stopping patience")
    
    # Numba settings
    use_numba: Optional[bool] = Field(default=None, description="Force Numba usage (None=auto)")
    
    class Config:
        env_prefix = "TOMA_"
        env_file = ".env"
        extra = "ignore"
    
    def get_path(self, name: str) -> Path:
        """Get a path setting as a Path object."""
        return Path(getattr(self, name))


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def load_config(path: Optional[str] = None) -> Settings:
    """
    Load configuration from a YAML file and/or environment.
    
    Args:
        path: Optional path to YAML config file
    
    Returns:
        Settings instance
    """
    global _settings
    
    if path is not None and Path(path).exists():
        config_dict = load_yaml(path)
        _settings = Settings(**config_dict)
    else:
        _settings = Settings()
    
    return _settings


def set_settings(settings: Settings):
    """Set the global settings instance."""
    global _settings
    _settings = settings
