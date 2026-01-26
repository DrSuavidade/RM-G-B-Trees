"""
Model registry for creating and managing models.
"""
from __future__ import annotations

from typing import Dict, Any, List, Optional
from sklearn.base import BaseEstimator


# Registry of available models
_MODELS = {}


def register_model(name: str):
    """Decorator to register a model class."""
    def decorator(cls):
        _MODELS[name] = cls
        return cls
    return decorator


def get_model(name: str, **kwargs) -> BaseEstimator:
    """
    Get a model instance by name.
    
    Args:
        name: Model name ('elo', 'gbdt', 'lgbm', etc.)
        **kwargs: Model parameters
    
    Returns:
        Model instance
    """
    name = name.lower()
    
    if name in ("elo", "elo_model"):
        from tennis.models.elo import EloModel
        return EloModel(**kwargs)
    
    elif name in ("elo_exp", "elo_expected"):
        from tennis.models.elo import EloExpectedModel
        return EloExpectedModel(**kwargs)
    
    elif name in ("gbdt", "lgbm", "lightgbm"):
        from tennis.models.gbdt_lgbm import LightGBMModel
        return LightGBMModel(**kwargs)
    
    elif name in ("logistic", "lr"):
        from sklearn.linear_model import LogisticRegression
        default_params = {"C": 1.0, "solver": "lbfgs", "max_iter": 1000}
        default_params.update(kwargs)
        return LogisticRegression(**default_params)
    
    elif name in ("rf", "random_forest"):
        from sklearn.ensemble import RandomForestClassifier
        default_params = {"n_estimators": 100, "max_depth": 10, "random_state": 42}
        default_params.update(kwargs)
        return RandomForestClassifier(**default_params)
    
    elif name in _MODELS:
        return _MODELS[name](**kwargs)
    
    else:
        raise ValueError(f"Unknown model: {name}. Available: elo, gbdt, logistic, rf")


def list_models() -> List[str]:
    """List available model names."""
    return ["elo", "elo_exp", "gbdt", "logistic", "rf"] + list(_MODELS.keys())


def create_model_ensemble(
    model_names: List[str],
    model_configs: Optional[Dict[str, Dict]] = None,
) -> Dict[str, BaseEstimator]:
    """
    Create a dictionary of models for ensemble training.
    
    Args:
        model_names: List of model names
        model_configs: Optional dict of model_name -> kwargs
    
    Returns:
        Dictionary of model_name -> model instance
    """
    model_configs = model_configs or {}
    
    models = {}
    for name in model_names:
        config = model_configs.get(name, {})
        models[name] = get_model(name, **config)
    
    return models


# Pre-configured model combinations
MODEL_PRESETS = {
    "basic": ["elo"],
    "standard": ["elo", "gbdt"],
    "full": ["elo", "gbdt", "logistic"],
}


def get_preset_models(preset: str) -> Dict[str, BaseEstimator]:
    """Get a pre-configured set of models."""
    if preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(MODEL_PRESETS.keys())}")
    
    return create_model_ensemble(MODEL_PRESETS[preset])
