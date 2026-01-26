"""
Elo-based prediction model with probability calibration.

Uses pre-computed Elo ratings to predict match outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


class EloModel(BaseEstimator, ClassifierMixin):
    """
    Elo-based match predictor.
    
    Uses the logistic Elo formula to compute win probabilities,
    with optional Platt scaling or isotonic calibration.
    
    Parameters:
        scale: Elo scale parameter (default 400 for standard Elo)
        calibration: Calibration method ('none', 'platt', 'isotonic')
        blend_surface: Weight for surface-specific Elo (vs overall)
    """
    
    def __init__(
        self,
        scale: float = 400.0,
        calibration: str = "platt",
        blend_surface: float = 0.7,
    ):
        self.scale = scale
        self.calibration = calibration
        self.blend_surface = blend_surface
        self.calibrator_ = None
        self.is_fitted_ = False
        self._default_elo = 1500.0  # Default for imputation
    
    def _get_elo_columns(self, X: np.ndarray, feature_names: Optional[list] = None):
        """Identify Elo-related columns."""
        if feature_names is None:
            # Assume first 4 columns are: a_elo, b_elo, a_elo_surface, b_elo_surface
            return {
                "a_elo": 0,
                "b_elo": 1,
                "a_elo_surface": 2 if X.shape[1] > 2 else 0,
                "b_elo_surface": 3 if X.shape[1] > 3 else 1,
            }
        
        # Find by name
        cols = {}
        for i, name in enumerate(feature_names):
            name_lower = name.lower()
            if "a_elo" in name_lower and "surface" not in name_lower:
                cols["a_elo"] = i
            elif "b_elo" in name_lower and "surface" not in name_lower:
                cols["b_elo"] = i
            elif "a_elo" in name_lower and "surface" in name_lower:
                cols["a_elo_surface"] = i
            elif "b_elo" in name_lower and "surface" in name_lower:
                cols["b_elo_surface"] = i
        
        return cols
    
    def _impute_nan(self, X: np.ndarray) -> np.ndarray:
        """Replace NaN values with default Elo."""
        X = X.copy()
        X = np.nan_to_num(X, nan=self._default_elo)
        return X
    
    def _raw_proba(self, X: np.ndarray) -> np.ndarray:
        """Compute raw Elo probability."""
        # Impute NaN values
        X = self._impute_nan(X)
        
        # Use simple difference model if we can't identify columns
        if X.shape[1] >= 4:
            # Blend surface and overall Elo
            a_elo = self.blend_surface * X[:, 2] + (1 - self.blend_surface) * X[:, 0]
            b_elo = self.blend_surface * X[:, 3] + (1 - self.blend_surface) * X[:, 1]
        elif X.shape[1] >= 2:
            a_elo = X[:, 0]
            b_elo = X[:, 1]
        else:
            # Single column = Elo difference
            return 1.0 / (1.0 + 10.0 ** (-X[:, 0] / self.scale))
        
        diff = a_elo - b_elo
        return 1.0 / (1.0 + 10.0 ** (-diff / self.scale))
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fit calibration model on training data.
        
        Args:
            X: Feature array with Elo ratings
            y: Binary target (1 if player A won)
        """
        raw_proba = self._raw_proba(X)
        
        # Also filter out any remaining NaN in y
        valid_mask = ~np.isnan(raw_proba) & ~np.isnan(y)
        raw_proba_valid = raw_proba[valid_mask]
        y_valid = y[valid_mask]
        
        if len(y_valid) == 0:
            self.calibrator_ = None
            self.is_fitted_ = True
            self.classes_ = np.array([0, 1])
            return self
        
        if self.calibration == "platt":
            # Platt scaling via logistic regression
            self.calibrator_ = LogisticRegression(C=1.0, solver="lbfgs")
            self.calibrator_.fit(raw_proba_valid.reshape(-1, 1), y_valid)
        elif self.calibration == "isotonic":
            # Isotonic regression
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip")
            self.calibrator_.fit(raw_proba_valid, y_valid)
        else:
            self.calibrator_ = None
        
        self.is_fitted_ = True
        self.classes_ = np.array([0, 1])
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict calibrated win probabilities.
        
        Returns:
            Array of shape (n_samples, 2) with [P(y=0), P(y=1)]
        """
        raw_proba = self._raw_proba(X)
        
        if self.calibrator_ is not None:
            if isinstance(self.calibrator_, LogisticRegression):
                proba = self.calibrator_.predict_proba(raw_proba.reshape(-1, 1))[:, 1]
            else:
                proba = self.calibrator_.predict(raw_proba)
        else:
            proba = raw_proba
        
        return np.column_stack([1 - proba, proba])
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(int)


class EloExpectedModel(BaseEstimator, ClassifierMixin):
    """
    Simple model that uses pre-computed Elo expected score directly.
    
    Expects a single feature column: elo_exp_a (expected score for player A).
    """
    
    def __init__(self, calibration: str = "none"):
        self.calibration = calibration
        self.calibrator_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit optional calibrator."""
        # X should be the expected score column
        raw = X[:, 0] if X.ndim > 1 else X
        
        if self.calibration == "platt":
            self.calibrator_ = LogisticRegression(C=1.0, solver="lbfgs")
            self.calibrator_.fit(raw.reshape(-1, 1), y)
        elif self.calibration == "isotonic":
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip")
            self.calibrator_.fit(raw, y)
        
        self.classes_ = np.array([0, 1])
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = X[:, 0] if X.ndim > 1 else X
        
        if self.calibrator_ is not None:
            if isinstance(self.calibrator_, LogisticRegression):
                proba = self.calibrator_.predict_proba(raw.reshape(-1, 1))[:, 1]
            else:
                proba = self.calibrator_.predict(raw)
        else:
            proba = raw
        
        return np.column_stack([1 - proba, proba])
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
