"""
Ensemble stacking methods for combining model predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Literal
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import joblib
from pathlib import Path


class StackingEnsemble(BaseEstimator, ClassifierMixin):
    """
    Stacking ensemble that combines predictions from multiple models.
    
    Strategies:
    - 'mean': Simple average of predictions
    - 'geometric': Geometric mean (good for calibrated probabilities)
    - 'logistic': Train logistic regression on predictions
    - 'isotonic': Isotonic regression stacking
    - 'weighted': Learned weights per model
    
    Parameters:
        strategy: Combination strategy
        calibrate_output: Whether to calibrate final predictions
    """
    
    def __init__(
        self,
        strategy: Literal["mean", "geometric", "logistic", "isotonic", "weighted"] = "logistic",
        calibrate_output: bool = True,
    ):
        self.strategy = strategy
        self.calibrate_output = calibrate_output
        self.meta_model_ = None
        self.weights_ = None
        self.calibrator_ = None
        self.model_names_ = None
    
    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y: np.ndarray,
    ):
        """
        Fit the stacking ensemble.
        
        Args:
            predictions: Dict of model_name -> prediction array
            y: True labels
        """
        self.model_names_ = list(predictions.keys())
        
        # Stack predictions into matrix
        X = np.column_stack([predictions[name] for name in self.model_names_])
        
        if self.strategy == "mean":
            # No training needed
            self.weights_ = np.ones(len(self.model_names_)) / len(self.model_names_)
        
        elif self.strategy == "geometric":
            # No training needed
            pass
        
        elif self.strategy == "logistic":
            self.meta_model_ = LogisticRegression(C=1.0, solver="lbfgs")
            self.meta_model_.fit(X, y)
        
        elif self.strategy == "isotonic":
            # Average first, then isotonic
            avg_pred = X.mean(axis=1)
            self.meta_model_ = IsotonicRegression(out_of_bounds="clip")
            self.meta_model_.fit(avg_pred, y)
        
        elif self.strategy == "weighted":
            # Learn optimal weights via logistic regression
            self.meta_model_ = LogisticRegression(C=1.0, solver="lbfgs", fit_intercept=False)
            self.meta_model_.fit(X, y)
            # Extract weights (softmax of coefficients)
            coef = self.meta_model_.coef_.ravel()
            self.weights_ = np.exp(coef) / np.exp(coef).sum()
        
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        # Calibrate output if requested
        if self.calibrate_output:
            raw_pred = self._combine_predictions(
                {name: predictions[name] for name in self.model_names_}
            )
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip")
            self.calibrator_.fit(raw_pred, y)
        
        self.classes_ = np.array([0, 1])
        return self
    
    def _combine_predictions(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions using the chosen strategy."""
        X = np.column_stack([predictions[name] for name in self.model_names_])
        
        if self.strategy == "mean":
            return X.mean(axis=1)
        
        elif self.strategy == "geometric":
            # Geometric mean in probability space
            eps = 1e-10
            X = np.clip(X, eps, 1 - eps)
            log_odds = np.log(X / (1 - X))
            mean_log_odds = log_odds.mean(axis=1)
            return 1 / (1 + np.exp(-mean_log_odds))
        
        elif self.strategy == "logistic":
            return self.meta_model_.predict_proba(X)[:, 1]
        
        elif self.strategy == "isotonic":
            avg_pred = X.mean(axis=1)
            return self.meta_model_.predict(avg_pred)
        
        elif self.strategy == "weighted":
            return (X * self.weights_).sum(axis=1)
        
        else:
            return X.mean(axis=1)
    
    def predict_proba(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Predict combined probabilities.
        
        Args:
            predictions: Dict of model_name -> prediction array
        
        Returns:
            Array of shape (n_samples, 2)
        """
        combined = self._combine_predictions(predictions)
        
        if self.calibrator_ is not None:
            combined = self.calibrator_.predict(combined)
        
        return np.column_stack([1 - combined, combined])
    
    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(predictions)[:, 1]
        return (proba >= 0.5).astype(int)
    
    def save(self, path: str):
        """Save the ensemble to disk."""
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path: str) -> "StackingEnsemble":
        """Load ensemble from disk."""
        return joblib.load(path)


class WeightedEnsemble(BaseEstimator, ClassifierMixin):
    """
    Simple weighted average ensemble.
    
    Weights can be fixed or optimized to minimize log loss.
    """
    
    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        optimize: bool = True,
    ):
        self.weights = weights
        self.optimize = optimize
        self.weights_ = None
        self.model_names_ = None
    
    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y: np.ndarray,
    ):
        """Fit weights."""
        self.model_names_ = list(predictions.keys())
        n_models = len(self.model_names_)
        
        if self.weights is not None:
            # Use provided weights
            self.weights_ = np.array([self.weights.get(name, 1/n_models) for name in self.model_names_])
            self.weights_ /= self.weights_.sum()
        
        elif self.optimize:
            # Optimize weights
            from scipy.optimize import minimize
            
            X = np.column_stack([predictions[name] for name in self.model_names_])
            
            def objective(w):
                w = np.abs(w) / np.abs(w).sum()  # Normalize
                combined = (X * w).sum(axis=1)
                combined = np.clip(combined, 1e-10, 1 - 1e-10)
                return -np.mean(y * np.log(combined) + (1 - y) * np.log(1 - combined))
            
            result = minimize(
                objective,
                x0=np.ones(n_models) / n_models,
                method="L-BFGS-B",
                bounds=[(0.01, 1)] * n_models,
            )
            
            self.weights_ = np.abs(result.x) / np.abs(result.x).sum()
        
        else:
            # Equal weights
            self.weights_ = np.ones(n_models) / n_models
        
        self.classes_ = np.array([0, 1])
        return self
    
    def predict_proba(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        X = np.column_stack([predictions[name] for name in self.model_names_])
        combined = (X * self.weights_).sum(axis=1)
        return np.column_stack([1 - combined, combined])
    
    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        return (self.predict_proba(predictions)[:, 1] >= 0.5).astype(int)
    
    def get_weights_df(self) -> pd.DataFrame:
        """Get weights as DataFrame."""
        return pd.DataFrame({
            "model": self.model_names_,
            "weight": self.weights_,
        }).sort_values("weight", ascending=False)


def create_ensemble(
    strategy: str = "logistic",
    **kwargs,
) -> StackingEnsemble:
    """Factory function for creating ensembles."""
    return StackingEnsemble(strategy=strategy, **kwargs)


def train_stacker(
    oof_predictions: pd.DataFrame,
    model_cols: List[str],
    y_col: str = "y",
    strategy: str = "logistic",
    output_path: Optional[Path] = None,
) -> StackingEnsemble:
    """
    Train a stacking ensemble on out-of-fold predictions.
    
    Args:
        oof_predictions: DataFrame with OOF predictions
        model_cols: List of column names containing predictions
        y_col: Target column name
        strategy: Stacking strategy
        output_path: Optional path to save the trained stacker
    
    Returns:
        Trained StackingEnsemble
    """
    predictions = {col.replace("p_", ""): oof_predictions[col].values for col in model_cols}
    y = oof_predictions[y_col].values
    
    stacker = StackingEnsemble(strategy=strategy)
    stacker.fit(predictions, y)
    
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        stacker.save(str(output_path))
    
    return stacker
