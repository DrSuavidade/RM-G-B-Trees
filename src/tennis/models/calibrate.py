"""
Probability calibration methods.

Includes:
- Platt scaling (logistic regression)
- Isotonic regression
- Beta calibration
- Temperature scaling
"""
from __future__ import annotations

import numpy as np
from typing import Optional, Literal
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize_scalar


class PlattCalibrator(BaseEstimator, TransformerMixin):
    """
    Platt scaling calibrator using logistic regression.
    
    Fits: P(y=1|p) = 1 / (1 + exp(A*p + B))
    """
    
    def __init__(self, regularization: float = 1.0):
        self.regularization = regularization
        self.model_ = None
    
    def fit(self, p: np.ndarray, y: np.ndarray):
        """Fit calibrator on predictions and true labels."""
        self.model_ = LogisticRegression(C=self.regularization, solver="lbfgs")
        self.model_.fit(p.reshape(-1, 1), y)
        return self
    
    def transform(self, p: np.ndarray) -> np.ndarray:
        """Calibrate predictions."""
        return self.model_.predict_proba(p.reshape(-1, 1))[:, 1]
    
    def fit_transform(self, p: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(p, y)
        return self.transform(p)


class IsotonicCalibrator(BaseEstimator, TransformerMixin):
    """
    Isotonic regression calibrator.
    
    Non-parametric calibration that preserves ranking.
    """
    
    def __init__(self):
        self.model_ = None
    
    def fit(self, p: np.ndarray, y: np.ndarray):
        """Fit isotonic regression."""
        self.model_ = IsotonicRegression(out_of_bounds="clip")
        self.model_.fit(p, y)
        return self
    
    def transform(self, p: np.ndarray) -> np.ndarray:
        """Calibrate predictions."""
        return self.model_.predict(p)
    
    def fit_transform(self, p: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(p, y)
        return self.transform(p)


class TemperatureScaling(BaseEstimator, TransformerMixin):
    """
    Temperature scaling for probability calibration.
    
    Scales logits by a learned temperature T:
    calibrated_p = sigmoid(logit(p) / T)
    """
    
    def __init__(self, init_temp: float = 1.0):
        self.init_temp = init_temp
        self.temperature_ = init_temp
    
    def _logit(self, p: np.ndarray) -> np.ndarray:
        """Convert probability to logit."""
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return np.log(p / (1 - p))
    
    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid function."""
        return 1 / (1 + np.exp(-x))
    
    def _nll(self, temp: float, logits: np.ndarray, y: np.ndarray) -> float:
        """Negative log-likelihood for temperature."""
        scaled = self._sigmoid(logits / temp)
        scaled = np.clip(scaled, 1e-10, 1 - 1e-10)
        nll = -np.mean(y * np.log(scaled) + (1 - y) * np.log(1 - scaled))
        return nll
    
    def fit(self, p: np.ndarray, y: np.ndarray):
        """Find optimal temperature."""
        logits = self._logit(p)
        
        result = minimize_scalar(
            lambda t: self._nll(t, logits, y),
            bounds=(0.1, 10.0),
            method="bounded",
        )
        
        self.temperature_ = result.x
        return self
    
    def transform(self, p: np.ndarray) -> np.ndarray:
        """Apply temperature scaling."""
        logits = self._logit(p)
        return self._sigmoid(logits / self.temperature_)
    
    def fit_transform(self, p: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(p, y)
        return self.transform(p)


class BetaCalibrator(BaseEstimator, TransformerMixin):
    """
    Beta calibration (Kull et al., 2017).
    
    Fits: calibrated_p = 1 / (1 + 1/exp(a*log(p/(1-p)) + b*log(p) + c))
    
    More flexible than Platt scaling for handling asymmetric miscalibration.
    """
    
    def __init__(self):
        self.a_ = 1.0
        self.b_ = 0.0
        self.c_ = 0.0
    
    def _calibrate(self, p: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        """Apply beta calibration formula."""
        p = np.clip(p, 1e-10, 1 - 1e-10)
        
        log_odds = np.log(p / (1 - p))
        log_p = np.log(p)
        
        exponent = a * log_odds + b * log_p + c
        return 1 / (1 + np.exp(-exponent))
    
    def _nll(self, params: np.ndarray, p: np.ndarray, y: np.ndarray) -> float:
        """Negative log-likelihood."""
        a, b, c = params
        cal_p = self._calibrate(p, a, b, c)
        cal_p = np.clip(cal_p, 1e-10, 1 - 1e-10)
        return -np.mean(y * np.log(cal_p) + (1 - y) * np.log(1 - cal_p))
    
    def fit(self, p: np.ndarray, y: np.ndarray):
        """Fit beta calibration parameters."""
        from scipy.optimize import minimize
        
        result = minimize(
            lambda x: self._nll(x, p, y),
            x0=[1.0, 0.0, 0.0],
            method="L-BFGS-B",
            bounds=[(0.01, 10), (-5, 5), (-5, 5)],
        )
        
        self.a_, self.b_, self.c_ = result.x
        return self
    
    def transform(self, p: np.ndarray) -> np.ndarray:
        """Apply calibration."""
        return self._calibrate(p, self.a_, self.b_, self.c_)
    
    def fit_transform(self, p: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(p, y)
        return self.transform(p)


def get_calibrator(
    method: Literal["platt", "isotonic", "temperature", "beta", "auto"] = "auto",
) -> BaseEstimator:
    """
    Get a calibrator instance.
    
    Args:
        method: Calibration method
            - 'platt': Logistic regression scaling
            - 'isotonic': Isotonic regression
            - 'temperature': Temperature scaling
            - 'beta': Beta calibration
            - 'auto': Choose best based on data (currently defaults to platt)
    
    Returns:
        Calibrator instance
    """
    if method == "platt" or method == "auto":
        return PlattCalibrator()
    elif method == "isotonic":
        return IsotonicCalibrator()
    elif method == "temperature":
        return TemperatureScaling()
    elif method == "beta":
        return BetaCalibrator()
    else:
        raise ValueError(f"Unknown calibration method: {method}")


def calibrate_predictions(
    p_train: np.ndarray,
    y_train: np.ndarray,
    p_test: np.ndarray,
    method: str = "platt",
) -> np.ndarray:
    """
    Convenience function to calibrate predictions.
    
    Args:
        p_train: Training predictions
        y_train: Training labels
        p_test: Test predictions to calibrate
        method: Calibration method
    
    Returns:
        Calibrated test predictions
    """
    calibrator = get_calibrator(method)
    calibrator.fit(p_train, y_train)
    return calibrator.transform(p_test)
