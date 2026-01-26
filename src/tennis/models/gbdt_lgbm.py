"""
LightGBM gradient boosting model with Optuna hyperparameter tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from sklearn.base import BaseEstimator, ClassifierMixin
import warnings

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import optuna
    from optuna.samplers import TPESampler
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


# Default hyperparameters (good starting point for tennis prediction)
DEFAULT_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "max_depth": 6,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": -1,
}


class LightGBMModel(BaseEstimator, ClassifierMixin):
    """
    LightGBM classifier for tennis match prediction.
    
    Parameters:
        params: LightGBM parameters (uses defaults if None)
        early_stopping_rounds: Rounds for early stopping
        eval_fraction: Fraction of training data for validation
        tune: Whether to run Optuna tuning before training
        tune_trials: Number of Optuna trials
        tune_timeout: Timeout for tuning in seconds
    """
    
    def __init__(
        self,
        params: Optional[Dict] = None,
        early_stopping_rounds: int = 50,
        eval_fraction: float = 0.1,
        tune: bool = False,
        tune_trials: int = 50,
        tune_timeout: Optional[int] = None,
    ):
        if not HAS_LGBM:
            raise ImportError("lightgbm is required. Install with: pip install lightgbm")
        
        self.params = params or DEFAULT_PARAMS.copy()
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_fraction = eval_fraction
        self.tune = tune
        self.tune_trials = tune_trials
        self.tune_timeout = tune_timeout
        self.model_ = None
        self.best_params_ = None
        self.feature_importances_ = None
    
    def _create_eval_set(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split off evaluation set for early stopping."""
        n = len(y)
        n_eval = int(n * self.eval_fraction)
        
        # Use last portion as eval (temporal order preserved)
        X_train = X[:-n_eval]
        y_train = y[:-n_eval]
        X_eval = X[-n_eval:]
        y_eval = y[-n_eval:]
        
        return X_train, y_train, X_eval, y_eval
    
    def _tune_hyperparameters(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_eval: np.ndarray,
        y_eval: np.ndarray,
    ) -> Dict:
        """Run Optuna hyperparameter tuning."""
        if not HAS_OPTUNA:
            warnings.warn("Optuna not installed, skipping tuning")
            return self.params
        
        def objective(trial):
            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "boosting_type": "gbdt",
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "random_state": 42,
                "verbose": -1,
                "n_jobs": -1,
            }
            
            model = lgb.LGBMClassifier(**params)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_eval, y_eval)],
                    callbacks=[
                        lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                        lgb.log_evaluation(period=0),
                    ],
                )
            
            # Evaluate on validation set
            proba = model.predict_proba(X_eval)[:, 1]
            logloss = -np.mean(
                y_eval * np.log(np.clip(proba, 1e-15, 1)) +
                (1 - y_eval) * np.log(np.clip(1 - proba, 1e-15, 1))
            )
            
            return logloss
        
        # Run optimization
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=42),
        )
        
        study.optimize(
            objective,
            n_trials=self.tune_trials,
            timeout=self.tune_timeout,
            show_progress_bar=True,
        )
        
        # Get best parameters
        best_params = {**self.params, **study.best_params}
        best_params["objective"] = "binary"
        best_params["metric"] = "binary_logloss"
        best_params["verbose"] = -1
        
        return best_params
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fit the model.
        
        Args:
            X: Feature array
            y: Binary target
        """
        # Create eval set
        X_train, y_train, X_eval, y_eval = self._create_eval_set(X, y)
        
        # Tune if requested
        if self.tune:
            self.best_params_ = self._tune_hyperparameters(X_train, y_train, X_eval, y_eval)
        else:
            self.best_params_ = self.params.copy()
        
        # Train final model
        self.model_ = lgb.LGBMClassifier(**self.best_params_)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(
                X_train, y_train,
                eval_set=[(X_eval, y_eval)],
                callbacks=[
                    lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
        
        self.feature_importances_ = self.model_.feature_importances_
        self.classes_ = np.array([0, 1])
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        return self.model_.predict_proba(X)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        return self.model_.predict(X)
    
    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """Get feature importance as a DataFrame."""
        if self.feature_importances_ is None:
            raise ValueError("Model not fitted")
        
        return pd.DataFrame({
            "feature": feature_names,
            "importance": self.feature_importances_,
        }).sort_values("importance", ascending=False)


def create_lgbm_model(
    tune: bool = False,
    **kwargs,
) -> LightGBMModel:
    """Factory function for creating LightGBM models."""
    return LightGBMModel(tune=tune, **kwargs)
