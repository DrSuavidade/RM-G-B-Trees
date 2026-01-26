"""
Walk-forward backtesting for tennis prediction models.

Ensures strict temporal separation - no future data leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass
from datetime import datetime
import joblib
from pathlib import Path

from tennis.eval.metrics import compute_all_metrics, MetricsResult


@dataclass
class FoldResult:
    """Results from a single backtest fold."""
    fold_name: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    n_train: int
    n_valid: int
    metrics: Dict[str, MetricsResult]  # model_name -> metrics
    predictions: pd.DataFrame  # match_key, y, p_model1, p_model2, ...


@dataclass
class BacktestResult:
    """Complete backtest results."""
    folds: List[FoldResult]
    overall_metrics: Dict[str, MetricsResult]
    oof_predictions: pd.DataFrame
    
    def to_summary_df(self) -> pd.DataFrame:
        """Convert to summary DataFrame."""
        rows = []
        for model, metrics in self.overall_metrics.items():
            row = {"model": model, **metrics.to_dict()}
            rows.append(row)
        return pd.DataFrame(rows)
    
    def fold_metrics_df(self) -> pd.DataFrame:
        """Convert fold-level metrics to DataFrame."""
        rows = []
        for fold in self.folds:
            for model, metrics in fold.metrics.items():
                row = {
                    "fold": fold.fold_name,
                    "model": model,
                    "start": fold.valid_start,
                    "end": fold.valid_end,
                    "n_valid": fold.n_valid,
                    **metrics.to_dict(),
                }
                rows.append(row)
        return pd.DataFrame(rows)


def create_time_folds(
    df: pd.DataFrame,
    date_col: str = "date",
    n_folds: int = 5,
    min_train_years: float = 2.0,
    valid_period_days: int = 365,
) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """
    Create time-based folds for walk-forward validation.
    
    Args:
        df: DataFrame with date column
        date_col: Name of date column
        n_folds: Number of validation folds
        min_train_years: Minimum years of training data
        valid_period_days: Days per validation period
    
    Returns:
        List of (train_start, train_end, valid_start, valid_end) tuples
    """
    df = df.sort_values(date_col)
    
    min_date = df[date_col].min()
    max_date = df[date_col].max()
    
    # Calculate fold boundaries working backwards from max_date
    folds = []
    valid_end = max_date
    
    for i in range(n_folds):
        valid_start = valid_end - pd.Timedelta(days=valid_period_days)
        train_end = valid_start - pd.Timedelta(days=1)
        train_start = min_date
        
        # Check if we have enough training data
        if train_end < min_date + pd.Timedelta(days=min_train_years * 365):
            break
        
        folds.append((train_start, train_end, valid_start, valid_end))
        valid_end = valid_start
    
    # Reverse to get chronological order
    return list(reversed(folds))


def create_yearly_folds(
    df: pd.DataFrame,
    date_col: str = "date",
    valid_years: List[int] = None,
    min_train_years: int = 2,
) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """
    Create year-based validation folds.
    
    Args:
        df: DataFrame with date column
        date_col: Name of date column
        valid_years: Years to use for validation (default: last 5 years)
        min_train_years: Minimum years of training data
    
    Returns:
        List of fold tuples
    """
    df = df.sort_values(date_col)
    df["_year"] = df[date_col].dt.year
    
    available_years = sorted(df["_year"].unique())
    
    if valid_years is None:
        # Use last 5 years available
        valid_years = available_years[-5:]
    
    folds = []
    for year in valid_years:
        train_years = [y for y in available_years if y < year]
        
        if len(train_years) < min_train_years:
            continue
        
        train_start = pd.Timestamp(f"{train_years[0]}-01-01")
        train_end = pd.Timestamp(f"{year - 1}-12-31")
        valid_start = pd.Timestamp(f"{year}-01-01")
        valid_end = pd.Timestamp(f"{year}-12-31")
        
        folds.append((train_start, train_end, valid_start, valid_end))
    
    df.drop(columns=["_year"], inplace=True)
    return folds


def run_backtest(
    df: pd.DataFrame,
    models: Dict[str, Any],
    feature_cols: List[str],
    y_col: str = "y",
    date_col: str = "date",
    folds: Optional[List[Tuple]] = None,
    n_folds: int = 5,
    yearly: bool = True,
    valid_years: List[int] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> BacktestResult:
    """
    Run walk-forward backtesting.
    
    Args:
        df: Feature DataFrame
        models: Dict of model_name -> model object (must have fit/predict_proba)
        feature_cols: List of feature column names
        y_col: Target column name
        date_col: Date column name
        folds: Pre-defined folds (optional)
        n_folds: Number of folds if not pre-defined
        yearly: Use yearly folds
        valid_years: Specific years for validation
        output_dir: Directory to save results
        verbose: Print progress
    
    Returns:
        BacktestResult with fold-level and overall metrics
    """
    from tqdm import tqdm
    
    df = df.sort_values(date_col).reset_index(drop=True)
    
    # Create folds if not provided
    if folds is None:
        if yearly:
            folds = create_yearly_folds(df, date_col, valid_years)
        else:
            folds = create_time_folds(df, date_col, n_folds)
    
    if verbose:
        print(f"Running backtest with {len(folds)} folds")
    
    fold_results = []
    all_oof = []
    
    fold_iter = tqdm(folds, desc="Backtesting") if verbose else folds
    
    for i, (train_start, train_end, valid_start, valid_end) in enumerate(fold_iter):
        fold_name = f"fold{i + 1}_{valid_start.year}"
        
        # Split data
        train_mask = (df[date_col] >= train_start) & (df[date_col] <= train_end)
        valid_mask = (df[date_col] >= valid_start) & (df[date_col] <= valid_end)
        
        train_df = df[train_mask]
        valid_df = df[valid_mask]
        
        if len(train_df) == 0 or len(valid_df) == 0:
            continue
        
        # Prepare data
        X_train = train_df[feature_cols].values
        y_train = train_df[y_col].values
        X_valid = valid_df[feature_cols].values
        y_valid = valid_df[y_col].values
        
        # Handle NaN values
        X_train = np.nan_to_num(X_train, nan=0.0)
        X_valid = np.nan_to_num(X_valid, nan=0.0)
        
        # Train and predict with each model
        fold_metrics = {}
        predictions = valid_df[["match_key", y_col, date_col]].copy()
        
        for model_name, model in models.items():
            try:
                # Clone model if possible (for sklearn)
                if hasattr(model, "get_params"):
                    from sklearn.base import clone
                    model_instance = clone(model)
                else:
                    model_instance = model
                
                # Fit
                model_instance.fit(X_train, y_train)
                
                # Predict
                if hasattr(model_instance, "predict_proba"):
                    probs = model_instance.predict_proba(X_valid)
                    if probs.ndim == 2:
                        probs = probs[:, 1]
                else:
                    probs = model_instance.predict(X_valid)
                
                predictions[f"p_{model_name}"] = probs
                fold_metrics[model_name] = compute_all_metrics(y_valid, probs)
                
            except Exception as e:
                if verbose:
                    print(f"Error with {model_name} in {fold_name}: {e}")
                predictions[f"p_{model_name}"] = np.nan
        
        fold_results.append(FoldResult(
            fold_name=fold_name,
            train_start=train_start,
            train_end=train_end,
            valid_start=valid_start,
            valid_end=valid_end,
            n_train=len(train_df),
            n_valid=len(valid_df),
            metrics=fold_metrics,
            predictions=predictions,
        ))
        
        all_oof.append(predictions)
    
    # Combine OOF predictions
    oof_df = pd.concat(all_oof, ignore_index=True)
    
    # Compute overall metrics
    overall_metrics = {}
    for model_name in models.keys():
        p_col = f"p_{model_name}"
        if p_col in oof_df.columns:
            valid_mask = oof_df[p_col].notna()
            if valid_mask.sum() > 0:
                y = oof_df.loc[valid_mask, y_col].values
                p = oof_df.loc[valid_mask, p_col].values
                overall_metrics[model_name] = compute_all_metrics(y, p)
    
    result = BacktestResult(
        folds=fold_results,
        overall_metrics=overall_metrics,
        oof_predictions=oof_df,
    )
    
    # Save results if output_dir provided
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result.to_summary_df().to_csv(output_dir / "metrics_overall.csv", index=False)
        result.fold_metrics_df().to_csv(output_dir / "metrics_folds.csv", index=False)
        oof_df.to_csv(output_dir / "oof_valid.csv", index=False)
    
    return result


def evaluate_on_period(
    df: pd.DataFrame,
    models: Dict[str, Any],
    feature_cols: List[str],
    y_col: str = "y",
    date_col: str = "date",
    train_end: pd.Timestamp = None,
    eval_start: pd.Timestamp = None,
    eval_end: pd.Timestamp = None,
) -> Dict[str, MetricsResult]:
    """
    Evaluate models on a specific time period.
    
    Trains on data before eval_start, evaluates on period.
    """
    if train_end is None:
        train_end = eval_start - pd.Timedelta(days=1)
    
    train_df = df[df[date_col] <= train_end]
    eval_df = df[(df[date_col] >= eval_start) & (df[date_col] <= eval_end)]
    
    X_train = train_df[feature_cols].values
    y_train = train_df[y_col].values
    X_eval = eval_df[feature_cols].values
    y_eval = eval_df[y_col].values
    
    X_train = np.nan_to_num(X_train, nan=0.0)
    X_eval = np.nan_to_num(X_eval, nan=0.0)
    
    results = {}
    
    for model_name, model in models.items():
        if hasattr(model, "get_params"):
            from sklearn.base import clone
            model = clone(model)
        
        model.fit(X_train, y_train)
        
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_eval)
            if probs.ndim == 2:
                probs = probs[:, 1]
        else:
            probs = model.predict(X_eval)
        
        results[model_name] = compute_all_metrics(y_eval, probs)
    
    return results
