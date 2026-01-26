"""
Evaluation metrics for tennis match prediction.

Includes:
- Log loss (cross-entropy)
- Brier score
- Expected Calibration Error (ECE)
- Reliability diagrams
- ROC-AUC
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class MetricsResult:
    """Container for evaluation metrics."""
    n: int
    log_loss: float
    brier: float
    brier_skill: float
    ece: float
    accuracy: float
    roc_auc: float
    
    def to_dict(self) -> Dict:
        return {
            "n": self.n,
            "log_loss": self.log_loss,
            "brier": self.brier,
            "brier_skill": self.brier_skill,
            "ece": self.ece,
            "accuracy": self.accuracy,
            "roc_auc": self.roc_auc,
        }


def log_loss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """
    Compute log loss (cross-entropy).
    
    Args:
        y_true: Binary labels (0 or 1)
        y_pred: Predicted probabilities
        eps: Clipping epsilon for numerical stability
    
    Returns:
        Mean log loss
    """
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Brier score (mean squared error of probabilities).
    
    Lower is better. 0.25 is the score for random 50/50 guessing.
    """
    return np.mean((y_pred - y_true) ** 2)


def brier_skill_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Brier Skill Score relative to climatology (base rate).
    
    BSS = 1 - Brier / Brier_ref
    
    Positive = better than always predicting the base rate.
    """
    brier = brier_score(y_true, y_pred)
    # Reference: always predict the base rate
    base_rate = np.mean(y_true)
    brier_ref = np.mean((base_rate - y_true) ** 2)
    
    if brier_ref < 1e-10:
        return 0.0
    
    return 1 - (brier / brier_ref)


def expected_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Expected Calibration Error (ECE).
    
    ECE measures the difference between predicted probability and
    actual frequency across probability bins.
    
    Lower is better. 0 = perfectly calibrated.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_true)
    
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_pred >= lo) & (y_pred < hi)
        
        if i == n_bins - 1:  # Include right edge for last bin
            mask = (y_pred >= lo) & (y_pred <= hi)
        
        n_bin = mask.sum()
        if n_bin == 0:
            continue
        
        avg_pred = y_pred[mask].mean()
        avg_true = y_true[mask].mean()
        
        ece += (n_bin / total) * abs(avg_pred - avg_true)
    
    return ece


def reliability_diagram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute reliability diagram data.
    
    Returns:
        bin_centers: Center of each probability bin
        bin_true: Actual win rate in each bin
        bin_counts: Number of samples in each bin
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = []
    bin_true = []
    bin_counts = []
    
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_pred >= lo) & (y_pred < hi)
        
        if i == n_bins - 1:
            mask = (y_pred >= lo) & (y_pred <= hi)
        
        n_bin = mask.sum()
        if n_bin == 0:
            continue
        
        bin_centers.append(y_pred[mask].mean())
        bin_true.append(y_true[mask].mean())
        bin_counts.append(n_bin)
    
    return np.array(bin_centers), np.array(bin_true), np.array(bin_counts)


def roc_auc_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute ROC-AUC score.
    
    Uses the Mann-Whitney U statistic formulation for efficiency.
    """
    # Get indices sorted by prediction
    order = np.argsort(y_pred)
    y_true_sorted = y_true[order]
    
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    
    if n_pos == 0 or n_neg == 0:
        return 0.5
    
    # Sum of ranks for positive class
    ranks = np.arange(1, len(y_true) + 1)
    pos_rank_sum = ranks[y_true_sorted == 1].sum()
    
    # Mann-Whitney U
    u = pos_rank_sum - (n_pos * (n_pos + 1)) / 2
    auc = u / (n_pos * n_neg)
    
    return auc


def accuracy(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> float:
    """Classification accuracy at a given threshold."""
    y_class = (y_pred >= threshold).astype(int)
    return np.mean(y_class == y_true)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> MetricsResult:
    """
    Compute all evaluation metrics.
    
    Args:
        y_true: Binary labels
        y_pred: Predicted probabilities
        n_bins: Number of bins for ECE
    
    Returns:
        MetricsResult with all metrics
    """
    return MetricsResult(
        n=len(y_true),
        log_loss=log_loss(y_true, y_pred),
        brier=brier_score(y_true, y_pred),
        brier_skill=brier_skill_score(y_true, y_pred),
        ece=expected_calibration_error(y_true, y_pred, n_bins),
        accuracy=accuracy(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_pred),
    )


def compute_metrics_by_group(
    df: pd.DataFrame,
    y_col: str,
    pred_col: str,
    group_cols: List[str],
) -> pd.DataFrame:
    """
    Compute metrics grouped by specified columns.
    
    Args:
        df: DataFrame with predictions
        y_col: Column name for true labels
        pred_col: Column name for predictions
        group_cols: Columns to group by
    
    Returns:
        DataFrame with metrics for each group
    """
    results = []
    
    for group_vals, group_df in df.groupby(group_cols):
        if len(group_df) < 10:
            continue
        
        y = group_df[y_col].values
        p = group_df[pred_col].values
        
        metrics = compute_all_metrics(y, p)
        
        row = metrics.to_dict()
        if isinstance(group_vals, tuple):
            for col, val in zip(group_cols, group_vals):
                row[col] = val
        else:
            row[group_cols[0]] = group_vals
        
        results.append(row)
    
    return pd.DataFrame(results)


def sharpness(y_pred: np.ndarray) -> float:
    """
    Compute sharpness (variance of predictions).
    
    Higher sharpness = more confident predictions.
    """
    return np.var(y_pred)


def resolution(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute resolution (how much predictions vary from base rate).
    
    Part of the Brier score decomposition.
    """
    base_rate = np.mean(y_true)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    
    res = 0.0
    total = len(y_true)
    
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_pred >= lo) & (y_pred < hi)
        
        if i == n_bins - 1:
            mask = (y_pred >= lo) & (y_pred <= hi)
        
        n_bin = mask.sum()
        if n_bin == 0:
            continue
        
        bin_true = y_true[mask].mean()
        res += (n_bin / total) * (bin_true - base_rate) ** 2
    
    return res
