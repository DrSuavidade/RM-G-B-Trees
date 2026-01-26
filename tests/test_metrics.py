"""
Tests for evaluation metrics.
"""
import pytest
import numpy as np


class TestMetrics:
    """Tests for evaluation metrics."""
    
    def test_log_loss(self):
        """Test log loss computation."""
        from tennis.eval.metrics import log_loss
        
        y = np.array([1, 0, 1, 0])
        p = np.array([0.9, 0.1, 0.8, 0.2])
        
        ll = log_loss(y, p)
        
        assert ll >= 0
        assert ll < 1  # Should be low for good predictions
    
    def test_log_loss_perfect(self):
        """Test log loss for perfect predictions."""
        from tennis.eval.metrics import log_loss
        
        y = np.array([1, 0, 1, 0])
        p = np.array([0.999, 0.001, 0.999, 0.001])
        
        ll = log_loss(y, p)
        
        # Should be very close to 0
        assert ll < 0.01
    
    def test_brier_score(self):
        """Test Brier score."""
        from tennis.eval.metrics import brier_score
        
        y = np.array([1, 0, 1, 0])
        p = np.array([0.9, 0.1, 0.8, 0.2])
        
        brier = brier_score(y, p)
        
        assert brier >= 0
        assert brier <= 1
        
        # Should be low for good predictions
        assert brier < 0.1
    
    def test_brier_random(self):
        """Test Brier score for random predictions."""
        from tennis.eval.metrics import brier_score
        
        y = np.array([1, 0, 1, 0])
        p = np.array([0.5, 0.5, 0.5, 0.5])
        
        brier = brier_score(y, p)
        
        # For 50/50 predictions on balanced data, should be 0.25
        assert abs(brier - 0.25) < 0.01
    
    def test_brier_skill_score(self):
        """Test Brier skill score."""
        from tennis.eval.metrics import brier_skill_score
        
        y = np.array([1, 0, 1, 0])
        
        # Good predictions should have positive skill
        p_good = np.array([0.9, 0.1, 0.8, 0.2])
        bss_good = brier_skill_score(y, p_good)
        assert bss_good > 0
        
        # Random predictions should have ~0 skill
        p_random = np.array([0.5, 0.5, 0.5, 0.5])
        bss_random = brier_skill_score(y, p_random)
        assert abs(bss_random) < 0.1
    
    def test_ece(self):
        """Test Expected Calibration Error."""
        from tennis.eval.metrics import expected_calibration_error
        
        np.random.seed(42)
        
        # Well-calibrated predictions
        n = 1000
        p = np.random.random(n)
        y = (np.random.random(n) < p).astype(int)
        
        ece = expected_calibration_error(y, p)
        
        # Should be low for calibrated predictions
        assert ece < 0.1
    
    def test_roc_auc(self):
        """Test ROC-AUC score."""
        from tennis.eval.metrics import roc_auc_score
        
        y = np.array([1, 1, 0, 0])
        
        # Perfect ranking
        p_perfect = np.array([0.9, 0.8, 0.2, 0.1])
        auc = roc_auc_score(y, p_perfect)
        assert auc == 1.0
        
        # Random ranking
        p_random = np.array([0.5, 0.5, 0.5, 0.5])
        auc = roc_auc_score(y, p_random)
        assert abs(auc - 0.5) < 0.1
    
    def test_accuracy(self):
        """Test accuracy."""
        from tennis.eval.metrics import accuracy
        
        y = np.array([1, 0, 1, 0])
        p = np.array([0.9, 0.1, 0.8, 0.2])
        
        acc = accuracy(y, p)
        assert acc == 1.0  # All correct
        
        p_wrong = np.array([0.1, 0.9, 0.2, 0.8])
        acc = accuracy(y, p_wrong)
        assert acc == 0.0  # All wrong
    
    def test_compute_all_metrics(self):
        """Test compute_all_metrics."""
        from tennis.eval.metrics import compute_all_metrics
        
        np.random.seed(42)
        n = 100
        y = np.random.randint(0, 2, n)
        p = np.clip(y + np.random.randn(n) * 0.2, 0.01, 0.99)
        
        result = compute_all_metrics(y, p)
        
        assert result.n == n
        assert result.log_loss >= 0
        assert result.brier >= 0
        assert result.ece >= 0
        assert 0 <= result.accuracy <= 1
        assert 0 <= result.roc_auc <= 1
    
    def test_reliability_diagram(self):
        """Test reliability diagram computation."""
        from tennis.eval.metrics import reliability_diagram
        
        np.random.seed(42)
        n = 1000
        p = np.random.random(n)
        y = (np.random.random(n) < p).astype(int)
        
        centers, true_rates, counts = reliability_diagram(y, p, n_bins=10)
        
        assert len(centers) <= 10
        assert len(centers) == len(true_rates) == len(counts)
        assert all(0 <= c <= 1 for c in centers)
        assert all(0 <= t <= 1 for t in true_rates)


class TestBacktest:
    """Tests for backtesting functionality."""
    
    def test_create_yearly_folds(self):
        """Test yearly fold creation."""
        from tennis.eval.backtest import create_yearly_folds
        import pandas as pd
        
        dates = pd.date_range("2015-01-01", "2023-12-31", freq="D")
        df = pd.DataFrame({"date": dates})
        
        folds = create_yearly_folds(df, "date", valid_years=[2022, 2023])
        
        assert len(folds) == 2
        
        for train_start, train_end, valid_start, valid_end in folds:
            assert train_end < valid_start  # No overlap
    
    def test_create_time_folds(self):
        """Test time-based fold creation."""
        from tennis.eval.backtest import create_time_folds
        import pandas as pd
        
        dates = pd.date_range("2015-01-01", "2023-12-31", freq="D")
        df = pd.DataFrame({"date": dates})
        
        folds = create_time_folds(df, "date", n_folds=3)
        
        assert len(folds) <= 3
        
        for fold in folds:
            train_start, train_end, valid_start, valid_end = fold
            assert train_end < valid_start
