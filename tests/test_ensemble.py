"""
Tests for ensemble stacking.
"""
import pytest
import numpy as np
import pandas as pd


def create_mock_predictions(n=500, seed=42):
    """Create mock model predictions for testing."""
    np.random.seed(seed)
    
    # True probabilities
    true_p = np.random.random(n)
    
    # Generate outcomes
    y = (np.random.random(n) < true_p).astype(int)
    
    # Create model predictions with varying quality
    predictions = {
        "elo": np.clip(true_p + np.random.randn(n) * 0.1, 0.01, 0.99),
        "gbdt": np.clip(true_p + np.random.randn(n) * 0.15, 0.01, 0.99),
        "logistic": np.clip(true_p + np.random.randn(n) * 0.2, 0.01, 0.99),
    }
    
    return predictions, y


class TestStackingEnsemble:
    """Tests for StackingEnsemble."""
    
    def test_mean_strategy(self):
        """Test mean averaging strategy."""
        from tennis.ensemble.stacker import StackingEnsemble
        
        predictions, y = create_mock_predictions()
        
        stacker = StackingEnsemble(strategy="mean", calibrate_output=False)
        stacker.fit(predictions, y)
        
        proba = stacker.predict_proba(predictions)
        
        assert proba.shape == (len(y), 2)
        assert (proba >= 0).all()
        assert (proba <= 1).all()
    
    def test_geometric_strategy(self):
        """Test geometric mean strategy."""
        from tennis.ensemble.stacker import StackingEnsemble
        
        predictions, y = create_mock_predictions()
        
        stacker = StackingEnsemble(strategy="geometric", calibrate_output=False)
        stacker.fit(predictions, y)
        
        proba = stacker.predict_proba(predictions)
        
        assert proba.shape == (len(y), 2)
    
    def test_logistic_strategy(self):
        """Test logistic stacking strategy."""
        from tennis.ensemble.stacker import StackingEnsemble
        
        predictions, y = create_mock_predictions()
        
        stacker = StackingEnsemble(strategy="logistic", calibrate_output=False)
        stacker.fit(predictions, y)
        
        assert stacker.meta_model_ is not None
        
        proba = stacker.predict_proba(predictions)
        assert proba.shape == (len(y), 2)
    
    def test_weighted_strategy(self):
        """Test weighted average strategy."""
        from tennis.ensemble.stacker import StackingEnsemble
        
        predictions, y = create_mock_predictions()
        
        stacker = StackingEnsemble(strategy="weighted", calibrate_output=False)
        stacker.fit(predictions, y)
        
        assert stacker.weights_ is not None
        assert len(stacker.weights_) == len(predictions)
        assert np.isclose(stacker.weights_.sum(), 1.0)
    
    def test_calibrated_output(self):
        """Test output calibration."""
        from tennis.ensemble.stacker import StackingEnsemble
        
        predictions, y = create_mock_predictions()
        
        stacker = StackingEnsemble(strategy="mean", calibrate_output=True)
        stacker.fit(predictions, y)
        
        assert stacker.calibrator_ is not None
    
    def test_predict(self):
        """Test class predictions."""
        from tennis.ensemble.stacker import StackingEnsemble
        
        predictions, y = create_mock_predictions()
        
        stacker = StackingEnsemble(strategy="logistic")
        stacker.fit(predictions, y)
        
        pred = stacker.predict(predictions)
        
        assert set(np.unique(pred)).issubset({0, 1})


class TestWeightedEnsemble:
    """Tests for WeightedEnsemble."""
    
    def test_fixed_weights(self):
        """Test fixed weight ensemble."""
        from tennis.ensemble.stacker import WeightedEnsemble
        
        predictions, y = create_mock_predictions()
        
        weights = {"elo": 0.5, "gbdt": 0.3, "logistic": 0.2}
        ensemble = WeightedEnsemble(weights=weights, optimize=False)
        ensemble.fit(predictions, y)
        
        # Weights should be normalized
        assert np.isclose(ensemble.weights_.sum(), 1.0)
    
    def test_optimized_weights(self):
        """Test optimized weight ensemble."""
        from tennis.ensemble.stacker import WeightedEnsemble
        
        predictions, y = create_mock_predictions()
        
        ensemble = WeightedEnsemble(optimize=True)
        ensemble.fit(predictions, y)
        
        assert ensemble.weights_ is not None
        assert np.isclose(ensemble.weights_.sum(), 1.0)
        
        # All weights should be positive
        assert (ensemble.weights_ > 0).all()
    
    def test_get_weights_df(self):
        """Test weights DataFrame."""
        from tennis.ensemble.stacker import WeightedEnsemble
        
        predictions, y = create_mock_predictions()
        
        ensemble = WeightedEnsemble(optimize=True)
        ensemble.fit(predictions, y)
        
        weights_df = ensemble.get_weights_df()
        
        assert "model" in weights_df.columns
        assert "weight" in weights_df.columns
        assert len(weights_df) == len(predictions)


class TestTrainStacker:
    """Tests for train_stacker function."""
    
    def test_train_stacker(self):
        """Test training stacker from OOF predictions."""
        from tennis.ensemble.stacker import train_stacker
        
        # Create mock OOF DataFrame
        n = 500
        np.random.seed(42)
        
        oof = pd.DataFrame({
            "match_key": range(n),
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": np.random.randint(0, 2, n),
            "p_elo": np.random.random(n),
            "p_gbdt": np.random.random(n),
        })
        
        stacker = train_stacker(
            oof,
            model_cols=["p_elo", "p_gbdt"],
            y_col="y",
            strategy="logistic",
        )
        
        assert stacker is not None
        assert stacker.model_names_ == ["elo", "gbdt"]
