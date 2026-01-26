"""
Tests for model implementations.
"""
import pytest
import numpy as np
import pandas as pd


def create_synthetic_data(n=500, seed=42):
    """Create synthetic data for model testing."""
    np.random.seed(seed)
    
    # Features: Elo difference + noise
    elo_a = np.random.normal(1500, 200, n)
    elo_b = np.random.normal(1500, 200, n)
    elo_diff = elo_a - elo_b
    
    # True probability based on Elo
    true_prob = 1 / (1 + 10 ** (-elo_diff / 400))
    
    # Generate outcomes
    y = (np.random.random(n) < true_prob).astype(int)
    
    # Feature matrix
    X = np.column_stack([
        elo_a, elo_b,
        elo_a, elo_b,  # Surface Elo (same for testing)
        elo_diff,
        np.random.randn(n),  # Noise features
        np.random.randn(n),
    ])
    
    return X, y


class TestEloModel:
    """Tests for Elo model."""
    
    def test_elo_model_fit(self):
        """Test Elo model fitting."""
        from tennis.models.elo import EloModel
        
        X, y = create_synthetic_data(200)
        
        model = EloModel(calibration="platt")
        model.fit(X, y)
        
        assert model.is_fitted_
        assert model.calibrator_ is not None
    
    def test_elo_model_predict_proba(self):
        """Test Elo probability predictions."""
        from tennis.models.elo import EloModel
        
        X, y = create_synthetic_data(200)
        
        model = EloModel(calibration="platt")
        model.fit(X, y)
        
        proba = model.predict_proba(X)
        
        # Should be (n, 2) array
        assert proba.shape == (len(X), 2)
        
        # Probabilities should sum to 1
        assert np.allclose(proba.sum(axis=1), 1)
        
        # Should be between 0 and 1
        assert (proba >= 0).all()
        assert (proba <= 1).all()
    
    def test_elo_model_predict(self):
        """Test Elo class predictions."""
        from tennis.models.elo import EloModel
        
        X, y = create_synthetic_data(200)
        
        model = EloModel()
        model.fit(X, y)
        
        pred = model.predict(X)
        
        # Should be 0 or 1
        assert set(np.unique(pred)).issubset({0, 1})
    
    def test_elo_calibration_methods(self):
        """Test different calibration methods."""
        from tennis.models.elo import EloModel
        
        X, y = create_synthetic_data(200)
        
        for method in ["none", "platt", "isotonic"]:
            model = EloModel(calibration=method)
            model.fit(X, y)
            proba = model.predict_proba(X)
            
            assert proba.shape == (len(X), 2)


class TestLightGBMModel:
    """Tests for LightGBM model."""
    
    @pytest.fixture
    def sample_data(self):
        return create_synthetic_data(500)
    
    def test_lgbm_fit(self, sample_data):
        """Test LightGBM fitting."""
        try:
            from tennis.models.gbdt_lgbm import LightGBMModel
        except ImportError:
            pytest.skip("LightGBM not installed")
        
        X, y = sample_data
        
        model = LightGBMModel()
        model.fit(X, y)
        
        assert model.model_ is not None
        assert model.feature_importances_ is not None
    
    def test_lgbm_predict(self, sample_data):
        """Test LightGBM predictions."""
        try:
            from tennis.models.gbdt_lgbm import LightGBMModel
        except ImportError:
            pytest.skip("LightGBM not installed")
        
        X, y = sample_data
        
        model = LightGBMModel()
        model.fit(X, y)
        
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        
        pred = model.predict(X)
        assert set(np.unique(pred)).issubset({0, 1})


class TestCalibration:
    """Tests for calibration methods."""
    
    def test_platt_calibrator(self):
        """Test Platt scaling."""
        from tennis.models.calibrate import PlattCalibrator
        
        np.random.seed(42)
        p = np.random.random(100)
        y = (np.random.random(100) < p).astype(int)
        
        cal = PlattCalibrator()
        cal.fit(p, y)
        
        calibrated = cal.transform(p)
        
        assert len(calibrated) == len(p)
        assert (calibrated >= 0).all()
        assert (calibrated <= 1).all()
    
    def test_isotonic_calibrator(self):
        """Test isotonic calibration."""
        from tennis.models.calibrate import IsotonicCalibrator
        
        np.random.seed(42)
        p = np.random.random(100)
        y = (np.random.random(100) < p).astype(int)
        
        cal = IsotonicCalibrator()
        cal.fit(p, y)
        
        calibrated = cal.transform(p)
        
        assert len(calibrated) == len(p)
    
    def test_temperature_scaling(self):
        """Test temperature scaling."""
        from tennis.models.calibrate import TemperatureScaling
        
        np.random.seed(42)
        p = np.clip(np.random.random(100), 0.01, 0.99)
        y = (np.random.random(100) < p).astype(int)
        
        cal = TemperatureScaling()
        cal.fit(p, y)
        
        assert cal.temperature_ > 0
        
        calibrated = cal.transform(p)
        assert len(calibrated) == len(p)
    
    def test_get_calibrator(self):
        """Test calibrator factory."""
        from tennis.models.calibrate import get_calibrator
        
        for method in ["platt", "isotonic", "temperature", "beta"]:
            cal = get_calibrator(method)
            assert cal is not None


class TestModelRegistry:
    """Tests for model registry."""
    
    def test_get_model(self):
        """Test model retrieval."""
        from tennis.models.registry import get_model
        
        elo = get_model("elo")
        assert elo is not None
        
        lr = get_model("logistic")
        assert lr is not None
    
    def test_list_models(self):
        """Test listing models."""
        from tennis.models.registry import list_models
        
        models = list_models()
        
        assert "elo" in models
        assert "gbdt" in models
        assert "logistic" in models
    
    def test_create_ensemble(self):
        """Test ensemble creation."""
        from tennis.models.registry import create_model_ensemble
        
        models = create_model_ensemble(["elo", "logistic"])
        
        assert "elo" in models
        assert "logistic" in models
