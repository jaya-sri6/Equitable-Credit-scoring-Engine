"""Updated tests for the bias mitigation module."""

import pytest
import pandas as pd
import numpy as np
from src.fairness.mitigation import NovaBiasMitigation


class TestNovaBiasMitigation:
    """Test cases for NovaBiasMitigation class."""
    
    def test_initialization(self):
        """Test that the mitigation class initializes correctly."""
        mitigation = NovaBiasMitigation()
        assert mitigation is not None
    
    def test_apply_mitigation_reweighting(self):
        """Test reweighting bias mitigation method."""
        mitigation = NovaBiasMitigation()
        
        # Create test data
        X = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100)
        })
        y = pd.Series(np.random.randint(0, 2, size=100))
        sensitive_attr = pd.Series(np.random.choice(['A', 'B'], size=100))
        
        X_mit, y_mit, weights = mitigation.apply_mitigation(X, y, sensitive_attr, method='reweighting')
        
        assert isinstance(X_mit, pd.DataFrame)
        assert isinstance(y_mit, pd.Series)
        assert isinstance(weights, np.ndarray)
    
    def test_apply_mitigation_resampling(self):
        """Test resampling bias mitigation method."""
        mitigation = NovaBiasMitigation()
        
        # Create test data
        X = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100)
        })
        y = pd.Series(np.random.randint(0, 2, size=100))
        sensitive_attr = pd.Series(np.random.choice(['A', 'B'], size=100))
        
        X_mit, y_mit = mitigation.apply_mitigation(X, y, sensitive_attr, method='resampling')
        
        assert isinstance(X_mit, pd.DataFrame)
        assert isinstance(y_mit, pd.Series)
    
    def test_compare_mitigation_methods(self):
        """Test comparison of mitigation methods."""
        mitigation = NovaBiasMitigation()
        
        # Create test data
        X = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100)
        })
        y = pd.Series(np.random.randint(0, 2, size=100))
        sensitive_attr = pd.Series(np.random.choice(['A', 'B'], size=100))
        
        results = mitigation.compare_mitigation_methods(
            X, y, sensitive_attr, methods=['reweighting', 'resampling']
        )
        
        assert isinstance(results, dict)
        assert 'reweighting' in results
        assert 'resampling' in results
