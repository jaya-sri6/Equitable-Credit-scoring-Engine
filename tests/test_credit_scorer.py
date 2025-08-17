"""Tests for the credit scorer module."""

import pytest
import pandas as pd
import numpy as np
from src.models.credit_scorer import NovaCreditScorer


class TestNovaCreditScorer:
    """Test cases for NovaCreditScorer class."""
    
    def test_initialization(self):
        """Test that the scorer initializes correctly."""
        scorer = NovaCreditScorer(model_type='random_forest')
        assert scorer.model_type == 'random_forest'
    
    def test_train_model(self):
        """Test that the model trains correctly."""
        scorer = NovaCreditScorer(model_type='random_forest')
        data = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100),
            'default_label': np.random.randint(0, 2, size=100)
        })
        X = data[['feature1', 'feature2']]
        y = data['default_label']
        
        metrics = scorer.train(X, y)
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'roc_auc' in metrics
