"""Updated tests for the bias detector module."""

import pytest
import pandas as pd
import numpy as np
from src.fairness.bias_detector import NovaBiasDetector


class TestNovaBiasDetector:
    """Test cases for NovaBiasDetector class."""
    
    def test_initialization(self):
        """Test that the detector initializes correctly."""
        detector = NovaBiasDetector()
        assert detector is not None
    
    def test_demographic_parity_calculation(self):
        """Test demographic parity calculation."""
        detector = NovaBiasDetector()
        
        # Create test data
        y_pred = np.array([0, 1, 0, 1, 0, 1])
        sensitive_attr = pd.Series(['A', 'A', 'B', 'B', 'A', 'B'])
        
        result = detector.demographic_parity(y_pred, sensitive_attr)
        assert isinstance(result, dict)
        assert 'max_demographic_parity_diff' in result
    
    def test_equal_opportunity_calculation(self):
        """Test equal opportunity calculation."""
        detector = NovaBiasDetector()
        
        # Create test data
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1, 0, 1])
        sensitive_attr = pd.Series(['A', 'A', 'B', 'B', 'A', 'B'])
        
        result = detector.equal_opportunity(y_true, y_pred, sensitive_attr)
        assert isinstance(result, dict)
        assert 'max_tpr_difference' in result
    
    def test_generate_bias_report(self):
        """Test bias report generation."""
        detector = NovaBiasDetector()
        
        # Create test data
        y_true = np.random.randint(0, 2, size=100)
        y_pred = np.random.randint(0, 2, size=100)
        y_prob = np.random.rand(100)
        sensitive_attrs = pd.DataFrame({
            'gender': np.random.choice(['M', 'F'], size=100),
            'ethnicity': np.random.choice(['A', 'B', 'C'], size=100)
        })
        
        report = detector.generate_bias_report(y_true, y_pred, y_prob, sensitive_attrs)
        assert isinstance(report, dict)
        assert 'gender' in report
        assert 'ethnicity' in report
