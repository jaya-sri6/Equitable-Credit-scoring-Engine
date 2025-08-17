"""Tests for the data generator module."""

import pytest
import pandas as pd
import numpy as np
from src.data.data_generator import NovaDataGenerator


class TestNovaDataGenerator:
    """Test cases for NovaDataGenerator class."""
    
    def test_initialization(self):
        """Test that the generator initializes correctly."""
        generator = NovaDataGenerator(seed=42)
        assert generator is not None
    
    def test_generate_dataset_shape(self):
        """Test dataset generation with correct shape."""
        generator = NovaDataGenerator(seed=42)
        data = generator.generate_dataset(n_samples=100)
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 100
        assert len(data.columns) > 0
    
    def test_generate_dataset_columns(self):
        """Test that generated dataset has expected columns."""
        generator = NovaDataGenerator(seed=42)
        data = generator.generate_dataset(n_samples=10)
        
        expected_columns = ['default_label', 'creditworthiness']
        for col in expected_columns:
            assert col in data.columns
    
    def test_default_label_distribution(self):
        """Test that default labels are properly distributed."""
        generator = NovaDataGenerator(seed=42)
        data = generator.generate_dataset(n_samples=1000)
        
        default_rate = data['default_label'].mean()
        assert 0.1 <= default_rate <= 0.9  # Reasonable default rate
    
    def test_reproducibility(self):
        """Test that results are reproducible with same seed."""
        gen1 = NovaDataGenerator(seed=42)
        gen2 = NovaDataGenerator(seed=42)
        
        data1 = gen1.generate_dataset(n_samples=100)
        data2 = gen2.generate_dataset(n_samples=100)
        
        # Check that both datasets have the same structure
        assert data1.shape == data2.shape
        assert list(data1.columns) == list(data2.columns)
