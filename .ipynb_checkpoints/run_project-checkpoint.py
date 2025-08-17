#!/usr/bin/env python3
"""
Main execution script for Project Nova.
This script demonstrates the complete pipeline from data generation to model evaluation.
"""

import os
import sys
import pandas as pd
import numpy as np
from src.data.data_generator import NovaDataGenerator
from src.models.credit_scorer import NovaCreditScorer
from src.fairness.bias_detector import NovaBiasDetector
from src.fairness.mitigation import NovaBiasMitigation
from src.utils.visualization import plot_credit_score_distribution, plot_feature_importance

def main():
    """Run the complete Project Nova pipeline."""
    print("=" * 60)
    print("Project Nova - Equitable Credit Scoring Engine")
    print("=" * 60)
    
    # Create necessary directories
    os.makedirs('data/simulated', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Step 1: Generate dataset
    print("\n1. Generating simulated dataset...")
    generator = NovaDataGenerator(seed=42)
    data = generator.generate_dataset(n_samples=10000)
    
    # Save dataset
    generator.save_dataset(data, 'data/simulated/nova_dataset.csv')
    print(f"Dataset generated with {len(data)} samples and {len(data.columns)} features")
    
    # Step 2: Data exploration
    print("\n2. Exploring dataset...")
    print(f"Dataset shape: {data.shape}")
    print(f"Features: {list(data.columns)}")
    print(f"Default rate: {data['default_label'].mean():.2%}")
    
    # Step 3: Train credit scoring model
    print("\n3. Training credit scoring model...")
    scorer = NovaCreditScorer(model_type='random_forest')
    X, y = scorer.preprocess_data(data)
    metrics = scorer.train(X, y)
    
    print("\nModel Performance Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Step 4: Data exploration
    print("\n4. Exploring dataset...")
    print(f"Dataset shape: {data.shape}")
    print(f"Features: {list(data.columns)}")
    print(f"Default rate: {data['default_label'].mean():.2%}")
    
    # Step 5: Bias detection
    print("\n5. Detecting bias in model predictions...")
    detector = NovaBiasDetector()
    
    # Make predictions for bias analysis
    X_scaled = scorer.scaler.transform(X)
    y_pred = scorer.model.predict(X_scaled)
    y_prob = scorer.model.predict_proba(X_scaled)[:, 1]
    
    # Sensitive attributes for bias analysis
    sensitive_attrs = data[['gender', 'ethnicity']].copy()
    
    # Generate bias report
    bias_report = detector.generate_bias_report(
        y.values, y_pred, y_prob, sensitive_attrs
    )
    
    print("\nBias Analysis Summary:")
    for attr_name, metrics in bias_report.items():
        max_dp_diff = metrics['demographic_parity']['max_demographic_parity_diff']
        max_eo_diff = metrics['equal_opportunity']['max_tpr_difference']
        print(f"  {attr_name}:")
        print(f"    Max Demographic Parity Diff: {max_dp_diff:.3f}")
        print(f"    Max Equal Opportunity Diff: {max_eo_diff:.3f}")
    
    # Step 6: Bias mitigation
    print("\n6. Applying bias mitigation techniques...")
    mitigation = NovaBiasMitigation()
    
    mitigation_results = mitigation.compare_mitigation_methods(
        X, y, data['gender'], methods=['reweighting', 'resampling']
    )
    
    print("\nMitigation methods applied successfully!")
    
    # Step 7: Save results
    print("\n7. Saving results...")
    scorer.save_model('models/nova_credit_scorer.pkl')
    print("Model saved successfully!")
    
    return 0


if __name__ == "__main__":
    main()
