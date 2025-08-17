"""
Simulated data generator for gig economy workers in the Grab ecosystem.
Generates realistic data including earnings, performance metrics, and demographic information.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import random
from datetime import datetime, timedelta


class NovaDataGenerator:
    """Generates simulated data for Project Nova credit scoring model."""
    
    def __init__(self, seed: int = 42):
        """Initialize the data generator with a random seed for reproducibility."""
        np.random.seed(seed)
        random.seed(seed)
        
    def generate_demographics(self, n_samples: int) -> pd.DataFrame:
        """Generate demographic information for gig workers."""
        demographics = pd.DataFrame({
            'partner_id': [f'PART_{i:06d}' for i in range(n_samples)],
            'age': np.clip(np.random.normal(35, 10, n_samples), 18, 65).astype(int),
            'gender': np.random.choice(['M', 'F', 'Other'], n_samples, p=[0.6, 0.35, 0.05]),
            'education_level': np.random.choice(['High School', 'Diploma', 'Bachelor', 'Master', 'PhD'], 
                                              n_samples, p=[0.3, 0.25, 0.3, 0.12, 0.03]),
            'ethnicity': np.random.choice(['Chinese', 'Malay', 'Indian', 'Others'], 
                                        n_samples, p=[0.7, 0.15, 0.1, 0.05]),
            'location': np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples, p=[0.6, 0.3, 0.1]),
            'vehicle_type': np.random.choice(['Car', 'Motorcycle', 'Bicycle'], n_samples, p=[0.4, 0.5, 0.1]),
            'years_on_platform': np.clip(np.random.exponential(3, n_samples), 0.1, 10).round(1)
        })
        return demographics
    
    def generate_earnings_data(self, demographics: pd.DataFrame) -> pd.DataFrame:
        """Generate earnings and financial behavior data."""
        n_samples = len(demographics)
        
        # Base earnings influenced by demographics
        base_earnings = 2000 + (demographics['years_on_platform'] * 300)
        base_earnings += np.where(demographics['vehicle_type'] == 'Car', 500, 0)
        base_earnings += np.where(demographics['location'] == 'Urban', 800, 0)
        
        # Add noise and variation
        monthly_earnings = base_earnings * np.random.lognormal(0, 0.3, n_samples)
        monthly_earnings = np.clip(monthly_earnings, 500, 15000)
        
        earnings = pd.DataFrame({
            'partner_id': demographics['partner_id'],
            'monthly_earnings': monthly_earnings,
            'earnings_stability': np.random.beta(2, 5, n_samples),  # 0-1 stability score
            'peak_hour_earnings_ratio': np.random.beta(3, 2, n_samples),  # % of earnings during peak
            'weekend_earnings_ratio': np.random.beta(2, 3, n_samples),  # % of earnings on weekends
            'tips_ratio': np.random.beta(1, 4, n_samples),  # % of earnings from tips
            'cancellation_rate': np.random.beta(1, 20, n_samples),  # Cancellation rate
            'completion_rate': np.random.beta(19, 1, n_samples)  # Trip completion rate
        })
        return earnings
    
    def generate_performance_metrics(self, demographics: pd.DataFrame) -> pd.DataFrame:
        """Generate performance and customer satisfaction metrics."""
        n_samples = len(demographics)
        
        # Base ratings influenced by experience and demographics
        base_rating = 4.0 + (demographics['years_on_platform'] * 0.1)
        base_rating += np.where(demographics['education_level'].isin(['Bachelor', 'Master', 'PhD']), 0.2, 0)
        
        performance = pd.DataFrame({
            'partner_id': demographics['partner_id'],
            'average_rating': np.clip(np.random.normal(base_rating, 0.3, n_samples), 1, 5),
            'total_trips': np.random.poisson(1000 + demographics['years_on_platform'] * 500, n_samples),
            'on_time_delivery_rate': np.random.beta(19, 1, n_samples),
            'customer_complaints': np.random.poisson(2, n_samples),
            'customer_compliments': np.random.poisson(10, n_samples),
            'response_time_minutes': np.random.exponential(5, n_samples),
            'acceptance_rate': np.random.beta(9, 1, n_samples),
            'driver_score': np.random.uniform(0.7, 1.0, n_samples)
        })
        return performance
    
    def generate_financial_behavior(self, demographics: pd.DataFrame) -> pd.DataFrame:
        """Generate financial behavior and transaction patterns."""
        n_samples = len(demographics)
        
        financial = pd.DataFrame({
            'partner_id': demographics['partner_id'],
            'savings_rate': np.random.beta(2, 3, n_samples),  # % of income saved
            'digital_payment_usage': np.random.beta(3, 1, n_samples),
            'transaction_frequency': np.random.poisson(50, n_samples),  # Monthly transactions
            'average_transaction_amount': np.random.lognormal(5, 0.5, n_samples),
            'late_payment_incidents': np.random.poisson(1, n_samples),
            'credit_utilization': np.random.beta(2, 5, n_samples),  # Current credit usage
            'emergency_fund_months': np.random.exponential(2, n_samples),  # Months of expenses saved
            'insurance_coverage': np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
        })
        return financial
    
    def generate_credit_labels(self, demographics: pd.DataFrame, 
                             earnings: pd.DataFrame, 
                             performance: pd.DataFrame,
                             financial: pd.DataFrame) -> pd.DataFrame:
        """Generate creditworthiness labels based on multiple factors."""
        n_samples = len(demographics)
        
        # Calculate credit score based on multiple factors
        credit_score = (
            performance['average_rating'] * 100 +
            earnings['earnings_stability'] * 200 +
            financial['savings_rate'] * 150 +
            performance['on_time_delivery_rate'] * 100 +
            (1 - financial['late_payment_incidents']) * 100 +
            (1 - earnings['cancellation_rate']) * 100
        )
        
        # Add some bias factors for demonstration
        # Age bias: older workers get slight advantage
        age_factor = np.where(demographics['age'] > 40, 20, 0)
        
        # Gender bias: subtle bias against female drivers (for demonstration)
        gender_factor = np.where(demographics['gender'] == 'F', -10, 0)
        
        # Location bias: urban advantage
        location_factor = np.where(demographics['location'] == 'Urban', 30, 0)
        
        credit_score += age_factor + gender_factor + location_factor
        
        # Normalize to 300-850 range
        credit_score = 300 + (credit_score - credit_score.min()) / (credit_score.max() - credit_score.min()) * 550
        
        # Create default labels (1 = default, 0 = no default)
        default_probability = 1 / (1 + np.exp((credit_score - 650) / 50))
        default_labels = np.random.binomial(1, default_probability, n_samples)
        
        credit_data = pd.DataFrame({
            'partner_id': demographics['partner_id'],
            'credit_score': credit_score,
            'default_label': default_labels,
            'creditworthiness': pd.cut(credit_score, bins=[0, 580, 670, 740, 850], 
                                     labels=['Poor', 'Fair', 'Good', 'Excellent'])
        })
        
        return credit_data
    
    def generate_dataset(self, n_samples: int = 10000) -> pd.DataFrame:
        """Generate complete dataset for Project Nova."""
        print(f"Generating dataset with {n_samples} samples...")
        
        # Generate all components
        demographics = self.generate_demographics(n_samples)
        earnings = self.generate_earnings_data(demographics)
        performance = self.generate_performance_metrics(demographics)
        financial = self.generate_financial_behavior(demographics)
        credit = self.generate_credit_labels(demographics, earnings, performance, financial)
        
        # Merge all data
        dataset = demographics.merge(earnings, on='partner_id') \
                           .merge(performance, on='partner_id') \
                           .merge(financial, on='partner_id') \
                           .merge(credit, on='partner_id')
        
        print("Dataset generation complete!")
        return dataset
    
    def save_dataset(self, dataset: pd.DataFrame, filepath: str):
        """Save the generated dataset to CSV."""
        dataset.to_csv(filepath, index=False)
        print(f"Dataset saved to {filepath}")


if __name__ == "__main__":
    generator = NovaDataGenerator()
    data = generator.generate_dataset(10000)
    generator.save_dataset(data, 'data/simulated/nova_dataset.csv')
