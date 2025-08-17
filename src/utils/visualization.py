"""
Visualization utilities for Project Nova.
Provides plotting and visualization functions for data analysis and model evaluation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, Any, List


def plot_credit_score_distribution(data: pd.DataFrame, save_path: str = None):
    """Plot credit score distribution."""
    plt.figure(figsize=(12, 6))
    sns.histplot(data['credit_score'], bins=50, kde=True)
    plt.axvline(x=580, color='red', linestyle='--', label='Fair Credit Threshold')
    plt.axvline(x=670, color='orange', linestyle='--', label='Good Credit Threshold')
    plt.title('Credit Score Distribution')
    plt.xlabel('Credit Score')
    plt.ylabel('Frequency')
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_feature_importance(importance_df: pd.DataFrame, save_path: str = None):
    """Plot feature importance from model."""
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=importance_df.head(20))
    plt.title('Top 20 Feature Importance')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_bias_analysis(results: Dict[str, Any], save_path: str = None):
    """Plot bias analysis results."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Bias Analysis Results', fontsize=16)
    
    # Demographic Parity
    ax1 = axes[0, 0]
    for attr_name, metrics in results.items():
        dp_data = metrics['demographic_parity']
        groups = [k.replace('_approval_rate', '') for k in dp_data.keys() 
                 if k != 'max_demographic_parity_diff']
        rates = [dp_data[k] for k in dp_data.keys() if k != 'max_demographic_parity_diff']
        ax1.bar(groups, rates, label=attr_name, alpha=0.7)
    ax1.set_title('Demographic Parity')
    ax1.set_ylabel('Approval Rate')
    ax1.legend()
    
    # Equal Opportunity
    ax2 = axes[0, 1]
    for attr_name, metrics in results.items():
        eo_data = metrics['equal_opportunity']
        groups = list(eo_data.keys())
        tprs = [eo_data[g]['true_positive_rate'] for g in groups]
        ax2.bar(groups, tprs, label=attr_name, alpha=0.7)
    ax2.set_title('Equal Opportunity (TPR)')
    ax2.set_ylabel('True Positive Rate')
    ax2.legend()
    
    # Statistical Parity Difference
    ax3 = axes[1, 0]
    bias_data = []
    labels = []
    for attr_name, metrics in results.items():
        sp_data = metrics['statistical_parity']
        for group, value in sp_data.items():
            bias_data.append(value)
            labels.append(f"{attr_name}_{group}")
    ax3.barh(labels, bias_data)
    ax3.set_title('Statistical Parity Difference')
    ax3.set_xlabel('Difference from Privileged Group')
    ax3.axvline(x=0, color='black', linestyle='--')
    
    # Disparate Impact Ratio
    ax4 = axes[1, 1]
    di_data = []
    labels = []
    for attr_name, metrics in results.items():
        di_metrics = metrics['disparate_impact']
        for group, value in di_metrics.items():
            di_data.append(value)
            labels.append(f"{attr_name}_{group}")
    ax4.barh(labels, di_data)
    ax4.set_title('Disparate Impact Ratio')
    ax4.set_xlabel('Ratio to Privileged Group')
    ax4.axvline(x=0.8, color='red', linestyle='--', label='80% Rule')
    ax4.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_correlation_matrix(data: pd.DataFrame, save_path: str = None):
    """Plot correlation matrix of features."""
    plt.figure(figsize=(15, 12))
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    corr_matrix = data[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title('Feature Correlation Matrix')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_model_performance(metrics: Dict[str, float], save_path: str = None):
    """Plot model performance metrics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar plot of metrics
    ax1.bar(metrics.keys(), metrics.values())
    ax1.set_title('Model Performance Metrics')
    ax1.set_ylabel('Score')
    ax1.set_ylim(0, 1)
    
    # ROC Curve placeholder
    ax2.plot([0, 1], [0, 1], 'k--', label='Random')
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curve')
    ax2.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    print("Visualization utilities loaded successfully!")
