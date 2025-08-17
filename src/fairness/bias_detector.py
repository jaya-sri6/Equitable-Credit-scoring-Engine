"""
Bias detection and analysis tools for Project Nova.
Implements fairness metrics and bias detection algorithms.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


class NovaBiasDetector:
    """Detects and analyzes bias in credit scoring models."""
    
    def __init__(self):
        """Initialize the bias detector."""
        self.bias_metrics = {}
        
    def demographic_parity(self, y_pred: np.ndarray, sensitive_attr: pd.Series) -> Dict[str, float]:
        """Calculate demographic parity across sensitive attributes."""
        results = {}
        unique_groups = sensitive_attr.unique()
        
        for group in unique_groups:
            group_mask = sensitive_attr == group
            group_rate = np.mean(y_pred[group_mask])
            results[f'{group}_approval_rate'] = group_rate
            
        # Calculate maximum difference
        rates = list(results.values())
        results['max_demographic_parity_diff'] = max(rates) - min(rates)
        
        return results
    
    def equalized_odds(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      sensitive_attr: pd.Series) -> Dict[str, Dict[str, float]]:
        """Calculate equalized odds across sensitive attributes."""
        results = {}
        unique_groups = sensitive_attr.unique()
        
        for group in unique_groups:
            group_mask = sensitive_attr == group
            y_true_group = y_true[group_mask]
            y_pred_group = y_pred[group_mask]
            
            # Calculate TPR and FPR
            tn, fp, fn, tp = confusion_matrix(y_true_group, y_pred_group).ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            results[group] = {
                'true_positive_rate': tpr,
                'false_positive_rate': fpr
            }
        
        return results
    
    def equal_opportunity(self, y_true: np.ndarray, y_pred: np.ndarray,
                         sensitive_attr: pd.Series) -> Dict[str, float]:
        """Calculate equal opportunity (TPR parity) across groups."""
        results = {}
        unique_groups = sensitive_attr.unique()
        
        tpr_values = []
        for group in unique_groups:
            group_mask = sensitive_attr == group
            y_true_group = y_true[group_mask]
            y_pred_group = y_pred[group_mask]
            
            tn, fp, fn, tp = confusion_matrix(y_true_group, y_pred_group).ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            results[f'{group}_tpr'] = tpr
            tpr_values.append(tpr)
        
        results['max_tpr_difference'] = max(tpr_values) - min(tpr_values)
        
        return results
    
    def calibration_analysis(self, y_true: np.ndarray, y_prob: np.ndarray,
                           sensitive_attr: pd.Series, n_bins: int = 10) -> Dict[str, pd.DataFrame]:
        """Analyze calibration across sensitive groups."""
        results = {}
        unique_groups = sensitive_attr.unique()
        
        for group in unique_groups:
            group_mask = sensitive_attr == group
            y_true_group = y_true[group_mask]
            y_prob_group = y_prob[group_mask]
            
            # Bin predictions
            bins = np.linspace(0, 1, n_bins + 1)
            bin_indices = np.digitize(y_prob_group, bins) - 1
            
            calibration_data = []
            for i in range(n_bins):
                bin_mask = bin_indices == i
                if np.sum(bin_mask) > 0:
                    bin_prob = np.mean(y_prob_group[bin_mask])
                    bin_true = np.mean(y_true_group[bin_mask])
                    bin_count = np.sum(bin_mask)
                    calibration_data.append({
                        'bin_center': (bins[i] + bins[i+1]) / 2,
                        'predicted_prob': bin_prob,
                        'actual_prob': bin_true,
                        'count': bin_count
                    })
            
            results[group] = pd.DataFrame(calibration_data)
        
        return results
    
    def statistical_parity_difference(self, y_pred: np.ndarray, 
                                    sensitive_attr: pd.Series,
                                    privileged_group: str) -> Dict[str, float]:
        """Calculate statistical parity difference for each group."""
        results = {}
        privileged_rate = np.mean(y_pred[sensitive_attr == privileged_group])
        
        for group in sensitive_attr.unique():
            group_rate = np.mean(y_pred[sensitive_attr == group])
            results[f'{group}_statistical_parity_diff'] = group_rate - privileged_rate
            
        return results
    
    def disparate_impact_ratio(self, y_pred: np.ndarray,
                             sensitive_attr: pd.Series,
                             privileged_group: str) -> Dict[str, float]:
        """Calculate disparate impact ratio for each group."""
        results = {}
        privileged_rate = np.mean(y_pred[sensitive_attr == privileged_group])
        
        for group in sensitive_attr.unique():
            if group != privileged_group:
                group_rate = np.mean(y_pred[sensitive_attr == group])
                ratio = group_rate / privileged_rate if privileged_rate > 0 else 0
                results[f'{group}_disparate_impact_ratio'] = ratio
                
        return results
    
    def generate_bias_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                           y_prob: np.ndarray, sensitive_attrs: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive bias analysis report."""
        report = {}
        
        for attr_name in sensitive_attrs.columns:
            attr_values = sensitive_attrs[attr_name]
            
            # Calculate all metrics for this attribute
            report[attr_name] = {
                'demographic_parity': self.demographic_parity(y_pred, attr_values),
                'equalized_odds': self.equalized_odds(y_true, y_pred, attr_values),
                'equal_opportunity': self.equal_opportunity(y_true, y_pred, attr_values),
                'statistical_parity': self.statistical_parity_difference(y_pred, attr_values, 
                                                                       attr_values.value_counts().index[0]),
                'disparate_impact': self.disparate_impact_ratio(y_pred, attr_values,
                                                              attr_values.value_counts().index[0]),
                'calibration': self.calibration_analysis(y_true, y_prob, attr_values)
            }
        
        return report
    
    def plot_bias_analysis(self, report: Dict[str, Any], save_path: str = None):
        """Create visualizations for bias analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Bias Analysis Results', fontsize=16)
        
        # Plot 1: Demographic Parity
        ax1 = axes[0, 0]
        for attr_name, metrics in report.items():
            dp_data = metrics['demographic_parity']
            groups = [k.replace('_approval_rate', '') for k in dp_data.keys() 
                     if k != 'max_demographic_parity_diff']
            rates = [dp_data[k] for k in dp_data.keys() if k != 'max_demographic_parity_diff']
            ax1.bar(groups, rates, label=attr_name, alpha=0.7)
        ax1.set_title('Demographic Parity')
        ax1.set_ylabel('Approval Rate')
        ax1.legend()
        
        # Plot 2: Equal Opportunity
        ax2 = axes[0, 1]
        for attr_name, metrics in report.items():
            eo_data = metrics['equal_opportunity']
            groups = [k.replace('_tpr', '') for k in eo_data.keys() 
                     if k != 'max_tpr_difference']
            tprs = [eo_data[k] for k in eo_data.keys() if k != 'max_tpr_difference']
            ax2.bar(groups, tprs, label=attr_name, alpha=0.7)
        ax2.set_title('Equal Opportunity (TPR)')
        ax2.set_ylabel('True Positive Rate')
        ax2.legend()
        
        # Plot 3: Statistical Parity Difference
        ax3 = axes[1, 0]
        bias_data = []
        labels = []
        for attr_name, metrics in report.items():
            sp_data = metrics['statistical_parity']
            for group, value in sp_data.items():
                bias_data.append(value)
                labels.append(f"{attr_name}_{group}")
        ax3.barh(labels, bias_data)
        ax3.set_title('Statistical Parity Difference')
        ax3.set_xlabel('Difference from Privileged Group')
        ax3.axvline(x=0, color='black', linestyle='--')
        
        # Plot 4: Disparate Impact Ratio
        ax4 = axes[1, 1]
        di_data = []
        labels = []
        for attr_name, metrics in report.items():
            di_metrics = metrics['disparate_impact']
            for group, value in di_metrics.items():
                di_data.append(value)
                labels.append(f"{attr_name}_{group}")
        ax4.barh(labels, di_data)
        ax4.set_title('Disparate Impact Ratio')
        ax4.set_xlabel('Ratio to Privileged Group')
        ax4.axvline(x=0.8, color='red', linestyle='--', label='80% Rule Threshold')
        ax4.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    # Example usage
    from src.data.data_generator import NovaDataGenerator
    
    # Generate data
    generator = NovaDataGenerator()
    data = generator.generate_dataset(1000)
    
    # Create dummy predictions
    y_true = data['default_label'].values
    y_pred = np.random.binomial(1, 0.3, len(data))
    y_prob = np.random.random(len(data))
    
    # Sensitive attributes
    sensitive_attrs = data[['gender', 'ethnicity', 'age']].copy()
    sensitive_attrs['age'] = pd.cut(sensitive_attrs['age'], bins=[0, 30, 45, 100], 
                                   labels=['Young', 'Middle', 'Senior'])
    
    # Analyze bias
    detector = NovaBiasDetector()
    report = detector.generate_bias_report(y_true, y_pred, y_prob, sensitive_attrs)
    
    # Print summary
    for attr, metrics in report.items():
        print(f"\n{attr.upper()} Bias Analysis:")
        print(f"Max Demographic Parity Diff: {metrics['demographic_parity']['max_demographic_parity_diff']:.3f}")
        print(f"Max Equal Opportunity Diff: {metrics['equal_opportunity']['max_tpr_difference']:.3f}")
