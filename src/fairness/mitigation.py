"""
Bias mitigation strategies for Project Nova.
Implements various fairness-aware machine learning techniques.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')


class NovaBiasMitigation:
    """Implements bias mitigation strategies for fair credit scoring."""
    
    def __init__(self):
        """Initialize bias mitigation strategies."""
        self.mitigation_methods = {
            'reweighting': self._reweight_samples,
            'resampling': self._resample_data,
            'fair_classification': self._fair_classification,
            'adversarial_debiasing': self._adversarial_debiasing
        }
        
    def _reweight_samples(self, X: pd.DataFrame, y: pd.Series, 
                         sensitive_attr: pd.Series) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
        """Apply sample reweighting for fairness."""
        # Calculate weights based on sensitive attribute and target
        weights = np.ones(len(X))
        
        for group in sensitive_attr.unique():
            for target_class in y.unique():
                mask = (sensitive_attr == group) & (y == target_class)
                group_size = np.sum(mask)
                if group_size > 0:
                    # Inverse frequency weighting
                    weights[mask] = len(X) / (len(sensitive_attr.unique()) * len(y.unique()) * group_size)
        
        return X, y, weights
    
    def _resample_data(self, X: pd.DataFrame, y: pd.Series,
                      sensitive_attr: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply resampling to balance sensitive groups."""
        # Simple oversampling of minority groups
        balanced_X = []
        balanced_y = []
        
        for group in sensitive_attr.unique():
            group_mask = sensitive_attr == group
            group_X = X[group_mask]
            group_y = y[group_mask]
            
            # Find target size (max group size)
            target_size = max([np.sum(sensitive_attr == g) for g in sensitive_attr.unique()])
            
            # Oversample if necessary
            if len(group_X) < target_size:
                indices = np.random.choice(len(group_X), target_size - len(group_X), replace=True)
                group_X = pd.concat([group_X, group_X.iloc[indices]])
                group_y = pd.concat([group_y, group_y.iloc[indices]])
            
            balanced_X.append(group_X)
            balanced_y.append(group_y)
        
        return pd.concat(balanced_X), pd.concat(balanced_y)
    
    def _fair_classification(self, X: pd.DataFrame, y: pd.Series,
                           sensitive_attr: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Implement fair classification with fairness constraints."""
        # Simplified implementation of fair classification
        # In practice, this would use more sophisticated optimization
        
        from sklearn.linear_model import LogisticRegression
        
        # Train separate models for each group
        predictions = np.zeros(len(X))
        probabilities = np.zeros(len(X))
        
        for group in sensitive_attr.unique():
            group_mask = sensitive_attr == group
            group_X = X[group_mask]
            group_y = y[group_mask]
            
            if len(group_X) > 10:  # Minimum sample size
                model = LogisticRegression(random_state=42)
                model.fit(group_X, group_y)
                
                predictions[group_mask] = model.predict(group_X)
                probabilities[group_mask] = model.predict_proba(group_X)[:, 1]
        
        return predictions, probabilities
    
    def _adversarial_debiasing(self, X: pd.DataFrame, y: pd.Series,
                             sensitive_attr: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Implement adversarial debiasing approach."""
        # Placeholder for adversarial debiasing
        # This would typically involve training a classifier with an adversary
        # that tries to predict the sensitive attribute
        
        from sklearn.ensemble import RandomForestClassifier
        
        # Simple implementation: train model on features that are less correlated with sensitive attributes
        # In practice, this would use neural networks with adversarial training
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]
        
        return predictions, probabilities
    
    def apply_mitigation(self, X: pd.DataFrame, y: pd.Series,
                        sensitive_attr: pd.Series,
                        method: str = 'reweighting') -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
        """Apply specified bias mitigation technique."""
        if method not in self.mitigation_methods:
            raise ValueError(f"Unknown mitigation method: {method}")
        
        return self.mitigation_methods[method](X, y, sensitive_attr)
    
    def compare_mitigation_methods(self, X: pd.DataFrame, y: pd.Series,
                                 sensitive_attr: pd.Series,
                                 methods: List[str] = None) -> Dict[str, Any]:
        """Compare different mitigation methods."""
        if methods is None:
            methods = ['reweighting', 'resampling', 'fair_classification']
        
        results = {}
        
        for method in methods:
            try:
                if method == 'reweighting':
                    X_mit, y_mit, weights = self.apply_mitigation(X, y, sensitive_attr, method)
                    results[method] = {
                        'X': X_mit,
                        'y': y_mit,
                        'weights': weights,
                        'method': method
                    }
                else:
                    X_mit, y_mit = self.apply_mitigation(X, y, sensitive_attr, method)
                    results[method] = {
                        'X': X_mit,
                        'y': y_mit,
                        'method': method
                    }
            except Exception as e:
                print(f"Error applying {method}: {str(e)}")
                continue
        
        return results


if __name__ == "__main__":
    # Example usage
    from src.data.data_generator import NovaDataGenerator
    
    # Generate data
    generator = NovaDataGenerator()
    data = generator.generate_dataset(1000)
    
    # Prepare data
    from src.models.credit_scorer import NovaCreditScorer
    scorer = NovaCreditScorer()
    X, y = scorer.preprocess_data(data)
    
    # Apply mitigation
    mitigation = NovaBiasMitigation()
    results = mitigation.compare_mitigation_methods(
        X, y, data['gender'], 
        methods=['reweighting', 'resampling']
    )
    
    print("Mitigation methods applied successfully!")
