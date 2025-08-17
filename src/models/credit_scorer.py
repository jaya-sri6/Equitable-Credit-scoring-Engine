"""
Credit scoring model implementation for Project Nova.
Implements fair and equitable credit scoring using machine learning.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')


class NovaCreditScorer:
    """Fair credit scoring model for gig economy workers."""
    
    def __init__(self, model_type: str = 'random_forest'):
        """Initialize the credit scorer."""
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Preprocess data for model training."""
        # Separate features and target
        target_col = 'default_label'
        X = df.drop(columns=[target_col, 'partner_id', 'credit_score', 'creditworthiness'])
        y = df[target_col]
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le
            
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def create_model(self) -> Any:
        """Create the specified model type."""
        if self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                class_weight='balanced'
            )
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        elif self.model_type == 'logistic_regression':
            return LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def train(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Dict[str, float]:
        """Train the credit scoring model."""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Create and train model
        self.model = self.create_model()
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return metrics
    
    def predict_credit_score(self, features: pd.DataFrame) -> np.ndarray:
        """Predict credit scores for new applicants."""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
            
        # Preprocess features
        features_processed = features.copy()
        
        # Apply label encoding
        for col, le in self.label_encoders.items():
            if col in features_processed.columns:
                features_processed[col] = le.transform(features_processed[col].astype(str))
        
        # Scale features
        features_scaled = self.scaler.transform(features_processed)
        
        # Get probability of default
        default_prob = self.model.predict_proba(features_scaled)[:, 1]
        
        # Convert to credit score (300-850 range)
        credit_scores = 300 + (1 - default_prob) * 550
        
        return credit_scores
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from the trained model."""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
            
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance_df
        else:
            return pd.DataFrame()
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
            
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'model_type': self.model_type
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        self.model_type = model_data['model_type']
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    # Example usage
    from src.data.data_generator import NovaDataGenerator
    
    # Generate data
    generator = NovaDataGenerator()
    data = generator.generate_dataset(5000)
    
    # Train model
    scorer = NovaCreditScorer('random_forest')
    X, y = scorer.preprocess_data(data)
    metrics = scorer.train(X, y)
    
    print("Model Performance:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Save model
    scorer.save_model('models/nova_credit_scorer.pkl')
