"""
This module contains unit tests for model training and prediction functionality.
"""

import unittest
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Add parent directory to path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.train_models import train_classification_model, train_priority_model
from src.models.predict_models import predict_task_class, predict_task_priority


class TestModels(unittest.TestCase):
    """Test case for model training and prediction functions."""
    
    def setUp(self):
        """Set up test data."""
        # Create a small sample dataframe for training
        self.features_data = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100),
            'feature3': np.random.rand(100),
            'category': np.random.choice(['bug_fix', 'feature', 'documentation'], 100),
            'priority': np.random.choice(['high', 'medium', 'low'], 100)
        })
        
        # Create prediction features without target columns
        self.prediction_features = self.features_data.drop(columns=['category', 'priority'])
    
    def test_train_classification_model(self):
        """Test classification model training."""
        model = train_classification_model(
            self.features_data,
            target_col='category',
            model_type='naive_bayes',
            save_path=None
        )
        
        # Check that the model is created
        self.assertIsNotNone(model)
        
        # Check that the model has expected methods
        self.assertTrue(hasattr(model, 'predict'))
        self.assertTrue(hasattr(model, 'predict_proba'))
    
    def test_train_priority_model(self):
        """Test priority prediction model training."""
        model = train_priority_model(
            self.features_data,
            target_col='priority',
            model_type='random_forest',
            save_path=None
        )
        
        # Check that the model is created
        self.assertIsNotNone(model)
        
        # Check that the model has expected methods
        self.assertTrue(hasattr(model, 'predict'))
        self.assertTrue(hasattr(model, 'predict_proba'))
    
    def test_predict_task_class(self):
        """Test task classification prediction."""
        # Train a model
        model = train_classification_model(
            self.features_data,
            target_col='category',
            model_type='naive_bayes',
            save_path=None
        )
        
        # Make predictions
        predictions = predict_task_class(model, self.prediction_features)
        
        # Check that predictions are returned
        self.assertIsNotNone(predictions)
        self.assertGreater(len(predictions), 0)
        
        # Check that predicted categories are in the expected set
        self.assertTrue(all(cat in ['bug_fix', 'feature', 'documentation'] 
                          for cat in predictions['predicted_category']))
    
    def test_predict_task_priority(self):
        """Test task priority prediction."""
        # Train a model
        model = train_priority_model(
            self.features_data,
            target_col='priority',
            model_type='random_forest',
            save_path=None
        )
        
        # Make predictions
        predictions = predict_task_priority(model, self.prediction_features)
        
        # Check that predictions are returned
        self.assertIsNotNone(predictions)
        self.assertGreater(len(predictions), 0)
        
        # Check that predicted priorities are in the expected set
        self.assertTrue(all(pri in ['high', 'medium', 'low'] 
                          for pri in predictions['predicted_priority']))


if __name__ == '__main__':
    unittest.main()
