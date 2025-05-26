"""
This module contains unit tests for feature extraction functionality.
"""

import unittest
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Add parent directory to path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.features.build_features import (
    extract_features, extract_tfidf_features, 
    extract_numerical_features, extract_categorical_features
)


class TestFeatureExtraction(unittest.TestCase):
    """Test case for feature extraction functions."""
    
    def setUp(self):
        """Set up test data."""
        # Create a small sample dataframe
        self.sample_data = pd.DataFrame({
            'text_features': [
                'fix login bug special character',
                'add new search feature',
                'update api documentation reference guide'
            ],
            'processed_title': [
                'fix login bug',
                'add new feature',
                'update documentation'
            ],
            'processed_description': [
                'login form bug special character',
                'add new search feature',
                'update api documentation reference guide'
            ],
            'estimated_hours': [2, 5, 3],
            'days_to_deadline': [9, 13, 5],
            'status': ['todo', 'in_progress', 'review'],
            'assigned_to': ['john.doe', 'jane.smith', 'john.doe']
        })
    
    def test_extract_tfidf_features(self):
        """Test TF-IDF feature extraction."""
        text_series = self.sample_data['text_features']
        tfidf_features = extract_tfidf_features(text_series)
        
        # Check that the output is a matrix with the right shape
        self.assertEqual(tfidf_features.shape[0], len(text_series))
        self.assertTrue(tfidf_features.shape[1] > 0)
    
    def test_extract_numerical_features(self):
        """Test numerical feature extraction."""
        numerical_features = extract_numerical_features(self.sample_data)
        
        # Check that the output contains scaled features
        self.assertIn('scaled_estimated_hours', numerical_features)
        self.assertIn('scaled_days_to_deadline', numerical_features)
        
        # Check that scaling has been applied (mean should be close to 0)
        self.assertAlmostEqual(
            np.mean(numerical_features['scaled_estimated_hours']), 
            0, 
            delta=1e-10
        )
    
    def test_extract_categorical_features(self):
        """Test categorical feature extraction."""
        categorical_features = extract_categorical_features(self.sample_data)
        
        # Check that the categorical features are included
        self.assertIn('status', categorical_features)
        self.assertIn('assigned_to', categorical_features)
        
        # Check that one-hot encoding has been applied correctly
        status_encoded = categorical_features['status']
        self.assertEqual(status_encoded.shape[1], len(self.sample_data['status'].unique()))
        
        # Check that the first row has the 'todo' status encoded as 1
        first_row_status = status_encoded.iloc[0]
        todo_col = [col for col in first_row_status.index if 'todo' in col][0]
        self.assertEqual(first_row_status[todo_col], 1)
    
    def test_extract_features(self):
        """Test the main feature extraction function."""
        features_df = extract_features(self.sample_data, method='tfidf')
        
        # Check that the output is a DataFrame with the right shape
        self.assertIsInstance(features_df, pd.DataFrame)
        self.assertEqual(len(features_df), len(self.sample_data))
        
        # Check that numerical features are included
        self.assertIn('scaled_estimated_hours', features_df.columns)
        self.assertIn('scaled_days_to_deadline', features_df.columns)
        
        # Check that categorical features are included
        self.assertTrue(any('status_' in col for col in features_df.columns))
        self.assertTrue(any('assigned_to_' in col for col in features_df.columns))


if __name__ == '__main__':
    unittest.main()
