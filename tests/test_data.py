"""
This module contains unit tests for data processing functionality.
"""

import unittest
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Add parent directory to path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.make_dataset import preprocess_data, preprocess_text, generate_synthetic_data


class TestDataProcessing(unittest.TestCase):
    """Test case for data processing functions."""
    
    def setUp(self):
        """Set up test data."""
        # Create a small sample dataframe
        self.sample_data = pd.DataFrame({
            'title': ['Fix login bug', 'Add new feature', 'Update documentation'],
            'description': ['The login form has a bug with special characters', 
                           'We need to add a new search feature', 
                           'Update the API documentation'],
            'created_date': ['2023-05-01', '2023-05-02', '2023-05-03'],
            'due_date': ['2023-05-10', '2023-05-15', '2023-05-08'],
            'priority': ['high', 'medium', 'low'],
            'category': ['bug_fix', 'feature', 'documentation']
        })
    
    def test_preprocess_text(self):
        """Test text preprocessing function."""
        test_text = "This is a Test. With special-characters & stopwords!"
        processed_text = preprocess_text(test_text)
        
        # Check that text is lowercased and special characters are removed
        self.assertFalse(any(c in processed_text for c in ['.', '!', '&', '-']))
        self.assertFalse(any(c.isupper() for c in processed_text))
        
        # Check that stopwords are removed
        self.assertNotIn('this', processed_text)
        self.assertNotIn('is', processed_text)
        self.assertNotIn('a', processed_text)
        self.assertNotIn('with', processed_text)
        
        # Check that content words are kept
        self.assertIn('test', processed_text)
        self.assertIn('special', processed_text)
        self.assertIn('character', processed_text)
        self.assertIn('stopword', processed_text)
    
    def test_preprocess_data(self):
        """Test data preprocessing function."""
        processed_df = preprocess_data(self.sample_data)
        
        # Check that new columns are added
        self.assertIn('processed_title', processed_df.columns)
        self.assertIn('processed_description', processed_df.columns)
        self.assertIn('text_features', processed_df.columns)
        
        # Check that date columns are converted to datetime
        self.assertTrue(pd.api.types.is_datetime64_dtype(processed_df['created_date']))
        self.assertTrue(pd.api.types.is_datetime64_dtype(processed_df['due_date']))
        
        # Check that days_to_deadline is calculated
        self.assertIn('days_to_deadline', processed_df.columns)
        self.assertEqual(processed_df['days_to_deadline'].iloc[0], 9)  # 10th - 1st = 9 days
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        n_samples = 10
        df = generate_synthetic_data(n_samples=n_samples, output_path=None)
        
        # Check that the correct number of samples is generated
        self.assertEqual(len(df), n_samples)
        
        # Check that required columns are present
        required_cols = ['task_id', 'title', 'description', 'created_date', 
                        'due_date', 'priority', 'category', 'assigned_to', 'status']
        for col in required_cols:
            self.assertIn(col, df.columns)
        
        # Check priority values
        self.assertTrue(all(p in ['high', 'medium', 'low'] for p in df['priority']))
        
        # Check status values
        self.assertTrue(all(s in ['todo', 'in_progress', 'review', 'done'] for s in df['status']))


if __name__ == '__main__':
    unittest.main()
