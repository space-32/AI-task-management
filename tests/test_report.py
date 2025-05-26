"""
This module contains unit tests for the report generation functionality.
"""

import unittest
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
import tempfile
import json
from unittest.mock import patch, MagicMock

# Add parent directory to path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import the report generation functionality
# Note: In the actual import, we'd mock streamlit since it's UI-based
from generate_report import generate_final_report

class TestReportGeneration(unittest.TestCase):
    """Test case for report generation functions."""
    
    def setUp(self):
        """Set up test data."""
        # Create a small sample dataframe with all necessary columns
        self.sample_tasks = pd.DataFrame({
            'task_id': [1, 2, 3, 4, 5],
            'title': [
                'Fix login bug with special characters',
                'Add new search feature to dashboard',
                'Update API documentation',
                'Refactor payment processing module',
                'Design new landing page'
            ],
            'description': [
                'The login form crashes when users enter special characters',
                'Implement a search feature on the dashboard',
                'Update our API documentation to include new endpoints',
                'Refactor the payment processing code to improve performance',
                'Design a new landing page with modern aesthetics'
            ],
            'category': ['bug_fix', 'feature', 'documentation', 'refactoring', 'design'],
            'priority': ['high', 'medium', 'low', 'medium', 'high'],
            'created_date': pd.to_datetime(['2025-04-01', '2025-04-05', '2025-04-10', '2025-04-15', '2025-04-20']),
            'due_date': pd.to_datetime(['2025-04-15', '2025-05-01', '2025-04-30', '2025-05-15', '2025-05-20']),
            'estimated_hours': [4, 16, 8, 24, 12],
            'assignee': ['john.doe', 'jane.smith', 'john.doe', 'alex.wong', 'jane.smith'],
            'status': ['completed', 'in_progress', 'completed', 'todo', 'in_progress'],
            'department': ['Engineering', 'Product', 'Engineering', 'Engineering', 'Design']
        })
        
        # Create mock models
        self.mock_category_model = MagicMock()
        self.mock_category_model.named_steps = {
            'tfidf': MagicMock(),
            'classifier': MagicMock()
        }
        self.mock_category_model.named_steps['tfidf'].get_params.return_value = {
            'max_features': 1000,
            'ngram_range': (1, 2),
            'stop_words': 'english'
        }
        self.mock_category_model.named_steps['classifier'].get_params.return_value = {
            'n_estimators': 100,
            'max_depth': 10
        }
        
        self.mock_priority_model = MagicMock()
        self.mock_priority_model.named_steps = {
            'tfidf': MagicMock(),
            'classifier': MagicMock()
        }
        self.mock_priority_model.named_steps['tfidf'].get_params.return_value = {
            'max_features': 1000,
            'ngram_range': (1, 2),
            'stop_words': 'english'
        }
        self.mock_priority_model.named_steps['classifier'].get_params.return_value = {
            'n_estimators': 100,
            'max_depth': 10
        }
        
    @patch('generate_report.st')
    def test_report_generation_with_data(self, mock_st):
        """Test that report generation works with valid data."""
        # Configure the mocks
        mock_st.write = MagicMock()
        mock_st.header = MagicMock()
        
        # Call the function
        generate_final_report(self.sample_tasks, self.mock_category_model, self.mock_priority_model)
        
        # Verify expected streamlit calls were made
        mock_st.title.assert_called_with("📊 AI Task Management System - Final Report")
        mock_st.header.assert_any_call("1. Executive Summary")
        mock_st.header.assert_any_call("2. Model Performance")
        mock_st.header.assert_any_call("3. Task Analysis")
        mock_st.header.assert_any_call("4. Workload Analysis")
        mock_st.header.assert_any_call("5. Recommendations")
        mock_st.header.assert_any_call("6. Conclusion")
        
    @patch('generate_report.st')
    def test_report_generation_no_data(self, mock_st):
        """Test that report generation handles empty data."""
        # Empty DataFrame
        empty_df = pd.DataFrame()
        
        # Configure the mocks
        mock_st.write = MagicMock()
        mock_st.warning = MagicMock()
        
        # Call the function
        generate_final_report(empty_df, self.mock_category_model, self.mock_priority_model)
        
        # Verify warning was shown
        mock_st.warning.assert_called_with("No task data available for report generation.")
        
    @patch('generate_report.st')
    def test_report_generation_no_models(self, mock_st):
        """Test that report generation works with no models."""
        # Configure the mocks
        mock_st.write = MagicMock()
        
        # Call the function without models
        generate_final_report(self.sample_tasks, None, None)
        
        # Verify a warning was shown about the models
        mock_st.warning.assert_called_with("No models available for performance analysis.")

if __name__ == '__main__':
    unittest.main()
