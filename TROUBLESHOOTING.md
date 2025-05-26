# AI Task Manager Troubleshooting Guide

## Installation Issues

### Package Installation Errors

#### Problem: Errors with numpy/pandas installation
- **Solution 1**: Try installing a specific compatible version:
  ```
  pip install numpy==1.21.0 pandas==1.3.0
  ```
- **Solution 2**: Use an isolated environment:
  ```
  python -m venv venv
  venv\Scripts\activate  # Windows
  source venv/bin/activate  # Linux/macOS
  pip install -r requirements.txt
  ```

#### Problem: BLAS/LAPACK errors during numpy installation
- **Solution**:
  ```
  pip install numpy --no-binary :all:
  ```

#### Problem: Missing compiler for scipy installation
- **Solution**: Install Microsoft Visual C++ Build Tools on Windows, or build-essential package on Linux.

### UI Component Issues

#### Problem: Streamlit app shows warning about missing streamlit-lottie
- **Solution**: The app will run with reduced UI functionality without these packages.
  ```
  pip install streamlit-lottie streamlit-option-menu streamlit-elements
  ```

## Runtime Issues

### Application Crashes

#### Problem: Memory errors when processing large datasets
- **Solution**: Reduce the sample size in the demo.py file or add memory management code.

#### Problem: ModuleNotFoundError when importing modules
- **Solution**: Make sure you're running from the root directory of the project.
  ```
  cd AI_Task_Manager
  python demo.py
  ```

### Report Generation Issues

#### Problem: Final report doesn't show model performance metrics
- **Solution**: Make sure models have been trained and saved properly:
  ```
  python train_models.py
  ```
  
#### Problem: Charts in report showing "No data available"
- **Solution**: Check that your task data includes the necessary columns:
  ```python
  # Required columns for report visualization
  required_columns = ['category', 'priority', 'status', 'created_date', 'assignee', 'department']
  missing_columns = [col for col in required_columns if col not in your_dataframe.columns]
  print(f"Missing columns: {missing_columns}")
  ```

#### Problem: Exported report is incomplete
- **Solution**: The export functionality is a placeholder in this version. Use your browser's Print to PDF function to save the report.

### Performance Issues

#### Problem: Application runs slowly
- **Solution 1**: Try with a smaller dataset first
- **Solution 2**: Check if other resource-intensive applications are running

## Feature-Specific Issues

### Model Training

#### Problem: Model training fails
- **Solution**: Check the logs for specific error messages. Common issues:
  - Missing NLTK data: Run `python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"`
  - Insufficient data: Make sure you have enough tasks for training

#### Problem: "Model not loaded" error in Streamlit app
- **Solution 1**: Run the high-quality model generator (recommended):
  ```
  train_real_models.bat
  ```
- **Solution 2**: Run the dummy model generator for basic testing:
  ```
  generate_dummy_models.bat
  ```
- **Solution 3**: Check that the 'models' directory exists and has proper permissions

### Task Classification

#### Problem: Poor classification results or inaccurate predictions
- **Solution 1**: Use our high-quality trained models:
  ```
  train_real_models.bat
  ```
- **Solution 2**: The model improves with more training data. You can modify the number of training examples in train_models.py.

## Running Different Components

### Minimal Demo (Core ML Pipeline)
```
run_mini.bat  # Windows
```

### Full Streamlit UI
```
run_streamlit.bat  # Windows
./run_streamlit.sh  # Linux/macOS
```

### Running Tests
```
python -m pytest tests/
```

If you continue to experience issues, please:
1. Take a screenshot of the error
2. Note your operating system and Python version
3. Describe the steps to reproduce the issue
