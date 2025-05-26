# How to Use the AI-Powered Task Management System

This document provides instructions on how to use the AI-Powered Task Management System.

## Setup and Installation

1. Make sure you have Python 3.8+ installed on your system.

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Download the necessary NLTK data:
   ```
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
   ```

## Running the System

### Option 1: Using the run.bat script (Windows)

Simply execute the `run.bat` script, which will:
- Install required packages
- Download NLTK data
- Run the complete pipeline
- Generate results and visualizations

```
run.bat
```

### Option 2: Running individual steps

1. **Data Preparation**:
   ```
   python src/data/make_dataset.py
   ```

2. **Feature Engineering**:
   ```
   python src/features/build_features.py
   ```

3. **Model Training**:
   ```
   python src/models/train_models.py
   ```

4. **Making Predictions**:
   ```
   python src/app.py --predict
   ```

5. **Visualization**:
   ```
   python src/app.py --visualize
   ```

### Option 3: Running the Complete Pipeline

To run the entire process from data generation to visualization:

```
python run_pipeline.py
```

You can customize the pipeline with these arguments:
- `--data_path`: Path to input data file
- `--skip_training`: Skip model training step
- `--skip_visualizations`: Skip visualization creation

## Running the Demo

To see a quick demonstration of the system with sample tasks:

```
python demo.py
```

## Interactive Dashboard

To launch the interactive dashboard:

```
python src/app.py --visualize
```

The dashboard will be available at http://127.0.0.1:8050/

## Command Line Options

The main application (`src/app.py`) supports several command line options:

```
python src/app.py --help
```

Key options:
- `--data_path`: Path to the data file
- `--embedding`: Method for text embedding (tfidf, word2vec, bert)
- `--clf_model`: Classification model to use (naive_bayes, svm)
- `--priority_model`: Priority prediction model to use (random_forest, xgboost)
- `--train`: Train new models
- `--predict`: Make predictions on tasks
- `--visualize`: Create visualization dashboard
- `--tune`: Tune model hyperparameters

## Project Structure

- `data/`: Data files and datasets
- `models/`: Trained models and serialized objects
- `results/`: Output metrics, visualizations, and reports
- `src/`: Source code
  - `data/`: Data collection and preprocessing modules
  - `features/`: Feature engineering modules
  - `models/`: Model training and evaluation modules
  - `visualization/`: Visualization utilities
  - `utils/`: Helper utilities
- `tests/`: Unit tests

## Running Tests

To run all tests:

```
python -m unittest discover tests
```

To run specific tests:

```
python -m unittest tests.test_data
python -m unittest tests.test_features
python -m unittest tests.test_models
```
