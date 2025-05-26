# AI-Powered Task Management System

This project implements an intelligent task management system using NLP and machine learning techniques to automatically classify, prioritize, and assign tasks. It features a Streamlit-based interactive dashboard for task visualization, management, and comprehensive report generation, including PDF export.

## Features

-   **Intelligent Task Classification**: Uses NLP (TF-IDF) and a `RandomForestClassifier` to automatically categorize tasks (e.g., Bug fixes, Features, Documentation).
-   **Task Priority Prediction**: Predicts task priority (High, Medium, Low) based on its description.
-   **Workload Balancing**: Logic for suggesting task assignments based on workload.
-   **Interactive Dashboard**: Built with Streamlit for creating, viewing, managing tasks, and visualizing analytics.
-   **Comprehensive Reporting**: Generates detailed reports with executive summaries, model performance, task and workload analysis.
-   **PDF Export**: Allows exporting the generated report to PDF format using `xhtml2pdf`.
-   **Data-driven Recommendations**: Provides insights based on task patterns.

## Project Structure

```
AI_Task_Manager/
├── app.py                      # Main Streamlit application file
├── generate_report.py          # Module for generating reports (including PDF)
├── requirements.txt            # Python package dependencies
├── data/                       # Directory for data files (e.g., training_tasks.csv)
│   └── training_tasks.csv
├── models/                     # Directory for trained ML models
├── results/                    # Directory for output visualizations (if saved separately)
├── run.bat                     # Script to install dependencies and run the application (Windows)
├── delete_unnecessary_files.bat # Utility script to remove temporary/obsolete files
├── create_project_backup.bat   # Utility script to backup the project
└── README.md                   # This file
```

## Requirements

The main dependencies are listed in `requirements.txt`. Key packages include:
-   streamlit
-   pandas
-   numpy
-   scikit-learn
-   joblib
-   matplotlib
-   plotly
-   nltk
-   xhtml2pdf

## Setup and Installation

### Prerequisites
-   Python 3.x installed.
-   `pip` (Python package installer) available.

### Option 1: Using `run.bat` (Recommended for Windows)

1.  Ensure you have Python added to your PATH.
2.  Navigate to the project root directory in your terminal.
3.  Simply double-click the `run.bat` file, or execute it from the command line:
    ```bash
    run.bat
    ```
    This script will:
    *   Change to the script's directory.
    *   Install all required Python packages from `requirements.txt`.
    *   Download necessary NLTK data (`punkt`, `stopwords`, `wordnet`).
    *   Launch the Streamlit application (`app.py`).

### Option 2: Manual Setup

1.  **Clone/Download the Repository**:
    Get the project files onto your local machine.

2.  **Navigate to Project Directory**:
    Open a terminal or command prompt and change to the project's root directory.
    ```bash
    cd path/to/AI_Task_Manager
    ```

3.  **Create a Virtual Environment (Recommended)**:
    ```bash
    python -m venv venv
    # Activate the virtual environment
    # On Windows:
    venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

4.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

5.  **Download NLTK Data**:
    Run the following Python command in your terminal to download necessary NLTK resources:
    ```python
    python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
    ```

## How to Run

After completing the setup (either Option 1 or 2):

1.  If you used manual setup, ensure your virtual environment is activated.
2.  If you used `run.bat`, the application should already be running.
3.  To run manually after setup:
    ```bash
    streamlit run app.py
    ```
4.  The application will open in your default web browser (usually at `http://localhost:8501`).

## Using the Application

The application provides several sections accessible via the sidebar:

1.  **Dashboard**: Overview of task metrics, distributions, and workload visualizations.
2.  **Tasks**: Interface to create new tasks, view existing tasks, filter, and manage them.
3.  **Analysis**: Detailed analytics on task distribution by category, priority, and workload analysis by team members/departments.
4.  **Models**: Information about the machine learning models, with options for training or retraining.
5.  **Final Report**: A comprehensive project completion report. This section allows for viewing the report within the app and exporting it as a PDF.

## Key Components

*   **`app.py`**: The core Streamlit application. It handles the user interface, data input, task management features, and integrates other modules.
*   **`generate_report.py`**: Contains the logic for generating the detailed project report. This includes functions to compile data, create visualizations (which are then embedded or described), and convert the report content to HTML for PDF generation via `xhtml2pdf`.
*   **`data/training_tasks.csv`**: An example CSV file that can be used for training the task classification and priority prediction models. The application can also generate synthetic data.
*   **`models/`**: This directory is intended to store the trained machine learning models (e.g., `task_classifier.joblib`, `priority_predictor.joblib`). The application will load models from here or train new ones if they are not found.

## Utility Scripts

*   **`run.bat`**: (Windows) A convenience script that automates the installation of dependencies from `requirements.txt`, downloads NLTK data, and then starts the Streamlit application.
*   **`delete_unnecessary_files.bat`**: (Windows) A batch script to help clean up the project directory by removing specified temporary files, cache directories, or other non-essential items. *Review this script before running to ensure it targets only unnecessary files for your setup.*
*   **`create_project_backup.bat`**: (Windows) A batch script to create a timestamped backup of the entire project directory.

## Machine Learning Model

-   **Task Classification**: The system employs a `RandomForestClassifier` trained on TF-IDF features extracted from task descriptions to categorize tasks.
-   **Priority Prediction**: A similar model is used for predicting task priorities.
-   The models are saved and loaded using `joblib`. If pre-trained models are not found in the `models/` directory, the application can train them using available data (either loaded or synthetically generated).

## Week-wise Development Plan (Example)

### Week 1
- Data collection and exploratory data analysis
- Data cleaning and preprocessing
- NLP preprocessing on task descriptions (tokenization, stop-word removal, lemmatization)

### Week 2
- Feature extraction using TF-IDF
- Implementation of Task Classification model (e.g., RandomForest)
- Evaluation and tuning of the classification model

### Week 3
- Implementation of Priority Prediction model
- Development of workload balancing logic
- Hyperparameter tuning for all models

### Week 4
- Model finalization and integration into the application
- Development of the Streamlit dashboard and user interface
- Implementation of report generation (including PDF export)
- Final testing and documentation (like this README)

## Troubleshooting

-   **Application Fails to Start**:
    *   Ensure Python is installed and accessible via the system PATH.
    *   Verify that all dependencies in `requirements.txt` were installed correctly. If using a virtual environment, make sure it's activated.
    *   Check the terminal for any error messages that can point to the issue.
-   **NLTK Data Issues**: If you encounter errors related to NLTK resources (e.g., "punkt", "stopwords"), re-run the NLTK download command:
    `python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"`
-   **Model Loading/Training Errors**:
    *   Ensure the `models/` directory exists.
    *   If loading pre-trained models, check if the model files are present and not corrupted.
    *   The application is designed to attempt retraining if models are missing, provided there's data available.
-   **PDF Export Issues**:
    *   Confirm `xhtml2pdf` is correctly installed (`pip show xhtml2pdf`).
    *   Complex HTML structures or CSS might sometimes cause issues with PDF conversion. The `get_report_as_html` function in `generate_report.py` should produce clean HTML.
-   **Performance**: For performance issues with a large number of tasks, consider optimizing data handling or using more efficient UI update strategies in Streamlit if applicable.
