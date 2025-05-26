"""
AI-Powered Task Management System - All-in-One Application

This is a complete Streamlit application that includes all the necessary components
for the AI-Powered Task Management System, including data processing, model training,
task classification, priority prediction, and visualization.

Run with: streamlit run app.py
"""

import os
import sys
import time
import json
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import requests
import random
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Import the export functionality module
from export_functionality import export_data as export_functionality

# Import the final report generation module
from generate_report import generate_final_report, add_report_to_sidebar

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s]: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Try to import optional dependencies
try:
    from streamlit_lottie import st_lottie
    LOTTIE_AVAILABLE = True
except ImportError:
    LOTTIE_AVAILABLE = False
    st.warning("streamlit-lottie package not found. Some animations will be disabled.")

try:
    from streamlit_option_menu import option_menu
    OPTION_MENU_AVAILABLE = True
except ImportError:
    OPTION_MENU_AVAILABLE = False
    st.warning("streamlit-option-menu package not found. Using standard tabs instead.")

# Add the project directory to path if needed
project_dir = os.path.abspath(os.path.dirname(__file__))
if project_dir not in sys.path:
    sys.path.append(project_dir)

# Make sure we can find our data and models
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

# Configure the Streamlit page
st.set_page_config(
    page_title="AI Task Manager",
    page_icon="✅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define task categories for the system
TASK_CATEGORIES = {
    'bug_fix': [
        'fix', 'bug', 'issue', 'error', 'problem', 'crash', 'exception', 'failure',
        'defect', 'fault', 'glitch', 'patch', 'repair', 'resolve', 'troubleshoot'
    ],
    'feature': [
        'feature', 'implement', 'add', 'create', 'develop', 'build', 'enhance', 
        'functionality', 'capability', 'support', 'enable', 'new', 'introduce'
    ],
    'documentation': [
        'document', 'wiki', 'readme', 'guide', 'manual', 'instruction', 'comment', 
        'specification', 'desc', 'write', 'update docs', 'documentation'
    ],
    'testing': [
        'test', 'QA', 'quality', 'verify', 'validate', 'check', 'assert', 'automate', 
        'unit test', 'integration test', 'regression test', 'coverage'
    ],
    'refactoring': [
        'refactor', 'clean', 'optimize', 'improve', 'simplify', 'rewrite', 'restructure', 
        'reorganize', 'rename', 'redesign', 'modernize', 'performance'
    ],
    'maintenance': [
        'update', 'upgrade', 'maintain', 'migrate', 'version', 'dependency', 
        'package', 'library', 'release', 'deploy', 'infrastructure'
    ],
    'design': [
        'design', 'UI', 'UX', 'interface', 'mockup', 'wireframe', 'prototype', 
        'layout', 'style', 'visual', 'appearance', 'theme', 'user experience'
    ],
    'research': [
        'research', 'investigate', 'explore', 'study', 'analyze', 'evaluate', 
        'review', 'POC', 'proof of concept', 'feasibility', 'benchmark'
    ]
}

# ---------------------------------------------------------------------------------
# Data and Model Functions
# ---------------------------------------------------------------------------------

def load_lottieurl(url):
    """Load a Lottie animation from URL"""
    if not LOTTIE_AVAILABLE:
        return None
    
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

def generate_synthetic_tasks(n_tasks=1000):
    """Generate realistic synthetic tasks for training models."""
    print(f"Generating {n_tasks} synthetic tasks...")
    
    # Task categories and their distribution
    categories = list(TASK_CATEGORIES.keys())
    category_probabilities = [0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]  # Adjust as needed
    
    # Task priority distribution
    priority_distribution = {
        'high': 0.2,    # 20% high priority
        'medium': 0.5,  # 50% medium priority
        'low': 0.3      # 30% low priority
    }
    
    # Generate tasks
    tasks = []
    task_id = 1
    current_date = datetime.now()
    priorities = list(priority_distribution.keys())
    priority_probabilities = list(priority_distribution.values())
    
    components = [
        "login system", "payment module", "user dashboard", "admin panel", "API", 
        "database", "authentication", "search feature", "notification system",
        "reporting tool", "mobile app", "settings page", "profile section"
    ]
    
    users = [
        "john.doe", "jane.smith", "alex.wong", "sara.johnson", "mike.brown", 
        "lisa.white", "david.miller", "emma.wilson", "robert.taylor"
    ]
    
    departments = [
        "Engineering", "Product", "Design", "QA", "DevOps", "Frontend", "Backend", "Mobile"
    ]
    
    for _ in range(n_tasks):
        # Select category and priority
        category = np.random.choice(categories, p=category_probabilities)
        priority = np.random.choice(priorities, p=priority_probabilities)
        
        # Generate task title and description
        keywords = TASK_CATEGORIES[category]
        component = np.random.choice(components)
        
        if category == 'bug_fix':
            title = f"Fix {np.random.choice(['issue', 'bug', 'error', 'problem'])} in {component}"
            description = f"We need to address an issue in the {component} that's causing problems."
        elif category == 'feature':
            title = f"Implement {np.random.choice(['new', 'enhanced', 'improved'])} {component}"
            description = f"We need to add new functionality to the {component}."
        elif category == 'documentation':
            title = f"Update documentation for {component}"
            description = f"The {component} documentation needs to be updated."
        elif category == 'testing':
            title = f"Create tests for {component}"
            description = f"We need better test coverage for the {component}."
        elif category == 'design':
            title = f"Design new UI for {component}"
            description = f"The {component} needs a visual refresh."
        elif category == 'research':
            title = f"Research options for {component}"
            description = f"We need to explore alternatives for the {component}."
        elif category == 'maintenance':
            title = f"Update dependencies in {component}"
            description = f"The {component} has outdated packages."
        else:
            title = f"Refactor {component} code"
            description = f"The {component} code needs to be improved and optimized."
            
        # Add keywords to help the model learn
        description += f" Keywords: {', '.join(random.sample(keywords, min(3, len(keywords))))}"
        
        # Generate dates and other metadata
        created_date_str = (current_date - timedelta(days=random.randint(1, 30))).strftime('%Y-%m-%d')
        due_date_str = (current_date + timedelta(days=random.randint(1, 30))).strftime('%Y-%m-%d')
        
        # Assign to random user and department
        assignee = np.random.choice(users)
        department = np.random.choice(departments)
        
        # Estimated hours based on priority
        if priority == 'high':
            estimated_hours = random.randint(4, 16)
        elif priority == 'medium':
            estimated_hours = random.randint(2, 8)
        else:
            estimated_hours = random.randint(1, 4)
        
        # Determine status
        created_date = datetime.strptime(created_date_str, '%Y-%m-%d')
        due_date = datetime.strptime(due_date_str, '%Y-%m-%d')
        
        if due_date < current_date:
            # Past due date
            status_options = ['completed', 'overdue']
            status_probs = [0.7, 0.3]
        else:
            # Not yet due
            days_until_due = (due_date - current_date).days
            if days_until_due < 3:
                # Due soon
                status_options = ['in_progress', 'pending', 'blocked']
                status_probs = [0.6, 0.3, 0.1]
            else:
                # Due later
                status_options = ['todo', 'in_progress', 'pending', 'blocked']
                status_probs = [0.4, 0.3, 0.2, 0.1]
        
        status = np.random.choice(status_options, p=status_probs)
        
        # Store task data
        task = {
            'task_id': task_id,
            'title': title,
            'description': description,
            'category': category,
            'priority': priority,
            'created_date': created_date_str,
            'due_date': due_date_str,
            'estimated_hours': estimated_hours,
            'assignee': assignee,
            'department': department,
            'status': status
        }
        
        tasks.append(task)
        task_id += 1
    
    return pd.DataFrame(tasks)

def preprocess_data(df):
    """Preprocess the task data for model training."""
    processed_df = df.copy()
    
    # Combine title and description for text processing
    processed_df['text'] = processed_df['title'] + " " + processed_df['description']
    
    return processed_df

def visualize_hyperparameter_tuning(grid_search, param_name, metric='mean_test_score'):
    """Create a visualization of hyperparameter tuning results."""
    results = pd.DataFrame(grid_search.cv_results_)
    param_col = f'param_{param_name}'
    
    # Convert parameter values to string for proper display
    results[param_col] = results[param_col].astype(str)
    
    # Group by the parameter and get mean performance
    grouped = results.groupby(param_col)[metric].mean().reset_index()
    
    # Create the plot
    fig = px.line(
        grouped, 
        x=param_col, 
        y=metric,
        markers=True,
        labels={param_col: param_name, metric: 'Performance Score'},
        title=f'Performance vs {param_name}'
    )
    
    return fig

# Legacy export_functionality is now completely removed in favor of the imported export_functionality module
# from export_functionality import export_data as export_functionality

def train_models(df, models_dir='models'):
    """Train high-quality ML models for task management with hyperparameter tuning."""
    with st.spinner("Training machine learning models..."):
        # Ensure the models directory exists
        os.makedirs(models_dir, exist_ok=True)
        
        # Preprocess data
        processed_df = preprocess_data(df)
        
        # Split data for training and testing
        X = processed_df['text']
        y_category = processed_df['category']
        y_priority = processed_df['priority']
        
        X_train, X_test, y_cat_train, y_cat_test, y_pri_train, y_pri_test = train_test_split(
            X, y_category, y_priority, test_size=0.2, random_state=42
        )
        
        # Import GridSearchCV
        from sklearn.model_selection import GridSearchCV
        
        # 1. Task Category Classification Model with GridSearchCV
        st.write("Training category classification model with hyperparameter tuning...")
        
        # Define base pipeline
        clf_pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
            ('classifier', RandomForestClassifier(random_state=42))
        ])
        
        # Define parameter grid
        clf_param_grid = {
            'tfidf__max_features': [2000, 3000, 5000],
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 10, 20, 30]
        }
        
        # Progress bar for category model
        cat_progress = st.progress(0)
        cat_status = st.empty()
        cat_status.write("Starting hyperparameter search for category classifier...")
        
        # Create GridSearchCV
        clf_grid_search = GridSearchCV(
            clf_pipeline, 
            clf_param_grid, 
            cv=3, 
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit the grid search
        clf_grid_search.fit(X_train, y_cat_train)
        
        # Get best model
        clf_model = clf_grid_search.best_estimator_
        
        # Evaluate
        y_cat_pred = clf_model.predict(X_test)
        cat_accuracy = accuracy_score(y_cat_test, y_cat_pred)
        
        cat_progress.progress(1.0)
        cat_status.write(f"Category classification model trained with accuracy: {cat_accuracy:.4f}")
        st.write(f"Best parameters: {clf_grid_search.best_params_}")
        
        # Visualize hyperparameter tuning results for category model
        if st.checkbox("Show hyperparameter tuning results for category model"):
            param_name = st.selectbox("Select parameter to visualize", options=['max_features', 'n_estimators', 'max_depth'])
            fig_cat_tuning = visualize_hyperparameter_tuning(clf_grid_search, param_name)
            st.plotly_chart(fig_cat_tuning, use_container_width=True)
        
        # 2. Task Priority Prediction Model with GridSearchCV
        st.write("Training priority prediction model with hyperparameter tuning...")
        
        # Define base pipeline
        priority_pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
            ('classifier', RandomForestClassifier(random_state=42))
        ])
        
        # Define parameter grid
        priority_param_grid = {
            'tfidf__max_features': [2000, 3000, 5000],
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 10, 20, 30]
        }
        
        # Progress bar for priority model
        pri_progress = st.progress(0)
        pri_status = st.empty()
        pri_status.write("Starting hyperparameter search for priority classifier...")
        
        # Create GridSearchCV
        priority_grid_search = GridSearchCV(
            priority_pipeline, 
            priority_param_grid, 
            cv=3, 
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit the grid search
        priority_grid_search.fit(X_train, y_pri_train)
        
        # Get best model
        priority_model = priority_grid_search.best_estimator_
        
        # Evaluate
        y_pri_pred = priority_model.predict(X_test)
        pri_accuracy = accuracy_score(y_pri_test, y_pri_pred)
        
        pri_progress.progress(1.0)
        pri_status.write(f"Priority prediction model trained with accuracy: {pri_accuracy:.4f}")
        st.write(f"Best parameters: {priority_grid_search.best_params_}")
        
        # Visualize hyperparameter tuning results for priority model
        if st.checkbox("Show hyperparameter tuning results for priority model"):
            param_name = st.selectbox("Select parameter to visualize", options=['max_features', 'n_estimators', 'max_depth'])
            fig_pri_tuning = visualize_hyperparameter_tuning(priority_grid_search, param_name)
            st.plotly_chart(fig_pri_tuning, use_container_width=True)
        
        # Save the classification report
        st.write("Category Classification Report:")
        cat_report = classification_report(y_cat_test, y_cat_pred, output_dict=True)
        cat_report_df = pd.DataFrame(cat_report).transpose()
        st.dataframe(cat_report_df)
        
        st.write("Priority Classification Report:")
        pri_report = classification_report(y_pri_test, y_pri_pred, output_dict=True)
        pri_report_df = pd.DataFrame(pri_report).transpose()
        st.dataframe(pri_report_df)
        
        # Save models
        category_model_path = os.path.join(models_dir, 'category_classifier.joblib')
        priority_model_path = os.path.join(models_dir, 'priority_classifier.joblib')
        
        joblib.dump(clf_model, category_model_path)
        joblib.dump(priority_model, priority_model_path)
        
        # Also save with legacy names for compatibility
        joblib.dump(clf_model, os.path.join(models_dir, 'svm_classifier.pkl'))
        joblib.dump(priority_model, os.path.join(models_dir, 'xgboost_priority.pkl'))
        
        st.success("Models trained with hyperparameter optimization and saved successfully!")
        
        return clf_model, priority_model

def load_models(models_dir='models/', create_if_missing=True):
    """Load trained classification and priority prediction models."""
    logger.info(f"Loading trained models from {models_dir}")
    
    # Ensure the models directory exists
    os.makedirs(models_dir, exist_ok=True)
    
    # Define possible model paths to check in priority order
    potential_models = [
        # Look for the new high-quality model files first
        {
            'category': os.path.join(models_dir, 'category_classifier.joblib'),
            'priority': os.path.join(models_dir, 'priority_classifier.joblib')
        },
        # Legacy model file naming convention
        {
            'category': os.path.join(models_dir, 'svm_classifier.pkl'),
            'priority': os.path.join(models_dir, 'xgboost_priority.pkl')
        }
    ]
    
    # Try to find existing models
    for model_paths in potential_models:
        if os.path.exists(model_paths['category']) and os.path.exists(model_paths['priority']):
            try:
                clf_model = joblib.load(model_paths['category'])
                priority_model = joblib.load(model_paths['priority'])
                logger.info(f"Models loaded successfully from {model_paths['category']} and {model_paths['priority']}")
                return clf_model, priority_model
            except Exception as e:
                logger.warning(f"Found model files but couldn't load them: {str(e)}")
                continue
    
    # No valid models found - create new ones if requested
    if create_if_missing:
        st.warning("Model files not found. Creating new models with training data...")
        
        # Generate training data
        tasks_df = generate_synthetic_tasks(n_tasks=2000)
        
        # Train new models
        return train_models(tasks_df, models_dir)
    
    else:
        st.error(f"Model files not found at expected locations in {models_dir}")
        raise FileNotFoundError(f"Model files not found in {models_dir}")

def predict_task_class(task_text, model):
    """Predict the category of a task based on its description."""
    if hasattr(model, 'predict'):
        return model.predict([task_text])[0]
    else:
        return "Unknown"

def predict_task_priority(task_text, model):
    """Predict the priority of a task based on its description."""
    if hasattr(model, 'predict'):
        return model.predict([task_text])[0]
    else:
        return "medium"

def assign_tasks_to_users(tasks, users):
    """Simple workload balancing algorithm."""
    if len(users) == 0:
        return tasks
        
    # Get user workloads and skills
    user_workloads = {user: 0 for user in users}
    
    # Assign tasks
    for i, task in enumerate(tasks):
        if 'assignee' not in task or not task['assignee']:
            # Find user with lowest workload
            min_workload_user = min(user_workloads.items(), key=lambda x: x[1])[0]
            tasks[i]['assignee'] = min_workload_user
            user_workloads[min_workload_user] += task.get('estimated_hours', 1)
            
    return tasks

# ---------------------------------------------------------------------------------
# Streamlit UI Components
# ---------------------------------------------------------------------------------

def render_sidebar():
    """Render the sidebar with navigation and options."""
    st.sidebar.image("https://img.icons8.com/color/96/000000/task.png", width=100)
    st.sidebar.title("AI Task Manager")
    st.sidebar.write("Intelligent task management with AI")
    
    if OPTION_MENU_AVAILABLE:
        with st.sidebar:
            selected = option_menu(
                menu_title=None,
                options=["Dashboard", "Tasks", "Analysis", "Models", "Final Report"],
                icons=["house", "list-task", "graph-up", "gear", "file-earmark-text"],
                menu_icon="cast",
                default_index=0,
            )
    else:
        selected = st.sidebar.radio(
            "Navigation",
            ["Dashboard", "Tasks", "Analysis", "Models", "Final Report"],
            index=0
        )
    
    st.sidebar.divider()
    st.sidebar.info(
        "This AI-powered system uses ML to classify, prioritize, and assign tasks automatically."
    )
    st.sidebar.success("Models are loaded and ready to use!")
    
    # Add report generation button to sidebar if we're not already on the report page
    if selected != "Final Report":
        generate_report_clicked = add_report_to_sidebar()
        if generate_report_clicked:
            selected = "Final Report"
    
    return selected

def render_dashboard(tasks_df=None):
    """Render the dashboard with metrics and visualizations."""
    st.title("📊 Dashboard")
    st.subheader("Task Management Overview")
    
    # Display a notification about the new Final Report feature
    st.info("🆕 **NEW FEATURE:** Check out the new 'Final Report' feature in the sidebar navigation to generate comprehensive project reports with metrics, analysis, and recommendations!")
    
    if tasks_df is None or len(tasks_df) == 0:
        st.warning("No tasks available. Please add some tasks or generate synthetic data.")
        return
        
    # Display key metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Tasks", len(tasks_df))
    
    with col2:
        # Check if the 'status' column exists in the DataFrame
        if 'status' in tasks_df.columns:
            n_pending = len(tasks_df[tasks_df['status'].isin(['todo', 'in_progress', 'pending', 'blocked'])])
            st.metric("Pending Tasks", n_pending)
        else:
            # If status column doesn't exist, set pending count to N/A
            st.metric("Pending Tasks", "N/A")
    
    with col3:
        # Check if the 'status' column exists in the DataFrame
        if 'status' in tasks_df.columns:
            n_completed = len(tasks_df[tasks_df['status'] == 'completed'])
            st.metric("Completed Tasks", n_completed)
        else:
            # If status column doesn't exist, set completed count to N/A
            st.metric("Completed Tasks", "N/A")
    
    with col4:
        # Check if the 'status' column exists in the DataFrame
        if 'status' in tasks_df.columns:
            n_overdue = len(tasks_df[tasks_df['status'] == 'overdue'])
            st.metric("Overdue Tasks", n_overdue)
        else:
            # If status column doesn't exist, set overdue count to N/A
            st.metric("Overdue Tasks", "N/A")
    
    # Task Priority Distribution
    st.subheader("Task Priority Distribution")
    
    # Check if the 'priority' column exists
    if 'priority' in tasks_df.columns:
        priority_counts = tasks_df['priority'].value_counts()
        
        fig = px.pie(
            names=priority_counts.index,
            values=priority_counts.values,
            color=priority_counts.index,
            color_discrete_map={
                'high': '#ff4b4b',
                'medium': '#ffa64b',
                'low': '#37c978'
            },
            hole=0.4
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Display a message if the priority column doesn't exist
        st.info("Priority information not available in the current dataset.")
    
    # Task Categories
    st.subheader("Task Categories")
    
    # Check if the 'category' column exists
    if 'category' in tasks_df.columns:
        category_counts = tasks_df['category'].value_counts()
        
        fig = px.bar(
            x=category_counts.index,
            y=category_counts.values,
            color=category_counts.index,
            labels={'x': 'Category', 'y': 'Number of Tasks'}
        )
        fig.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Display a message if the category column doesn't exist
        st.info("Category information not available in the current dataset.")
    
    # Task Status
    st.subheader("Task Status")
    
    # Check if the 'status' column exists in the DataFrame
    if 'status' in tasks_df.columns:
        status_counts = tasks_df['status'].value_counts()
        status_colors = {
            'todo': '#9ac9f5',
            'in_progress': '#8294c4',
            'pending': '#ffcd6a',
            'blocked': '#ff7676',
            'completed': '#7ad17e',
            'overdue': '#ff5252'        }
        fig = px.bar(
            x=status_counts.index,
            y=status_counts.values,
            color=status_counts.index,
            color_discrete_map=status_colors,
            labels={'x': 'Status', 'y': 'Number of Tasks'}
        )
        fig.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Display a message if the status column doesn't exist
        st.info("Status information not available in the current dataset.")
    
    # Add export functionality for dashboard metrics
    st.divider()
    st.subheader("📥 Export Dashboard Data")
    with st.expander("Export Dashboard Data", expanded=False):
        st.write("Export task data and metrics from the dashboard.")
        export_functionality(tasks_df, include_analysis=True)

def render_tasks(tasks_df=None, category_model=None, priority_model=None):
    """Render the tasks view with management functionality."""
    st.title("📝 Tasks")
    
    if tasks_df is None:
        tasks_df = pd.DataFrame(columns=[
            'task_id', 'title', 'description', 'category', 'priority',
            'created_date', 'due_date', 'estimated_hours', 'assignee', 'status'
        ])
    
    # Add new task section
    with st.expander("Add New Task", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            title = st.text_input("Task Title")
            description = st.text_area("Task Description")
            category_options = sorted(list(TASK_CATEGORIES.keys()))
            category = st.selectbox("Category", category_options)
        
        with col2:
            priority = st.selectbox("Priority", ["high", "medium", "low"])
            due_date = st.date_input("Due Date", value=datetime.now() + timedelta(days=7))
            estimated_hours = st.number_input("Estimated Hours", min_value=1, max_value=100, value=4)
            
        # Users for assignment
        users = ["john.doe", "jane.smith", "alex.wong", "sara.johnson", "unassigned"]
        assignee = st.selectbox("Assign To", users)
        if assignee == "unassigned":
            assignee = None
            
        # Allow AI to suggest category and priority
        if st.checkbox("Let AI suggest category and priority"):
            if category_model is not None and priority_model is not None and title and description:
                combined_text = f"{title} {description}"
                suggested_category = predict_task_class(combined_text, category_model)
                suggested_priority = predict_task_priority(combined_text, priority_model)
                
                st.info(f"AI Suggestions: Category: {suggested_category}, Priority: {suggested_priority}")
                
                if st.button("Use AI Suggestions"):
                    category = suggested_category
                    priority = suggested_priority
            else:
                st.warning("AI models not loaded or task details incomplete")
                
        # Add the new task
        if st.button("Add Task"):
            if title and description:
                # Get the next task_id
                if len(tasks_df) > 0:
                    next_id = tasks_df['task_id'].max() + 1
                else:
                    next_id = 1
                    
                # Create new task
                new_task = {
                    'task_id': next_id,
                    'title': title,
                    'description': description,
                    'category': category,
                    'priority': priority,
                    'created_date': datetime.now().strftime('%Y-%m-%d'),
                    'due_date': due_date.strftime('%Y-%m-%d'),
                    'estimated_hours': estimated_hours,
                    'assignee': assignee,
                    'status': 'todo'                }
                # Add to DataFrame
                tasks_df = pd.concat([tasks_df, pd.DataFrame([new_task])], ignore_index=True)
                st.session_state.tasks = tasks_df
                st.success("Task added successfully!")
                st.rerun()
            else:
                st.error("Title and description are required!")
    
    # Filter and display tasks
    st.subheader("Task List")
    
    # Filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'category' in tasks_df.columns:
            filter_category = st.multiselect("Filter by Category", 
                                       options=['All'] + sorted(tasks_df['category'].unique().tolist()), 
                                       default=['All'])
        else:
            filter_category = ['All']
            st.text("Category filter not available")
    with col2:
        if 'priority' in tasks_df.columns:
            filter_priority = st.multiselect("Filter by Priority", 
                                      options=['All'] + sorted(tasks_df['priority'].unique().tolist()), 
                                      default=['All'])
        else:
            filter_priority = ['All']
            st.text("Priority filter not available")
    with col3:
        if 'status' in tasks_df.columns:
            filter_status = st.multiselect("Filter by Status", 
                                      options=['All'] + sorted(tasks_df['status'].unique().tolist()), 
                                      default=['All'])
        else:
            filter_status = ['All']
            st.text("Status filter not available")
    
    # Apply filters
    filtered_df = tasks_df.copy()
    
    if 'All' not in filter_category and 'category' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['category'].isin(filter_category)]
    if 'All' not in filter_priority and 'priority' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['priority'].isin(filter_priority)]
    if 'All' not in filter_status and 'status' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['status'].isin(filter_status)]
    
    # Display tasks
    if len(filtered_df) == 0:
        st.info("No tasks match the selected filters")
    else:
        # Prepare the DataFrame for display - select columns only if they exist
        columns_to_display = ['task_id', 'title']
        
        # Add optional columns if they exist
        for col in ['category', 'priority', 'due_date', 'assignee', 'status']:
            if col in filtered_df.columns:
                columns_to_display.append(col)
        
        display_df = filtered_df[columns_to_display]
          # Apply color styling
        def highlight_priority(s):
            if s == 'high':
                return 'background-color: #ffcccc'
            elif s == 'medium':
                return 'background-color: #ffffcc'
            elif s == 'low':
                return 'background-color: #ccffcc'
            return ''
              # Display the DataFrame
        if 'priority' in display_df.columns:
            # Use .map instead of deprecated .applymap
            st.dataframe(
                display_df.style.map(highlight_priority, subset=['priority']),
                use_container_width=True,
                height=400
            )
        else:
            st.dataframe(
                display_df,
                use_container_width=True,
                height=400
            )
        
        # Task details on selection
        selected_task_id = st.selectbox("Select a task to view details", filtered_df['task_id'].tolist())
        if selected_task_id:
            task = filtered_df[filtered_df['task_id'] == selected_task_id].iloc[0]
            st.subheader(f"Task Details: {task['title']}")
            
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Description**: {task['description']}")
                if 'category' in task:
                    st.write(f"**Category**: {task['category']}")
                if 'priority' in task:
                    st.write(f"**Priority**: {task['priority']}")
            
            with col2:
                if 'created_date' in task:
                    st.write(f"**Created**: {task['created_date']}")
                if 'due_date' in task:
                    st.write(f"**Due Date**: {task['due_date']}")
                if 'assignee' in task:
                    st.write(f"**Assignee**: {task['assignee'] if task['assignee'] else 'Unassigned'}")
                else:
                    st.write("**Assignee**: N/A")
                if 'status' in task:
                    st.write(f"**Status**: {task['status']}")
                if 'estimated_hours' in task:
                    st.write(f"**Estimated Hours**: {task['estimated_hours']}")
            
            # Update status
            if 'status' in task:
                status_options = ['todo', 'in_progress', 'pending', 'blocked', 'completed', 'overdue']
                current_status = task['status']
                try:
                    status_index = status_options.index(current_status)
                except ValueError:
                    status_index = 0  # Default to 'todo' if status is not in the options list
                
                new_status = st.selectbox(
                    "Update Status",
                    options=status_options,
                    index=status_index
                )
                
                if st.button("Update Task"):  # Update the task in the DataFrame
                    idx = tasks_df[tasks_df['task_id'] == selected_task_id].index[0]
                    tasks_df.at[idx, 'status'] = new_status
                    st.session_state.tasks = tasks_df
                    st.success("Task updated successfully!")
                    st.rerun()
    
    # Add export functionality at the end of the tasks view
    st.divider()
    st.subheader("📥 Export Tasks Data")
    with st.expander("Export Tasks Data", expanded=False):
        st.write("Export task data with current filters.")
        export_functionality(tasks_df, filtered_df)

def render_analysis(tasks_df=None):
    """Render the analysis view with detailed visualizations."""
    st.title("📈 Analysis")
    
    if tasks_df is None or len(tasks_df) == 0:
        st.warning("No tasks available for analysis. Please add some tasks first.")
        return
    
    # Task distribution over time
    st.subheader("Task Creation Over Time")
    
    if 'created_date' in tasks_df.columns:
        # Create a copy to avoid modifying the original DataFrame
        temp_df = tasks_df.copy()
        
        # Convert date columns to datetime
        temp_df['created_date'] = pd.to_datetime(temp_df['created_date'], errors='coerce')
        
        # Drop rows with invalid dates
        temp_df = temp_df.dropna(subset=['created_date'])
        
        if len(temp_df) > 0:
            # Group by creation date
            daily_tasks = temp_df.groupby(temp_df['created_date'].dt.date).size().reset_index(name='count')
            daily_tasks['created_date'] = pd.to_datetime(daily_tasks['created_date'])
            
            fig = px.line(
                daily_tasks, 
                x='created_date', 
                y='count',
                labels={'created_date': 'Date', 'count': 'Number of Tasks'},
                markers=True
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No valid creation dates available for analysis.")
    else:
        st.info("Creation date information not available in the current dataset.")
    
    # Categories vs Priorities Heatmap
    st.subheader("Task Categories vs Priorities")
    
    # Check if both category and priority columns exist before creating crosstab
    if 'category' in tasks_df.columns and 'priority' in tasks_df.columns:
        # Create a crosstab
        crosstab = pd.crosstab(tasks_df['category'], tasks_df['priority'])
        
        fig = px.imshow(
            crosstab,
            labels=dict(x="Priority", y="Category", color="Count"),
            x=crosstab.columns,
            y=crosstab.index,
            aspect="auto",
            color_continuous_scale='YlGnBu'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Category and/or priority information not available in the current dataset.")
    
    # Assignee Workload
    st.subheader("Team Member Workload")
    
    # Calculate workload
    if 'assignee' in tasks_df.columns:
        workload = tasks_df.groupby('assignee').agg({
            'task_id': 'count',
            'estimated_hours': 'sum' if 'estimated_hours' in tasks_df.columns else 'count'
        }).reset_index()
        workload.columns = ['Assignee', 'Task Count', 'Total Hours' if 'estimated_hours' in tasks_df.columns else 'Count']
        
        # Display as bar chart
        fig = px.bar(
            workload,
            x='Assignee',
            y=['Task Count', 'Total Hours' if 'estimated_hours' in tasks_df.columns else 'Count'],
            barmode='group',
            labels={'value': 'Count / Hours', 'variable': 'Metric'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Assignee information not available in the current dataset.")    # Status distribution by department
    st.subheader("Task Status by Department")
    
    if 'department' in tasks_df.columns and 'status' in tasks_df.columns:
        # Create a crosstab
        dept_status = pd.crosstab(tasks_df['department'], tasks_df['status'])
        fig = px.bar(
            dept_status,
            barmode='stack',
            labels={'value': 'Number of Tasks', 'department': 'Department'}
        )
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Department and/or status information not available in the current dataset.")
    
    # Add export functionality with analysis data
    st.divider()
    st.subheader("📥 Export Analysis Data")
    with st.expander("Export Analysis Data", expanded=False):
        st.write("Export task data with analysis metrics.")
        export_functionality(tasks_df, include_analysis=True)

def render_models(tasks_df=None, category_model=None, priority_model=None):
    """Render the models view with model information and training options."""
    st.title("⚙️ Models")
    
    st.write("""
    This section allows you to view information about the ML models used in the system,
    train new models, and test their performance on sample tasks.
    """)
    
    # Model information
    st.subheader("Current Models")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Category Classification Model:**")
        if category_model:
            st.success("✅ Model loaded")
            if hasattr(category_model, 'named_steps'):
                st.write(f"- Vectorizer: {type(category_model.named_steps.get('tfidf')).__name__}")
                st.write(f"- Classifier: {type(category_model.named_steps.get('classifier')).__name__}")
                
                # Show vectorizer parameters
                with st.expander("Vectorizer Parameters"):
                    tfidf_params = category_model.named_steps.get('tfidf').get_params()
                    # Display key parameters
                    st.write(f"- Max Features: {tfidf_params.get('max_features')}")
                    st.write(f"- N-gram Range: {tfidf_params.get('ngram_range')}")
                    st.write(f"- Stop Words: {'Yes' if tfidf_params.get('stop_words') else 'No'}")
                
                # Show classifier parameters
                with st.expander("Classifier Parameters"):
                    clf_params = category_model.named_steps.get('classifier').get_params()
                    # Display key parameters
                    st.write(f"- Number of Estimators: {clf_params.get('n_estimators')}")
                    st.write(f"- Max Depth: {clf_params.get('max_depth')}")
                    st.write(f"- Min Samples Split: {clf_params.get('min_samples_split')}")
        else:
            st.error("❌ Model not loaded")
            
    with col2:
        st.write("**Priority Prediction Model:**")
        if priority_model:
            st.success("✅ Model loaded")
            if hasattr(priority_model, 'named_steps'):
                st.write(f"- Vectorizer: {type(priority_model.named_steps.get('tfidf')).__name__}")
                st.write(f"- Classifier: {type(priority_model.named_steps.get('classifier')).__name__}")
                
                # Show vectorizer parameters
                with st.expander("Vectorizer Parameters"):
                    tfidf_params = priority_model.named_steps.get('tfidf').get_params()
                    # Display key parameters
                    st.write(f"- Max Features: {tfidf_params.get('max_features')}")
                    st.write(f"- N-gram Range: {tfidf_params.get('ngram_range')}")
                    st.write(f"- Stop Words: {'Yes' if tfidf_params.get('stop_words') else 'No'}")
                
                # Show classifier parameters
                with st.expander("Classifier Parameters"):
                    clf_params = priority_model.named_steps.get('classifier').get_params()
                    # Display key parameters
                    st.write(f"- Number of Estimators: {clf_params.get('n_estimators')}")
                    st.write(f"- Max Depth: {clf_params.get('max_depth')}")
                    st.write(f"- Min Samples Split: {clf_params.get('min_samples_split')}")
        else:
            st.error("❌ Model not loaded")    # Train new models
    st.subheader("Train New Models")
    
    with st.expander("About Hyperparameter Tuning"):
        st.write("""
        ### Hyperparameter Tuning with GridSearchCV
        
        When you click the "Train Models" button, the application will perform an advanced model training process 
        that automatically finds the best combination of parameters for both the text vectorizer and the classifier.
        
        **What parameters are optimized:**
        
        For the text vectorizer (TF-IDF):
        - `max_features`: Controls how many terms to include in the vocabulary
        - `ngram_range`: Already set to (1,2) to capture both single words and word pairs
        
        For the RandomForest classifier:
        - `n_estimators`: The number of trees in the forest
        - `max_depth`: The maximum depth of each tree
        
        **Training process:**
        1. Multiple combinations of parameters are tested
        2. Each combination is evaluated using 3-fold cross-validation
        3. The best performing model is selected automatically
        4. Performance metrics are calculated and displayed
        
        This automated tuning typically takes more time than regular training but produces better models.
        """)
    
    time_estimate = st.checkbox("Show estimated training time", value=False)
    if time_estimate:
        st.info("Estimated training time with hyperparameter tuning: ~3-5 minutes depending on your computer's performance.")
    
    if st.button("Generate Training Data & Train Models with Hyperparameter Tuning"):
        if tasks_df is None or tasks_df.empty or len(tasks_df) < 500:
            st.info("Generating synthetic training data...")
            train_df = generate_synthetic_tasks(n_tasks=2000)
            st.write(f"Generated {len(train_df)} synthetic tasks for training")
        else:
            train_df = tasks_df
            st.write(f"Using {len(train_df)} existing tasks for training")
        
        # Train the models with hyperparameter tuning
        start_time = time.time()
        new_category_model, new_priority_model = train_models(train_df)
        training_time = time.time() - start_time
        
        # Update the session state models
        st.session_state.category_model = new_category_model
        st.session_state.priority_model = new_priority_model
        
        st.success(f"Models trained with hyperparameter tuning and updated successfully in {training_time:.1f} seconds!")
        
        # Display a reminder about what happened
        st.info("""
        The models have been trained with GridSearchCV hyperparameter tuning. 
        The best parameters were automatically selected to maximize predictive accuracy.
        """)
      # Test models with sample tasks
    st.subheader("Test Models")
    
    with st.expander("Tips for Testing", expanded=True):
        st.write("""
        Enter a task description to see how the models classify it. Try different phrasings 
        to see how word choice affects predictions. Some examples to try:
        
        - "Fix the login bug that causes users to be logged out randomly"
        - "Create a new dashboard for sales analytics"
        - "Update API documentation for the payment endpoint"
        - "Add dark mode theme to the user interface"
        - "Investigate performance issues in the database queries"
        """)
    
    sample_task = st.text_area(
        "Enter a task description to test classification and priority prediction:",
        "Fix the login page bug that's causing authentication failures"
    )
    
    task_title = st.text_input("Optional Task Title:", "Login Authentication Bug")
    
    if st.button("Predict"):
        if category_model and priority_model and sample_task:
            with st.spinner("Analyzing task text..."):
                # Combine title and description for better prediction
                combined_text = f"{task_title} {sample_task}" if task_title else sample_task
                
                # Get predictions
                category = predict_task_class(combined_text, category_model)
                priority = predict_task_priority(combined_text, priority_model)
                
                # Show results in a nicely formatted box
                st.markdown("### Prediction Results")
                result_container = st.container()
                with result_container:
                    st.markdown(f"""
                    <div style="padding: 20px; border-radius: 5px; background-color: #f0f2f6;">
                        <h4>Task Analysis</h4>
                        <p><strong>Task:</strong> {task_title if task_title else 'Untitled'}</p>
                        <p><strong>Category:</strong> <span style="color: blue;">{category}</span></p>
                        <p><strong>Priority:</strong> <span style="color: {'red' if priority == 'high' else 'orange' if priority == 'medium' else 'green'}">{priority}</span></p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Confidence scores for category prediction
                if hasattr(category_model, 'predict_proba'):
                    st.markdown("### Confidence Analysis")
                    
                    # Category confidence
                    probs_cat = category_model.predict_proba([combined_text])[0]
                    categories = category_model.classes_
                    probs_cat_dict = {cat: prob for cat, prob in zip(categories, probs_cat)}
                    
                    # Sort by probability for better visualization
                    sorted_categories = sorted(probs_cat_dict.items(), key=lambda x: x[1], reverse=True)
                    sorted_cat_names = [item[0] for item in sorted_categories]
                    sorted_cat_values = [item[1] for item in sorted_categories]
                    
                    fig_cat = px.bar(
                        x=sorted_cat_names,
                        y=sorted_cat_values,
                        labels={'x': 'Category', 'y': 'Confidence'},
                        title="Category Prediction Confidence",
                        color=sorted_cat_values,
                        color_continuous_scale='Blues',
                        range_y=[0, 1]
                    )
                    fig_cat.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_cat)
                
                # Priority confidence
                if hasattr(priority_model, 'predict_proba'):
                    probs_pri = priority_model.predict_proba([combined_text])[0]
                    priorities = priority_model.classes_
                    probs_pri_dict = {pri: prob for pri, prob in zip(priorities, probs_pri)}
                    
                    # Create color map for priorities
                    color_map = {
                        'high': 'red',
                        'medium': 'orange',
                        'low': 'green'
                    }
                    colors = [color_map.get(p, 'gray') for p in probs_pri_dict.keys()]
                    
                    fig_pri = px.bar(
                        x=list(probs_pri_dict.keys()),
                        y=list(probs_pri_dict.values()),
                        labels={'x': 'Priority', 'y': 'Confidence'},
                        title="Priority Prediction Confidence",
                        color=list(probs_pri_dict.keys()),
                        color_discrete_map=color_map,
                        range_y=[0, 1]
                    )
                    st.plotly_chart(fig_pri)
                    
                # Feature importance explanation
                st.subheader("Key Words in Prediction")
                st.write("Words and phrases that influenced this prediction:")
                
                # Extract important words based on TF-IDF
                if hasattr(category_model, 'named_steps') and 'tfidf' in category_model.named_steps:
                    vectorizer = category_model.named_steps['tfidf']
                    
                    # Get feature names if possible
                    feature_names = None
                    if hasattr(vectorizer, 'get_feature_names_out'):
                        feature_names = vectorizer.get_feature_names_out()
                    elif hasattr(vectorizer, 'get_feature_names'):
                        feature_names = vectorizer.get_feature_names()
                    
                    if feature_names is not None:
                        # Transform the test text
                        X_test_vec = vectorizer.transform([combined_text])
                        feature_array = np.array(feature_names)
                        
                        # Get non-zero features (words that appear in this text)
                        nonzero_indices = X_test_vec.nonzero()[1]
                        present_features = feature_array[nonzero_indices]
                        
                        # Show top words
                        top_words = list(present_features)[:10]  # Limit to top 10
                        if top_words:
                            word_html = ""
                            for word in top_words:
                                word_html += f'<span style="margin-right: 10px; padding: 5px; background-color: #e1e5eb; border-radius: 3px;">{word}</span>'
                            st.markdown(f"<div style='line-height: 2.5;'>{word_html}</div>", unsafe_allow_html=True)
        else:
            st.error("Models not loaded or task description is empty!")

# ---------------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------------

def main():
    """Main application function."""
    # Initialize session state for persistent data
    if 'tasks' not in st.session_state:
        # Define the expected columns for the tasks DataFrame
        expected_columns = [
            'task_id', 'title', 'description', 'category', 'priority',
            'created_date', 'due_date', 'estimated_hours', 'assignee', 'status', 'department'
        ]
        
        # Load or generate sample data
        if os.path.exists('data/training_tasks.csv'):
            try:
                # Load with error handling
                st.session_state.tasks = pd.read_csv('data/training_tasks.csv')
                
                # Check for missing required columns and add them if needed
                for col in expected_columns:
                    if col not in st.session_state.tasks.columns:
                        logger.warning(f"Column '{col}' missing from tasks data. Adding empty column.")
                        if col == 'task_id':
                            # Generate sequential IDs
                            st.session_state.tasks[col] = range(1, len(st.session_state.tasks) + 1)
                        elif col == 'estimated_hours':
                            st.session_state.tasks[col] = 4  # Default hours estimate
                        elif col == 'created_date':
                            st.session_state.tasks[col] = datetime.now().strftime('%Y-%m-%d')  # Today's date
                        elif col == 'due_date':
                            st.session_state.tasks[col] = (datetime.now() + timedelta(days=7)).strftime('%Y-%m-%d')  # One week from now
                        elif col == 'status':
                            st.session_state.tasks[col] = 'todo'  # Default status
                        elif col == 'priority':
                            st.session_state.tasks[col] = 'medium'  # Default priority
                        elif col == 'assignee':
                            st.session_state.tasks[col] = None  # Unassigned
                        elif col == 'department':
                            st.session_state.tasks[col] = 'Engineering'  # Default department
                        else:
                            st.session_state.tasks[col] = None  # None placeholder
                
                # Use a subset for the app
                if len(st.session_state.tasks) > 100:
                    st.session_state.tasks = st.session_state.tasks.sample(100, random_state=42)
                    
                # Ensure task_id is unique and sorted
                if 'task_id' in st.session_state.tasks.columns:
                    # If any duplicates, regenerate task_ids
                    if st.session_state.tasks['task_id'].duplicated().any():
                        st.session_state.tasks['task_id'] = range(1, len(st.session_state.tasks) + 1)
                        
            except Exception as e:
                logger.error(f"Error loading tasks data: {str(e)}")
                st.session_state.tasks = generate_synthetic_tasks(n_tasks=50)
        else:
            st.session_state.tasks = generate_synthetic_tasks(n_tasks=50)
    
    # Load ML models
    if 'category_model' not in st.session_state or 'priority_model' not in st.session_state:
        try:
            category_model, priority_model = load_models(create_if_missing=True)
            st.session_state.category_model = category_model
            st.session_state.priority_model = priority_model
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            st.session_state.category_model = None
            st.session_state.priority_model = None
    
    # Render sidebar and get selected page
    selected_page = render_sidebar()
      # Render the selected page
    if selected_page == "Dashboard":
        render_dashboard(st.session_state.tasks)
    elif selected_page == "Tasks":
        render_tasks(
            st.session_state.tasks,
            st.session_state.category_model,
            st.session_state.priority_model
        )
    elif selected_page == "Analysis":
        render_analysis(st.session_state.tasks)
    elif selected_page == "Models":
        render_models(
            st.session_state.tasks,
            st.session_state.category_model,
            st.session_state.priority_model
        )
    elif selected_page == "Final Report":
        generate_final_report(
            st.session_state.tasks, 
            st.session_state.category_model, 
            st.session_state.priority_model
        )

if __name__ == "__main__":
    main()
