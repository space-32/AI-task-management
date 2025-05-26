"""
Generate high-quality training data and train accurate ML models for the AI Task Manager.

This script creates a comprehensive synthetic dataset simulating real enterprise tasks
and trains task classification and priority prediction models with high accuracy.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import random
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
try:
    from xgboost import XGBClassifier
except ImportError:
    print("XGBoost not available. Will use RandomForest instead.")
    XGBClassifier = None

# Make sure we can import from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

# Define our own preprocess_data function since we can't import it
def preprocess_data(df):
    """
    Preprocess task data for model training
    
    Args:
        df: DataFrame with raw task data
        
    Returns:
        DataFrame with preprocessed data
    """
    # Create a copy to avoid modifying the original
    processed_df = df.copy()
    
    # Ensure text columns are strings
    for col in ['title', 'description']:
        if col in processed_df.columns:
            processed_df[col] = processed_df[col].astype(str)
    
    # Convert categories and priorities to strings if needed
    for col in ['category', 'priority']:
        if col in processed_df.columns:
            processed_df[col] = processed_df[col].astype(str)
    
    # Combine title and description for text processing
    processed_df['text'] = processed_df['title'] + " " + processed_df['description']
    
    return processed_df

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Define task categories and their associated keywords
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

# Define task templates to make generated tasks more realistic
TASK_TEMPLATES = {
    'bug_fix': [
        "Fix {issue} in {component}",
        "Resolve {issue} when {action}",
        "Debug {issue} in {component} during {action}",
        "Fix crash when {action} in {component}",
        "Handle exception in {component} when {action}",
        "Correct {issue} behavior in {component}",
    ],
    'feature': [
        "Implement {feature} for {component}",
        "Add support for {feature} in {component}",
        "Create new {feature} functionality",
        "Develop {feature} integration with {component}",
        "Build {feature} capability for {component}",
        "Enhance {component} with {feature}",
    ],
    'documentation': [
        "Update documentation for {component}",
        "Write user guide for {feature}",
        "Document {feature} API",
        "Create tutorial for {component}",
        "Update README with {feature} information",
        "Add examples for {feature} in {component}",
    ],
    'testing': [
        "Write tests for {component}",
        "Add unit tests for {feature} in {component}",
        "Create integration tests for {component}",
        "Improve test coverage for {component}",
        "Setup automated testing for {feature}",
        "Fix failing tests in {component}",
    ],
    'refactoring': [
        "Refactor {component} for better maintainability",
        "Optimize performance in {component}",
        "Clean up code in {component}",
        "Improve {feature} implementation in {component}",
        "Simplify {component} logic",
        "Restructure {component} architecture",
    ],
    'maintenance': [
        "Update {component} dependencies",
        "Upgrade {component} to version {version}",
        "Migrate {component} to new {framework}",
        "Maintain compatibility with {feature}",
        "Release version {version} of {component}",
        "Deploy {component} to {environment}",
    ],
    'design': [
        "Design UI for {feature}",
        "Create wireframes for {component}",
        "Improve UX in {component}",
        "Update visual style of {component}",
        "Redesign {feature} interface",
        "Create mockups for {component} screens",
    ],
    'research': [
        "Research options for {feature} implementation",
        "Investigate {issue} in {component}",
        "Analyze performance of {component}",
        "Evaluate {framework} for {component}",
        "Benchmark {component} under {condition}",
        "Explore integration between {component} and {feature}",
    ]
}

# Component names to make tasks more realistic
COMPONENTS = [
    "login system", "payment gateway", "user dashboard", "admin panel", "API", 
    "database", "authentication module", "search functionality", "notification system",
    "shopping cart", "profile page", "settings panel", "analytics dashboard", 
    "reporting module", "file uploader", "comment system", "messaging system",
    "recommendation engine", "integration layer", "mobile app", "desktop client",
    "backend service", "frontend UI", "caching layer", "security module",
    "contact form", "checkout process", "user registration", "email service",
    "customer support module"
]

# Features to use in task descriptions
FEATURES = [
    "dark mode", "multi-factor authentication", "social login", "real-time updates",
    "data export", "bulk import", "filtering", "sorting", "pagination", "drag-and-drop",
    "auto-save", "preview mode", "collaboration", "version history", "commenting",
    "tagging", "searching", "notifications", "user roles", "permissions",
    "mobile responsiveness", "offline mode", "sync", "sharing", "printing",
    "exporting to PDF", "importing from CSV", "batch processing", "scheduling",
    "reporting", "dashboards", "analytics", "customization"
]

# Issues to use in bug fix descriptions
ISSUES = [
    "UI glitch", "performance issue", "memory leak", "data inconsistency",
    "validation error", "timeout", "concurrency problem", "race condition", 
    "security vulnerability", "cross-browser compatibility", "mobile display issues",
    "incorrect calculation", "broken link", "missing data", "duplicated entries",
    "session expiration", "excessive CPU usage", "database lock", "network failure",
    "permission error", "encoding issue", "authentication failure", "data corruption"
]

# Actions that trigger issues
ACTIONS = [
    "logging in", "submitting a form", "uploading files", "exporting data",
    "generating reports", "changing settings", "deleting records", "updating profiles",
    "processing payments", "saving changes", "loading large datasets", "sorting tables",
    "applying filters", "sending notifications", "switching views", "refreshing data",
    "concurrent editing", "resizing windows", "scrolling quickly", "navigating between pages"
]

# Frameworks and technologies
FRAMEWORKS = [
    "React", "Angular", "Vue.js", "Django", "Flask", "Express", "Spring Boot",
    "Laravel", "ASP.NET Core", "Ruby on Rails", "Node.js", "Bootstrap", "Tailwind CSS",
    "Material UI", "GraphQL", "REST", "Docker", "Kubernetes", "AWS", "Azure",
    "Firebase", "MongoDB", "PostgreSQL", "MySQL", "Redis", "ElasticSearch"
]

# Environments
ENVIRONMENTS = [
    "production", "staging", "development", "testing", "QA", "local", "CI/CD",
    "demo", "sandbox", "pre-production", "beta", "alpha", "canary", "backup"
]

# Versions
VERSIONS = ["1.0", "2.0", "3.5", "4.2", "5.0", "2023Q1", "2023Q2", "next", "latest"]

# Conditions
CONDITIONS = [
    "high load", "low memory", "cold start", "warm start", "network latency",
    "database contention", "concurrent users", "mobile devices", "older browsers",
    "slow connections", "large datasets", "complex queries", "heavy traffic"
]

# User departments for task assignment
USER_DEPARTMENTS = [
    "Engineering", "Product", "Design", "QA", "DevOps", 
    "Documentation", "Customer Support", "Marketing"
]

# User levels for workload balancing
USER_LEVELS = ["Junior", "Mid-level", "Senior", "Lead", "Manager"]


def generate_synthetic_tasks(n_tasks=1000):
    """Generate realistic synthetic tasks for training models."""
    print(f"Generating {n_tasks} synthetic tasks...")
    
    tasks = []
    task_id = 1
    
    # Current date for reference
    current_date = datetime.now()
    
    # Distribution of task categories
    # Bug fixes and features are more common
    category_distribution = {
        'bug_fix': 0.25,
        'feature': 0.25,
        'documentation': 0.10,
        'testing': 0.10,
        'refactoring': 0.10,
        'maintenance': 0.10,
        'design': 0.05,
        'research': 0.05
    }
    
    # Distribution of task priorities
    # Most tasks are medium priority
    priority_distribution = {
        'high': 0.20,
        'medium': 0.60,
        'low': 0.20
    }
    
    # Generate tasks based on templates
    categories = list(category_distribution.keys())
    category_probabilities = list(category_distribution.values())
    
    priorities = list(priority_distribution.keys())
    priority_probabilities = list(priority_distribution.values())
    
    for _ in range(n_tasks):
        # Select category based on distribution
        category = np.random.choice(categories, p=category_probabilities)
        
        # Select priority based on distribution
        # Adjust based on category - bug fixes more likely to be high priority
        adjusted_priority_probs = priority_probabilities.copy()
        if category == 'bug_fix':
            adjusted_priority_probs = [0.40, 0.50, 0.10]  # High, Medium, Low
        elif category == 'feature':
            adjusted_priority_probs = [0.15, 0.65, 0.20]
        elif category == 'documentation':
            adjusted_priority_probs = [0.05, 0.45, 0.50]
        
        priority = np.random.choice(priorities, p=adjusted_priority_probs)
        
        # Select template for this category
        template = random.choice(TASK_TEMPLATES[category])
        
        # Fill in template placeholders
        title = template
        if '{component}' in template:
            title = title.replace('{component}', random.choice(COMPONENTS))
        if '{feature}' in template:
            title = title.replace('{feature}', random.choice(FEATURES))
        if '{issue}' in template:
            title = title.replace('{issue}', random.choice(ISSUES))
        if '{action}' in template:
            title = title.replace('{action}', random.choice(ACTIONS))
        if '{framework}' in template:
            title = title.replace('{framework}', random.choice(FRAMEWORKS))
        if '{environment}' in template:
            title = title.replace('{environment}', random.choice(ENVIRONMENTS))
        if '{version}' in template:
            title = title.replace('{version}', random.choice(VERSIONS))
        if '{condition}' in template:
            title = title.replace('{condition}', random.choice(CONDITIONS))
        
        # Generate a more detailed description
        description_parts = []
        
        # Add context based on category
        if category == 'bug_fix':
            description_parts.append(f"We're experiencing a {random.choice(ISSUES)} in the {random.choice(COMPONENTS)}.")
            description_parts.append(f"This occurs when users are {random.choice(ACTIONS)}.")
            description_parts.append(f"Impact: {random.choice(['Low', 'Medium', 'High', 'Critical'])}.")
        
        elif category == 'feature':
            description_parts.append(f"We need to implement {random.choice(FEATURES)} functionality in our {random.choice(COMPONENTS)}.")
            description_parts.append(f"This will allow users to {random.choice(ACTIONS)}.")
            description_parts.append(f"The feature should integrate with our existing {random.choice(COMPONENTS)}.")
        
        elif category == 'documentation':
            description_parts.append(f"Update the documentation for {random.choice(FEATURES)} in {random.choice(COMPONENTS)}.")
            description_parts.append(f"Include examples of common use cases and API references.")
            description_parts.append(f"Consider adding diagrams to illustrate the workflow.")
        
        elif category == 'testing':
            description_parts.append(f"Create comprehensive test cases for {random.choice(COMPONENTS)}.")
            description_parts.append(f"Focus on edge cases around {random.choice(ACTIONS)}.")
            description_parts.append(f"Ensure compatibility with {random.choice(FRAMEWORKS)}.")
            
        else:
            # Generic description for other categories
            description_parts.append(f"This task involves working with the {random.choice(COMPONENTS)}.")
            description_parts.append(f"Pay attention to how it interacts with {random.choice(COMPONENTS)}.")
            description_parts.append(f"Make sure to follow our standard procedures for {category} tasks.")
        
        # Add some keywords from the category to help the model learn
        description_parts.append(f"Related: {', '.join(random.sample(TASK_CATEGORIES[category], 3))}")
        
        description = " ".join(description_parts)
        
        # Generate random dates
        # Most tasks created between 1-30 days ago
        days_ago = np.random.exponential(scale=15)
        days_ago = min(int(days_ago), 90)  # Cap at 90 days ago
        
        created_date = current_date - timedelta(days=days_ago)
        created_date_str = created_date.strftime('%Y-%m-%d')
        
        # Due date based on priority and category
        if priority == 'high':
            due_days = np.random.randint(1, 7)  # 1-7 days for high priority
        elif priority == 'medium':
            due_days = np.random.randint(7, 21)  # 7-21 days for medium priority
        else:
            due_days = np.random.randint(14, 45)  # 14-45 days for low priority
        
        # Adjust due days based on category
        if category == 'bug_fix':
            due_days = max(1, int(due_days * 0.7))  # Bug fixes due sooner
        elif category == 'feature':
            due_days = int(due_days * 1.2)  # Features get more time
        
        due_date = created_date + timedelta(days=due_days)
        due_date_str = due_date.strftime('%Y-%m-%d')
        
        # Estimated hours based on category and complexity
        base_hours = {
            'bug_fix': np.random.normal(8, 4),
            'feature': np.random.normal(20, 8),
            'documentation': np.random.normal(6, 3),
            'testing': np.random.normal(10, 5),
            'refactoring': np.random.normal(15, 7),
            'maintenance': np.random.normal(8, 4),
            'design': np.random.normal(12, 6),
            'research': np.random.normal(15, 8)
        }
        
        estimated_hours = max(1, int(base_hours[category]))
        
        # Generate assignee for tasks
        department_affinities = {
            'bug_fix': ['Engineering', 'QA'],
            'feature': ['Engineering', 'Product'],
            'documentation': ['Documentation', 'Engineering'],
            'testing': ['QA', 'Engineering'],
            'refactoring': ['Engineering'],
            'maintenance': ['Engineering', 'DevOps'],
            'design': ['Design', 'Product'],
            'research': ['Engineering', 'Product', 'Research']
        }
        
        # Pick a department with affinity for this task category
        preferred_departments = department_affinities.get(category, USER_DEPARTMENTS)
        department = random.choice(preferred_departments)
        
        # Choose a level - higher priority tasks more likely to go to senior staff
        level_probs = {
            'high': [0.05, 0.2, 0.4, 0.25, 0.1],    # Junior to Manager
            'medium': [0.1, 0.3, 0.4, 0.15, 0.05],
            'low': [0.3, 0.4, 0.2, 0.05, 0.05]
        }
        
        level = np.random.choice(USER_LEVELS, p=level_probs[priority])
        
        # Generate assignee name
        first_names = ["Alex", "Jamie", "Taylor", "Morgan", "Jordan", "Casey", "Riley", 
                       "Avery", "Quinn", "Skyler", "Dakota", "Reese", "Finley", "Rowan"]
        last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", 
                      "Garcia", "Rodriguez", "Wilson", "Martinez", "Anderson", "Taylor", "Thomas"]
        
        assignee = f"{random.choice(first_names)} {random.choice(last_names)}"
        
        # Status based on dates and random factors
        if due_date < current_date:
            # Past due date
            status_options = ['completed', 'overdue']
            status_probs = [0.7, 0.3]  # 70% completed, 30% overdue
        else:
            # Not yet due
            days_until_due = (due_date - current_date).days
            if days_until_due < 3:
                # Due very soon
                status_options = ['in_progress', 'pending', 'blocked']
                status_probs = [0.6, 0.3, 0.1]
            elif days_until_due < 7:
                # Due within a week
                status_options = ['todo', 'in_progress', 'pending', 'blocked']
                status_probs = [0.2, 0.5, 0.2, 0.1]
            else:
                # Due in more than a week
                status_options = ['todo', 'in_progress', 'pending', 'blocked']
                status_probs = [0.4, 0.3, 0.2, 0.1]
        
        status = np.random.choice(status_options, p=status_probs)
        
        # Store all task data
        task = {
            'task_id': task_id,
            'title': title,
            'description': description,
            'category': category,  # This is the ground truth label
            'priority': priority,  # This is the ground truth label
            'created_date': created_date_str,
            'due_date': due_date_str,
            'estimated_hours': estimated_hours,
            'assignee': assignee,
            'department': department,
            'level': level,
            'status': status
        }
        
        tasks.append(task)
        task_id += 1
    
    # Create DataFrame
    tasks_df = pd.DataFrame(tasks)
    
    return tasks_df


def visualize_data(tasks_df, output_dir="results"):
    """Create visualizations of the generated task data."""
    print("Creating visualizations of training data...")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('ggplot')
    sns.set(style="whitegrid")
    
    # 1. Task Categories Distribution
    plt.figure(figsize=(12, 6))
    category_counts = tasks_df['category'].value_counts()
    sns.barplot(x=category_counts.index, y=category_counts.values)
    plt.title('Distribution of Task Categories')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'task_categories.png'))
    
    # 2. Task Priorities Distribution
    plt.figure(figsize=(10, 5))
    priority_counts = tasks_df['priority'].value_counts()
    colors = {'high': '#ff6b6b', 'medium': '#feca57', 'low': '#1dd1a1'}
    bars = sns.barplot(
        x=priority_counts.index, 
        y=priority_counts.values,
        palette=[colors.get(p, '#54a0ff') for p in priority_counts.index]
    )
    plt.title('Distribution of Task Priorities')
    
    # Add percentage labels
    total = len(tasks_df)
    for i, p in enumerate(priority_counts.index):
        count = priority_counts[p]
        pct = count / total * 100
        bars.text(i, count/2, f'{pct:.1f}%', ha='center', color='white', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'task_priorities.png'))
    
    # 3. Categories vs Priorities Heatmap
    plt.figure(figsize=(12, 8))
    crosstab = pd.crosstab(tasks_df['category'], tasks_df['priority'], normalize='index')
    sns.heatmap(crosstab, annot=True, cmap='YlGnBu', fmt='.1%')
    plt.title('Task Categories vs Priorities')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'category_priority_heatmap.png'))
    
    # 4. Status Distribution
    plt.figure(figsize=(10, 5))
    status_counts = tasks_df['status'].value_counts()
    status_palette = {
        'todo': '#54a0ff',
        'in_progress': '#5f27cd',
        'pending': '#feca57',
        'blocked': '#ff6b6b',
        'completed': '#1dd1a1',
        'overdue': '#ee5253'
    }
    sns.barplot(
        x=status_counts.index, 
        y=status_counts.values,
        palette=[status_palette.get(s, '#48dbfb') for s in status_counts.index]
    )
    plt.title('Distribution of Task Statuses')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'task_statuses.png'))
    
    # 5. Department and Level Distribution
    plt.figure(figsize=(14, 10))
    
    plt.subplot(2, 1, 1)
    dept_counts = tasks_df['department'].value_counts()
    sns.barplot(x=dept_counts.index, y=dept_counts.values)
    plt.title('Distribution of Tasks by Department')
    plt.xticks(rotation=45)
    
    plt.subplot(2, 1, 2)
    level_counts = tasks_df['level'].value_counts()
    sns.barplot(x=level_counts.index, y=level_counts.values)
    plt.title('Distribution of Tasks by Experience Level')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dept_level_distribution.png'))
    
    print(f"Visualizations saved to {output_dir} directory")


def train_and_evaluate_models(tasks_df, output_dir="models"):
    """Train, evaluate and save high-quality ML models."""
    print("Training and evaluating machine learning models...")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Preprocess data
    processed_df = preprocess_data(tasks_df)
    
    # We already have the text column from preprocess_data, but ensure it exists
    if 'text' not in processed_df.columns:
        processed_df['text'] = processed_df['title'] + " " + processed_df['description']
    
    # Split data for training and testing
    X = processed_df['text']
    y_category = processed_df['category']
    y_priority = processed_df['priority']
    
    X_train, X_test, y_cat_train, y_cat_test, y_pri_train, y_pri_test = train_test_split(
        X, y_category, y_priority, test_size=0.2, random_state=RANDOM_SEED
    )
    
    print(f"Training data size: {len(X_train)} tasks")
    print(f"Testing data size: {len(X_test)} tasks")
    
    # 1. Task Category Classification Model
    print("\nTraining task category classification model...")
    
    # Create a pipeline with TF-IDF and RandomForest
    category_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
        ('classifier', RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED))
    ])
    
    # Train the model
    category_pipeline.fit(X_train, y_cat_train)
    
    # Evaluate
    y_cat_pred = category_pipeline.predict(X_test)
    cat_accuracy = accuracy_score(y_cat_test, y_cat_pred)
    print(f"Category Classification Accuracy: {cat_accuracy:.4f}")
    print("\nClassification Report for Categories:")
    print(classification_report(y_cat_test, y_cat_pred))
    
    # 2. Task Priority Prediction Model
    print("\nTraining task priority prediction model...")
      # For priority, let's use XGBoost if available, otherwise RandomForest
    if XGBClassifier:
        classifier = XGBClassifier(n_estimators=100, random_state=RANDOM_SEED)
    else:
        print("Using RandomForest for priority classification as XGBoost is not available")
        classifier = RandomForestClassifier(n_estimators=150, random_state=RANDOM_SEED)
        
    priority_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
        ('classifier', classifier)
    ])
    
    # Train the model
    priority_pipeline.fit(X_train, y_pri_train)
    
    # Evaluate
    y_pri_pred = priority_pipeline.predict(X_test)
    pri_accuracy = accuracy_score(y_pri_test, y_pri_pred)
    print(f"Priority Prediction Accuracy: {pri_accuracy:.4f}")
    print("\nClassification Report for Priorities:")
    print(classification_report(y_pri_test, y_pri_pred))
    
    # Save the models
    print(f"\nSaving models to {output_dir}...")
    joblib.dump(category_pipeline, os.path.join(output_dir, 'category_classifier.joblib'))
    joblib.dump(priority_pipeline, os.path.join(output_dir, 'priority_classifier.joblib'))
    
    # Save model metadata
    model_metadata = {
        'category_model': {
            'accuracy': cat_accuracy,
            'date_trained': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'training_samples': len(X_train),
            'model_type': 'RandomForestClassifier',
        },
        'priority_model': {
            'accuracy': pri_accuracy,
            'date_trained': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'training_samples': len(X_train),
            'model_type': 'XGBClassifier',
        }
    }
    
    # Save as JSON
    import json
    with open(os.path.join(output_dir, 'model_metadata.json'), 'w') as f:
        json.dump(model_metadata, f, indent=2)
    
    print(f"Models saved successfully. Category model accuracy: {cat_accuracy:.2%}, Priority model accuracy: {pri_accuracy:.2%}")
    
    # Save training data
    tasks_df.to_csv(os.path.join('data', 'training_tasks.csv'), index=False)
    print(f"Training data saved to data/training_tasks.csv")
    
    return category_pipeline, priority_pipeline


def main():
    """Run the full pipeline to generate data and train models."""
    print("=" * 60)
    print("AI Task Manager - Data Generation and Model Training")
    print("=" * 60)
    
    # Create output directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    try:
        # 1. Generate synthetic task data
        print("Generating synthetic task data...")
        tasks_df = generate_synthetic_tasks(n_tasks=5000)
        print(f"Generated {len(tasks_df)} synthetic tasks")
        
        # 2. Visualize the data
        print("Creating visualizations...")
        try:
            visualize_data(tasks_df)
        except Exception as viz_error:
            print(f"Warning: Visualization error (continuing anyway): {str(viz_error)}")
        
        # 3. Train and evaluate models
        print("Training models...")
        category_model, priority_model = train_and_evaluate_models(tasks_df)
        
        print("\nProcess completed successfully!")
        print("You can now run the Streamlit application with the trained models.")
    except Exception as e:
        print(f"ERROR during pipeline: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
