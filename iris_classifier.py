"""
Iris Classifier Utility Functions

This module provides utility functions for loading and preprocessing the Iris dataset,
evaluating classifier models, and displaying performance reports.
Uses scikit-learn's native frame structures and type hints for robustness.
"""

import os
from typing import Tuple, Dict, Any
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Global constants for standardized column names
FEATURE_COLS = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
TARGET_COL = 'species'

def load_data(csv_path: str = "dataset/iris.csv") -> pd.DataFrame:
    """
    Loads the Iris dataset. If the CSV file already exists locally, loads it directly.
    Otherwise, loads from scikit-learn using as_frame=True, cleans the column headers,
    maps targets to names, saves the CSV file, and returns the DataFrame.
    """
    if os.path.exists(csv_path):
        print(f"Loading dataset from local CSV: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        print("Fetching dataset from scikit-learn using as_frame=True...")
        # load_iris with as_frame=True returns a Bunch object containing pandas DataFrame
        iris_bunch = load_iris(as_frame=True)
        df = iris_bunch.frame
        
        # Rename default features from 'sepal length (cm)' to 'sepal_length', etc.
        # The target column is renamed from 'target' to 'species'
        original_cols = list(iris_bunch.feature_names) + ['target']
        new_cols = FEATURE_COLS + ['target']
        df = df[original_cols] # Ensure column order
        df.columns = new_cols
        
        # Map class indexes (0, 1, 2) to string labels (setosa, versicolor, virginica)
        species_map = {i: str(name) for i, name in enumerate(iris_bunch.target_names)}
        df[TARGET_COL] = df['target'].map(species_map)
        df = df.drop(columns=['target'])
        
        # Ensure parent directory exists and save local copy
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"Dataset cached and saved to: {csv_path}")
        
    return df

def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Splits the dataframe into features (X) and target label (y).
    """
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculates classification metrics using weighted averages for multiclass compatibility.
    """
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average='weighted')),
        'recall': float(recall_score(y_true, y_pred, average='weighted')),
        'f1_score': float(f1_score(y_true, y_pred, average='weighted'))
    }

def display_metrics(model_name: str, metrics: Dict[str, float], conf_matrix: np.ndarray, class_report: str) -> None:
    """
    Prints model evaluation metrics in a clean, professional command-line table format.
    """
    border = "=" * 65
    print(border)
    print(f" PERFORMANCE REPORT: {model_name} ".center(65, "="))
    print(border)
    print(f"Accuracy:  {metrics['accuracy']:.4%}")
    print(f"Precision: {metrics['precision']:.4%} (Weighted)")
    print(f"Recall:    {metrics['recall']:.4%} (Weighted)")
    print(f"F1-Score:  {metrics['f1_score']:.4%} (Weighted)")
    print("\nConfusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report Summary:")
    print(class_report.strip())
    print(border)
    print()
