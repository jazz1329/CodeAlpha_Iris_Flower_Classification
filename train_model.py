"""
Training Script for Iris Flower Classification (Production Grade)

This script:
1. Loads the Iris dataset using scikit-learn's native frame structures.
2. Generates high-quality EDA charts and plots.
3. Preprocesses data and divides it into training (80%) and test (20%) sets.
4. Scales features with StandardScaler (fit only on train set to avoid leakage).
5. Tunes Logistic Regression, Decision Tree, and Random Forest using GridSearchCV.
6. Evaluates and compares the optimized models.
7. Packages and saves the best model + the fitted scaler into saved_model.pkl.
"""

import os
import pickle
import pandas as pd
import numpy as np

# Use Agg backend for headless systems
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

import iris_classifier

# Ensure output directory exists
os.makedirs("images", exist_ok=True)

# -------------------------------------------------------------------------
# 1. Load Data
# -------------------------------------------------------------------------
print("Loading Iris dataset...")
df = iris_classifier.load_data()

# -------------------------------------------------------------------------
# 2. EDA & Visualizations
# -------------------------------------------------------------------------
print("Generating high-resolution plots...")
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.titlesize'] = 14
plt.rcParams['axes.titlesize'] = 12

# Plot A: Species Distribution
plt.figure(figsize=(7, 4.5), dpi=300)
sns.countplot(data=df, x='species', palette='Set2', hue='species', legend=False)
plt.title("Species Class Balance in Iris Dataset", fontweight='bold', pad=15)
plt.xlabel("Species Label")
plt.ylabel("Sample Count")
plt.tight_layout()
plt.savefig("images/species_distribution.png", dpi=300)
plt.close()

# Plot B: Feature Pair Plot
pair_plot = sns.pairplot(df, hue="species", palette="Set2", diag_kind="kde", height=2.5)
pair_plot.fig.suptitle("Pair Plot of Physical Measurements by Species", y=1.02, fontweight='bold', fontsize=14)
pair_plot.savefig("images/pair_plot.png", dpi=300)
plt.close()

# Plot C: Correlation Heatmap
plt.figure(figsize=(7, 5), dpi=300)
numerical_df = df[iris_classifier.FEATURE_COLS]
corr_matrix = numerical_df.corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".4f", linewidths=1.0, square=True,
            cbar_kws={"shrink": .8}, annot_kws={"size": 10, "weight": "bold"})
plt.title("Pearson Correlation Heatmap", fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=300)
plt.close()

# Plot D: Feature Histograms
fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=300)
axes = axes.flatten()
for i, col in enumerate(iris_classifier.FEATURE_COLS):
    sns.histplot(data=df, x=col, hue="species", kde=True, multiple="stack", 
                 palette="Set2", alpha=0.75, ax=axes[i])
    axes[i].set_title(f"Distribution of {col.replace('_', ' ').title()} (cm)", fontweight='bold')
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Count")
plt.suptitle("Feature Density and Distributions", fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig("images/feature_histograms.png", dpi=300)
plt.close()

print("All charts successfully generated and saved to images/.")

# -------------------------------------------------------------------------
# 3. Train-Test Split & Preprocessing (Standard Scaling)
# -------------------------------------------------------------------------
X, y = iris_classifier.preprocess_data(df)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Apply StandardScaler to avoid scale sensitive issues and data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nData split & scaling completed:")
print(f"  - Train Split Size: {X_train_scaled.shape}")
print(f"  - Test Split Size:  {X_test_scaled.shape}")

# -------------------------------------------------------------------------
# 4. Hyperparameter Tuning using GridSearchCV
# -------------------------------------------------------------------------
# Define algorithms and parameter grids
algorithms = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=1000, random_state=42),
        "params": {
            "C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "solver": ["lbfgs", "liblinear"]
        }
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "criterion": ["gini", "entropy"],
            "max_depth": [3, 4, 5, None],
            "min_samples_split": [2, 3, 5]
        }
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [50, 100, 150],
            "max_depth": [3, 4, 5, None],
            "min_samples_split": [2, 3, 5]
        }
    }
}

tuned_results = {}
best_model_name = None
best_model_score = -1
best_model_obj = None

print("\nStarting Hyperparameter Tuning with 5-Fold Cross Validation...")
for name, config in algorithms.items():
    print(f"Running GridSearchCV for {name}...")
    grid_search = GridSearchCV(
        estimator=config["model"],
        param_grid=config["params"],
        cv=5,
        scoring="f1_weighted",
        n_jobs=-1
    )
    grid_search.fit(X_train_scaled, y_train)
    
    best_estimator = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    # Evaluate best estimator on the test split
    y_pred = best_estimator.predict(X_test_scaled)
    metrics = iris_classifier.evaluate_model(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    
    tuned_results[name] = {
        'model': best_estimator,
        'params': best_params,
        'metrics': metrics,
        'conf_matrix': conf_matrix,
        'class_report': class_report
    }
    
    print(f"  - Best Parameters: {best_params}")
    iris_classifier.display_metrics(name, metrics, conf_matrix, class_report)
    
    # Track the absolute best model based on F1-Score
    if metrics['f1_score'] > best_model_score:
        best_model_score = metrics['f1_score']
        best_model_name = name
        best_model_obj = best_estimator

# -------------------------------------------------------------------------
# 5. Compare Models
# -------------------------------------------------------------------------
print("=" * 65)
print(" HYPERPARAMETER TUNED MODEL COMPARISON ".center(65, "="))
print("=" * 65)
comparison_data = []
for name, res in tuned_results.items():
    metrics = res['metrics']
    comparison_data.append({
        'Model': name,
        'Accuracy': f"{metrics['accuracy']:.4%}",
        'Precision': f"{metrics['precision']:.4%}",
        'Recall': f"{metrics['recall']:.4%}",
        'F1-Score': f"{metrics['f1_score']:.4%}",
        'Best Hyperparams': str(res['params'])
    })
comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))
print("=" * 65)

print(f"\n🏆 Best Selected Model: {best_model_name} (F1-Score: {best_model_score:.4%})")

# -------------------------------------------------------------------------
# 6. Save Confusion Matrix Plot of Best Model
# -------------------------------------------------------------------------
plt.figure(figsize=(6, 5), dpi=300)
best_conf = tuned_results[best_model_name]['conf_matrix']
labels = sorted(y_test.unique())
sns.heatmap(best_conf, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels,
            cbar=False, annot_kws={"size": 12, "weight": "bold"})
plt.title(f"Confusion Matrix: {best_model_name} (Tuned)", fontsize=12, fontweight='bold', pad=15)
plt.ylabel("Actual Species", fontsize=10)
plt.xlabel("Predicted Species", fontsize=10)
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=300)
plt.close()
print("Saved: images/confusion_matrix.png")

# -------------------------------------------------------------------------
# 7. Serialize Best Model & Fitted Scaler
# -------------------------------------------------------------------------
model_filename = "saved_model.pkl"
# Save model object along with scaler, feature columns, and metadata for predict script
saved_payload = {
    'model': best_model_obj,
    'scaler': scaler,
    'model_name': best_model_name,
    'best_params': tuned_results[best_model_name]['params'],
    'features': iris_classifier.FEATURE_COLS,
    'target_names': labels
}

with open(model_filename, 'wb') as f:
    pickle.dump(saved_payload, f)

print(f"\nSuccessfully serialized the best model details & StandardScaler to: {model_filename}")
print("Optimization pipeline execution completed successfully.")
