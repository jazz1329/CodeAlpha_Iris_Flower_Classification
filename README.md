# CodeAlpha - Iris Flower Classification
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A complete, production-grade Machine Learning and Data Science project for classifying Iris flower species (Setosa, Versicolor, and Virginica) based on physical characteristics. Built as part of the **CodeAlpha Data Science Internship**.

---

## 📌 Project Overview
This project presents an end-to-end Machine Learning pipeline for the classic Iris Flower Classification problem. Developed with professional software engineering standards, it includes complete Exploratory Data Analysis (EDA), feature scaling, data leakage prevention, hyperparameter tuning with 5-fold cross-validation, model evaluation, and serialized pipeline deployment for prediction tasks.

---

## 🌟 Features
* **Modern Data Pipeline**: Fetches data dynamically using `load_iris(as_frame=True)` from scikit-learn, cleaning and caching a local copy to `dataset/iris.csv`.
* **Leakage-Free Feature Scaling**: Scales features using `StandardScaler` fitted exclusively on the training set to prevent information leakage.
* **Hyperparameter Tuning via `GridSearchCV`**: Optimizes model hyperparameters using 5-fold cross-validation to maximize classification accuracy.
* **Auto Model Selection**: Automatically compares models on performance metrics and serializes the best performing pipeline.
* **Deployment-Ready Serialization**: Bundles the best model alongside the fitted scaler into `saved_model.pkl` for immediate inference.
* **Interactive CLI Predictor**: A dual-mode script (`predict.py`) allowing predictions via command-line arguments or an interactive terminal prompts session with input validation and confidence bars.
* **Fully Executed Notebook**: Includes `notebook.ipynb` with embedded visualizations, markdown annotations, and pre-compiled execution outputs.

---

## 💻 Technologies Used
* **Programming Language**: Python 3.8+
* **Data Processing**: Pandas, NumPy
* **Machine Learning**: Scikit-Learn (including GridSearchCV, StandardScaler, and evaluation metrics)
* **Visualization**: Matplotlib, Seaborn
* **Serialization**: Pickle
* **Environment**: Jupyter Notebook / Command Line Interface (CLI)

---

## 🤖 Machine Learning Models Used
The project trains, tunes, and evaluates three classification algorithms:
1. **Logistic Regression**: Regularized classifier optimized with parameters: `{'C': 10.0, 'solver': 'lbfgs'}`
2. **Decision Tree Classifier**: Tree-based model tuned on depth and split parameters: `{'criterion': 'gini', 'max_depth': 4, 'min_samples_split': 2}`
3. **Random Forest Classifier**: Ensemble model optimized with parameters: `{'max_depth': 3, 'min_samples_split': 2, 'n_estimators': 50}`

*Note: Logistic Regression achieved the highest test performance (100.00% accuracy) and was selected as the deployment model.*

---

## 📊 Dataset Information
The project uses the classic **Fisher's Iris Dataset**:
* **Total Samples**: 150 instances (50 samples per species)
* **Target Classes**: 3 species (`setosa`, `versicolor`, `virginica`)
* **Independent Features**:
  1. Sepal Length (in cm)
  2. Sepal Width (in cm)
  3. Petal Length (in cm)
  4. Petal Width (in cm)
* **Class Distribution**: Perfectly balanced (1:1:1 ratio)

---

## 🛠️ Installation Steps

1. **Clone the Repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/CodeAlpha_Iris_Flower_Classification.git
   cd CodeAlpha_Iris_Flower_Classification
   ```

2. **Create and Activate a Virtual Environment**
   * **Mac / Linux**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
   * **Windows**:
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```

3. **Install Required Libraries**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 How to Run the Project

### 1. Train models and generate plots
To execute the visualization, model training, grid search, and serialization steps, run:
```bash
python train_model.py
```
*Outputs model metric tables to the terminal and saves plots inside the `images/` directory.*

### 2. Predict on custom measurements
You can launch the predictor script in two ways:

* **Interactive terminal prompt mode**:
  ```bash
  python predict.py
  ```
* **CLI arguments mode** (Sepal Length, Sepal Width, Petal Length, Petal Width):
  ```bash
  python predict.py 5.1 3.5 1.4 0.2
  ```

### 3. Open the Jupyter Notebook
```bash
jupyter notebook notebook.ipynb
```

---

## 📁 Project Structure
```
CodeAlpha_Iris_Flower_Classification/
│
├── dataset/
│   └── iris.csv               # Cached Iris dataset in CSV format
│
├── images/                    # Generated plots & visualizations (300 DPI)
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── feature_histograms.png
│   ├── pair_plot.png
│   └── species_distribution.png
│
├── .gitignore                 # Standard Python gitignore rules
├── notebook.ipynb             # Jupyter Notebook with full step-by-step pipeline
├── iris_classifier.py         # Utility module containing loading & helper functions
├── train_model.py             # Script to train, tune, compare, and serialize best model
├── predict.py                 # CLI/Interactive prediction tool for custom inputs
├── requirements.txt           # Required Python packages list
├── saved_model.pkl            # Serialized pipeline (Model + Scaler + Metadata)
└── README.md                  # Project documentation (this file)
```

---

## 🖥️ Sample Output

### Model Training Console Output:
```text
=================================================================
============= HYPERPARAMETER TUNED MODEL COMPARISON =============
=================================================================
              Model  Accuracy Precision    Recall  F1-Score                                              Best Hyperparams
Logistic Regression 100.0000% 100.0000% 100.0000% 100.0000%                                {'C': 10.0, 'solver': 'lbfgs'}
      Decision Tree  93.3333%  93.3333%  93.3333%  93.3333% {'criterion': 'gini', 'max_depth': 4, 'min_samples_split': 2}
      Random Forest  96.6667%  96.9697%  96.6667%  96.6583%  {'max_depth': 3, 'min_samples_split': 2, 'n_estimators': 50}
=================================================================

🏆 Best Selected Model: Logistic Regression (F1-Score: 100.0000%)
```

### Prediction Inference Output:
```text
=======================================================
=============== CLASSIFICATION DECISION ===============
=======================================================
Input Measurements:
  - Sepal Length   : 5.10 cm
  - Sepal Width    : 3.50 cm
  - Petal Length   : 1.40 cm
  - Petal Width    : 0.20 cm
-------------------------------------------------------
Classifier Engine  : Logistic Regression (Tuned)
Predicted Species  : SETOSA
-------------------------------------------------------
Classification Confidence Distribution:
  - Setosa      :  99.75%  [███████████████████░]
  - Versicolor  :   0.25%  [░░░░░░░░░░░░░░░░░░░░]
  - Virginica   :   0.00%  [░░░░░░░░░░░░░░░░░░░░]
=======================================================
```

---

## 🔮 Future Improvements
* **Web Application UI**: Deploy the classifier model as a microservice using Flask or FastAPI, integrated with a responsive web dashboard.
* **Docker Containerization**: Containerize the pipeline to ensure cross-platform reproducibility and deployment compatibility.
* **Deep Learning Integration**: Compare model performance with Multi-Layer Perceptron (MLP) architectures for complex datasets.

---

## 👤 Author
* **Name**: Data Science Intern
* **Internship**: CodeAlpha Data Science Internship (Project 1)
* **GitHub**: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
* **LinkedIn**: [Your Profile Name](https://linkedin.com/in/YOUR_USERNAME)
