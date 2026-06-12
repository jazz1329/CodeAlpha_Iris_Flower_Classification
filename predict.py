"""
Prediction CLI & Interactive Tool for Iris Flower Classification (Production Grade)

Loads the serialized model payload (model + fitted StandardScaler) and predicts
the Iris species for new physical measurements.

Supported Modes:
1. Command-Line Arguments: python predict.py <sepal_length> <sepal_width> <petal_length> <petal_width>
2. Interactive Mode: python predict.py (guides user with validation prompts)
"""

import sys
import os
import pickle
from typing import Dict, Any
import numpy as np
import pandas as pd

MODEL_PATH = "saved_model.pkl"

def load_prediction_pipeline(path: str = MODEL_PATH) -> Dict[str, Any]:
    """
    Loads and validates the serialized classifier model and scaling object.
    """
    if not os.path.exists(path):
        print(f"Error: Saved pipeline file '{path}' not found.")
        print("Please execute 'train_model.py' first to train and serialize the best model.")
        sys.exit(1)
        
    try:
        with open(path, 'rb') as f:
            payload = pickle.load(f)
    except Exception as e:
        print(f"Error: Failed to deserialize the model file at '{path}'. Detail: {e}")
        sys.exit(1)
        
    # Validation checks
    required_keys = ['model', 'scaler', 'features', 'model_name']
    for key in required_keys:
        if key not in payload:
            print(f"Error: Serialized payload is missing required component: '{key}'")
            sys.exit(1)
            
    return payload

def get_cli_inputs() -> Dict[str, float]:
    """
    Parses and validates measurements passed via command-line arguments.
    """
    try:
        inputs = {
            'sepal_length': float(sys.argv[1]),
            'sepal_width': float(sys.argv[2]),
            'petal_length': float(sys.argv[3]),
            'petal_width': float(sys.argv[4])
        }
        # Validate measurements are positive floats
        for name, val in inputs.items():
            if val <= 0:
                raise ValueError(f"Measurement '{name.replace('_', ' ')}' must be greater than zero.")
        return inputs
    except ValueError as e:
        print(f"Input Validation Error: {e}")
        print("\nUsage:")
        print("  CLI arguments mode:  python predict.py <sepal_length> <sepal_width> <petal_length> <petal_width>")
        print("  Interactive mode:    python predict.py")
        sys.exit(1)

def get_interactive_inputs() -> Dict[str, float]:
    """
    Prompts the user interactively in the terminal to enter measurements with strong validation.
    """
    border = "=" * 55
    print("\n" + border)
    print(" IRIS FLOWER SPECIES PREDICTOR ".center(55, "="))
    print(border)
    print("Please input the measurements in centimeters (cm):\n")
    
    fields = [
        ("Sepal Length", "sepal_length"),
        ("Sepal Width", "sepal_width"),
        ("Petal Length", "petal_length"),
        ("Petal Width", "petal_width")
    ]
    
    inputs = {}
    for label, key in fields:
        while True:
            try:
                user_val = input(f"Enter {label} (e.g. 5.1): ").strip()
                val_float = float(user_val)
                if val_float <= 0:
                    print("  [Error] Value must be positive. Please try again.")
                    continue
                inputs[key] = val_float
                break
            except ValueError:
                print("  [Error] Invalid input format. Please enter a valid number.")
                
    return inputs

def main() -> None:
    # 1. Load pipeline payload
    payload = load_prediction_pipeline()
    model = payload['model']
    scaler = payload['scaler']
    features = payload['features']
    model_name = payload['model_name']
    
    # 2. Extract input based on arguments count
    if len(sys.argv) == 5:
        inputs = get_cli_inputs()
    elif len(sys.argv) == 1:
        inputs = get_interactive_inputs()
    else:
        print("Error: Invalid number of arguments.")
        print("\nUsage:")
        print("  CLI arguments mode:  python predict.py <sepal_length> <sepal_width> <petal_length> <petal_width>")
        print("  Interactive mode:    python predict.py")
        sys.exit(1)
        
    # 3. Create DataFrame and Scale Features
    input_df = pd.DataFrame([inputs])[features]
    scaled_features = scaler.transform(input_df)
    
    # 4. Predict
    prediction = model.predict(scaled_features)[0]
    
    # 5. Display prediction results
    border = "=" * 55
    print("\n" + border)
    print(" CLASSIFICATION DECISION ".center(55, "="))
    print(border)
    print("Input Measurements:")
    for col in features:
        print(f"  - {col.replace('_', ' ').title():<15}: {inputs[col]:.2f} cm")
    print("-" * 55)
    print(f"Classifier Engine  : {model_name} (Tuned)")
    print(f"Predicted Species  : {prediction.upper()}")
    
    # Show confidence distribution if available
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_features)[0]
        classes = model.classes_
        print("-" * 55)
        print("Classification Confidence Distribution:")
        for cls, prob in zip(classes, probabilities):
            bar_length = int(prob * 20)
            fill_bar = "█" * bar_length + "░" * (20 - bar_length)
            print(f"  - {cls.capitalize():<12}: {prob:7.2%}  [{fill_bar}]")
            
    print(border + "\n")

if __name__ == "__main__":
    main()
