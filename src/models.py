import os
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, roc_curve, auc

def prepare_data(X, y, test_size=0.2, random_state=42):
    """
    Splits the data into train/test sets and scales features.
    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler
    """
    # Use stratify to handle class imbalance properly
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame to preserve feature names for feature importance
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_model(model_name, model_obj, X_train, y_train, X_test, y_test):
    """
    Trains a single model and calculates performance metrics.
    """
    start_time = time.time()
    model_obj.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Predict
    y_pred = model_obj.predict(X_test)
    
    # Check if model supports predict_proba (like LR, RF, XGB, and SVC with probability=True)
    if hasattr(model_obj, "predict_proba"):
        y_prob = model_obj.predict_proba(X_test)[:, 1]
    else:
        # For SVC without probability=True, use decision_function or fallback
        if hasattr(model_obj, "decision_function"):
            y_prob = model_obj.decision_function(X_test)
            # Normalize decision function to [0, 1] using sigmoid
            y_prob = 1 / (1 + np.exp(-y_prob))
        else:
            y_prob = y_pred.astype(float)
            
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'training_time': training_time,
        'y_pred': y_pred.tolist(),
        'y_prob': y_prob.tolist(),
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'roc_auc': roc_auc,
        'report': classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    }
    
    return model_obj, metrics

def train_all_models(X, y, feature_names):
    """
    Trains all four classifiers and returns them with metrics.
    """
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Support Vector Machine': SVC(random_state=42, probability=True),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss')
    }
    
    trained_models = {}
    results = {}
    
    for name, model_obj in models.items():
        trained_model, metrics = train_model(name, model_obj, X_train, y_train, X_test, y_test)
        trained_models[name] = trained_model
        results[name] = metrics
        
    return trained_models, results, scaler, (X_train, X_test, y_train, y_test)

def save_model_pipeline(dataset_name, trained_models, results, scaler, output_dir='models'):
    """
    Saves trained models, metrics and scaler to disk.
    """
    # Ensure folder path works across OS
    os.makedirs(output_dir, exist_ok=True)
    pipeline_data = {
        'models': trained_models,
        'results': results,
        'scaler': scaler
    }
    filepath = os.path.join(output_dir, f"{dataset_name}_pipeline.pkl")
    with open(filepath, 'wb') as f:
        pickle.dump(pipeline_data, f)
    print(f"Pipeline for {dataset_name} saved to {filepath}")
    return filepath

def load_model_pipeline(dataset_name, output_dir='models'):
    """
    Loads trained models, metrics and scaler from disk if exists.
    """
    filepath = os.path.join(output_dir, f"{dataset_name}_pipeline.pkl")
    if os.path.exists(filepath):
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    return None
