import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

def load_breast_cancer_data():
    """
    Loads the Breast Cancer Wisconsin dataset from sklearn.
    Returns:
        X (pd.DataFrame): Features
        y (pd.Series): Target (0 = Malignant, 1 = Benign)
        feature_names (list): Name of features
    """
    data = load_breast_cancer()
    feature_names = [str(name) for name in data.feature_names]
    X = pd.DataFrame(data.data, columns=feature_names)
    y = pd.Series(data.target, name='target')
    return X, y, feature_names

def load_diabetes_data():
    """
    Loads the Pima Indians Diabetes dataset from a public URL.
    If offline or network fails, generates high-quality synthetic data matching
    the statistical properties of the Pima Indians dataset.
    Returns:
        X (pd.DataFrame): Features
        y (pd.Series): Target (0 = No Diabetes, 1 = Diabetes)
        feature_names (list): Name of features
    """
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ]
    
    try:
        # Attempt to load from public repository (timeout after 5 seconds)
        df = pd.read_csv(url, header=None, names=columns + ['Outcome'], storage_options={'timeout': 5})
        X = df[columns]
        y = df['Outcome']
        return X, y, columns
    except Exception as e:
        # Fallback to generating synthetic diabetes data that looks realistic
        print(f"Failed to fetch diabetes dataset online ({e}). Generating synthetic data...")
        np.random.seed(42)
        n_samples = 768
        
        # Approximate stats for Pima dataset
        pregnancies = np.random.poisson(lam=3.8, size=n_samples).clip(0, 17)
        glucose = np.random.normal(loc=120, scale=30, size=n_samples).clip(50, 200)
        bp = np.random.normal(loc=69, scale=12, size=n_samples).clip(40, 122)
        skin = np.random.normal(loc=20, scale=15, size=n_samples).clip(0, 99)
        insulin = np.random.exponential(scale=80, size=n_samples).clip(0, 846)
        bmi = np.random.normal(loc=32, scale=7, size=n_samples).clip(15, 67)
        dpf = np.random.beta(a=2, b=5, size=n_samples) * 2.5 + 0.08
        age = np.random.gamma(shape=9, scale=3.5, size=n_samples).clip(21, 81)
        
        # Assemble DataFrame
        df = pd.DataFrame({
            'Pregnancies': pregnancies,
            'Glucose': glucose,
            'BloodPressure': bp,
            'SkinThickness': skin,
            'Insulin': insulin,
            'BMI': bmi,
            'DiabetesPedigreeFunction': dpf,
            'Age': age
        })
        
        # Establish simple probability-based outcome based on typical risk factors
        # P(Diabetes) higher if Glucose, BMI, Age, and Pregnancies are higher
        logits = (
            (glucose - 120) / 30 * 1.5 + 
            (bmi - 32) / 7 * 1.0 + 
            (age - 33) / 11 * 0.8 + 
            (pregnancies - 3.8) / 3 * 0.4
        )
        probs = 1 / (1 + np.exp(-logits))
        outcome = (np.random.rand(n_samples) < probs).astype(int)
        
        X = df
        y = pd.Series(outcome, name='Outcome')
        return X, y, columns

def load_dataset(name):
    """
    Utility selector to load dataset by name.
    """
    if name == 'breast_cancer':
        return load_breast_cancer_data()
    elif name == 'diabetes':
        return load_diabetes_data()
    else:
        raise ValueError(f"Unknown dataset name: {name}")
