import os
import numpy as np
import pandas as pd
from src.models import load_model_pipeline

def predict_patient_risk(dataset_name, model_name, input_data, models_dir='models'):
    """
    Predicts disease presence and probability for a given patient's data.
    Parameters:
        dataset_name (str): 'breast_cancer' or 'diabetes'
        model_name (str): Name of the model to use (e.g. 'Logistic Regression')
        input_data (dict): Dictionary mapping feature names to values
        models_dir (str): Directory where model pipelines are saved
    Returns:
        prediction_label (str): Readable prediction class
        risk_prob (float): Probability of positive class (risk of disease, 0 to 1)
        raw_prediction (int): 0 or 1
    """
    pipeline = load_model_pipeline(dataset_name, output_dir=models_dir)
    if pipeline is None:
        raise FileNotFoundError(f"No trained pipeline found for {dataset_name}. Please train models first.")
        
    scaler = pipeline['scaler']
    model = pipeline['models'].get(model_name)
    
    if model is None:
        raise ValueError(f"Model {model_name} not found in the pipeline for {dataset_name}.")
        
    # Convert input data to a DataFrame matching the feature ordering
    df_input = pd.DataFrame([input_data])
    
    # Reorder the input dataframe columns to match the features used to fit the scaler
    if hasattr(scaler, "feature_names_in_"):
        df_input = df_input[scaler.feature_names_in_]
    
    # Scale features
    df_scaled = pd.DataFrame(scaler.transform(df_input), columns=df_input.columns)
    
    # Run prediction
    prediction = int(model.predict(df_scaled)[0])
    
    # Get probability of class 1 (which represents benign for cancer, and diabetic for diabetes)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(df_scaled)[0][1]
    else:
        if hasattr(model, "decision_function"):
            decision = model.decision_function(df_scaled)[0]
            # Sigmoid activation to convert log-odds to probability
            prob = 1 / (1 + np.exp(-decision))
        else:
            prob = float(prediction)
            
    # Class labels mapping and probability calibration
    if dataset_name == 'breast_cancer':
        # Sklearn breast cancer target: 0 = Malignant, 1 = Benign.
        # We want risk_prob to represent probability of being MALIGNANT.
        # Since prob is P(Benign) i.e. class 1, P(Malignant) = 1.0 - prob.
        risk_prob = 1.0 - prob
        if prediction == 0:
            prediction_label = "Malignant (High Risk)"
        else:
            prediction_label = "Benign (Low Risk)"
    elif dataset_name == 'diabetes':
        # Diabetes target: 0 = Non-diabetic, 1 = Diabetic.
        # We want risk_prob to represent probability of being DIABETIC.
        # Since prob is P(Diabetic) i.e. class 1, risk_prob = prob.
        risk_prob = prob
        if prediction == 1:
            prediction_label = "Diabetic (High Risk)"
        else:
            prediction_label = "Non-Diabetic (Low Risk)"
    else:
        prediction_label = f"Class {prediction}"
        risk_prob = prob
        
    return prediction_label, risk_prob, prediction


def explain_patient_risk(dataset_name, model_name, input_data, base_risk_prob, models_dir='models'):
    """
    Computes local feature contribution (perturbation-based) for a patient.
    """
    pipeline = load_model_pipeline(dataset_name, output_dir=models_dir)
    if pipeline is None:
        raise FileNotFoundError(f"No trained pipeline found for {dataset_name}. Please train models first.")
        
    scaler = pipeline['scaler']
    model = pipeline['models'].get(model_name)
    
    if model is None:
        raise ValueError(f"Model {model_name} not found in the pipeline for {dataset_name}.")
        
    # Convert input data to a DataFrame matching the feature ordering
    df_input = pd.DataFrame([input_data])
    if hasattr(scaler, "feature_names_in_"):
        df_input = df_input[scaler.feature_names_in_]
        
    # Scale input
    df_scaled = pd.DataFrame(scaler.transform(df_input), columns=df_input.columns)
    
    # We will perturb each feature to its mean value (0 in scaled space)
    contributions = {}
    features = list(df_input.columns)
    
    for f in features:
        # Create a copy of the scaled vector
        df_perturbed = df_scaled.copy()
        # Set feature f's scaled value to 0 (the population mean)
        df_perturbed[f] = 0.0
        
        # Predict on perturbed vector
        pred_perturbed = int(model.predict(df_perturbed)[0])
        if hasattr(model, "predict_proba"):
            prob_perturbed = model.predict_proba(df_perturbed)[0][1]
        else:
            if hasattr(model, "decision_function"):
                decision_perturbed = model.decision_function(df_perturbed)[0]
                prob_perturbed = 1 / (1 + np.exp(-decision_perturbed))
            else:
                prob_perturbed = float(pred_perturbed)
                
        # Calculate perturbed risk probability
        if dataset_name == 'breast_cancer':
            risk_prob_perturbed = 1.0 - prob_perturbed
        else: # diabetes
            risk_prob_perturbed = prob_perturbed
            
        # Contribution is how much the actual value shifts the probability from the average value
        contributions[f] = base_risk_prob - risk_prob_perturbed
        
    return contributions


def get_clinical_recommendations(dataset_name, input_data, risk_prob):
    """
    Generates evidence-based clinical recommendations and flags out-of-range parameters.
    """
    recommendations = []
    flags = {}
    
    if dataset_name == 'diabetes':
        # Glucose check
        glucose = input_data.get('Glucose', 0)
        if glucose >= 200:
            flags['Glucose'] = ('Critical', f"Glucose is severely elevated ({glucose} mg/dL). Diabetic threshold is >= 200 mg/dL.")
            recommendations.append("Immediate clinical consultation is advised for diagnostic confirmation and glycemic management.")
        elif glucose >= 140:
            flags['Glucose'] = ('High', f"Glucose is elevated ({glucose} mg/dL), indicating impaired glucose tolerance (pre-diabetes).")
            recommendations.append("Implement lifestyle modifications, carbohydrate moderation, and regular blood glucose monitoring.")
            
        # BMI check
        bmi = input_data.get('BMI', 0.0)
        if bmi >= 30:
            flags['BMI'] = ('High', f"BMI of {bmi:.1f} kg/m² indicates obesity.")
            recommendations.append("Nutritional counseling and a structured exercise regimen (150+ minutes of physical activity weekly) are recommended.")
        elif bmi >= 25:
            flags['BMI'] = ('Moderate', f"BMI of {bmi:.1f} kg/m² indicates overweight status.")
            recommendations.append("Advise light-to-moderate physical activity and minor dietary modifications to control weight.")
            
        # BloodPressure check
        bp = input_data.get('BloodPressure', 0)
        if bp >= 90:
            flags['Blood Pressure'] = ('Critical', f"Diastolic Blood Pressure is high ({bp} mmHg), indicating Stage 2 Hypertension.")
            recommendations.append("Consult a physician regarding regular BP monitoring and potential anti-hypertensive therapy.")
        elif bp >= 80:
            flags['Blood Pressure'] = ('High', f"Diastolic Blood Pressure is pre-hypertensive ({bp} mmHg).")
            recommendations.append("Incorporate sodium reduction, stress management, and aerobic exercise into your lifestyle.")
            
        # Insulin check
        insulin = input_data.get('Insulin', 0)
        if insulin > 166:
            flags['Insulin'] = ('High', f"Serum Insulin is high ({insulin} mu U/ml), suggesting potential insulin resistance.")
            recommendations.append("Suggest fasting insulin and HbA1c screening to evaluate underlying metabolic sensitivity.")

    elif dataset_name == 'breast_cancer':
        # Tumor cell morphology checks compared to typical benign averages
        radius = input_data.get('mean radius', 0.0)
        if radius >= 15.0:
            flags['Mean Radius'] = ('High', f"Mean cell radius is large ({radius:.2f} mm). Benign average is ~12.1 mm.")
            recommendations.append("Significant nuclear size enlargement detected. Clinical correlation with biopsy histology is recommended.")
            
        area = input_data.get('mean area', 0.0)
        if area >= 750.0:
            flags['Mean Area'] = ('High', f"Mean cell area is elevated ({area:.1f} mm²). Benign average is ~462.7 mm².")
            recommendations.append("Elevated cell area is flagged. Tissue structure correlation via imaging (ultrasound/mammogram) is advised.")
            
        worst_radius = input_data.get('worst radius', 0.0)
        if worst_radius >= 17.0:
            flags['Worst Radius'] = ('High', f"Worst boundary radius is elevated ({worst_radius:.2f} mm). Benign worst average is ~13.3 mm.")
            recommendations.append("Atypical margin cells identified. Prioritize medical pathology team evaluation.")

        smoothness = input_data.get('mean smoothness', 0.0)
        if smoothness >= 0.11:
            flags['Mean Smoothness'] = ('High', f"Mean cell smoothness is elevated ({smoothness:.3f}).")
            recommendations.append("High cell contour smoothness/irregularity noted. Cytological review is advised.")

    # General recommendations based on overall risk score
    if risk_prob >= 0.7:
        recommendations.insert(0, "🚨 **HIGH CLINICAL RISK DETECTED**: We recommend priority scheduling for clinical diagnostics, validation of input parameters, and specialist review.")
    elif risk_prob >= 0.3:
        recommendations.insert(0, "⚠️ **MODERATE CLINICAL RISK DETECTED**: Patient falls into the borderline category. Schedule follow-up screens and consider preventive lifestyle modifications.")
    else:
        recommendations.insert(0, "✅ **LOW CLINICAL RISK DETECTED**: Continue routine monitoring and standard age-appropriate health checkups.")
        
    return flags, recommendations

