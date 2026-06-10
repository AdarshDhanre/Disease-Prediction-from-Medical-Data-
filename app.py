import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os

# Set page configuration
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom Google Font (Outfit) and premium CSS styles
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Font styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Layout Cards */
    .premium-card {
        background: rgba(30, 30, 46, 0.6);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    }
    
    /* Headers styling */
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF6B6B 0%, #FF8E53 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #A0A0C0;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Metrics display */
    .metric-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
        gap: 1rem;
        margin-top: 0.5rem;
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #FF8E53;
        margin: 0.2rem 0;
    }
    
    .metric-lbl {
        font-size: 0.8rem;
        color: #8E8E9F;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Risk Banners */
    .high-risk-banner {
        background: rgba(231, 76, 60, 0.15);
        border: 1px solid rgba(231, 76, 60, 0.4);
        border-radius: 12px;
        padding: 1.2rem;
        color: #E74C3C;
        font-weight: 600;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .low-risk-banner {
        background: rgba(46, 204, 113, 0.15);
        border: 1px solid rgba(46, 204, 113, 0.4);
        border-radius: 12px;
        padding: 1.2rem;
        color: #2ECC71;
        font-weight: 600;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Import backend modules
from src.data_loader import load_dataset
from src.models import train_all_models, save_model_pipeline, load_model_pipeline
from src.utils import (
    plot_model_comparison, plot_confusion_matrix_plotly, 
    plot_roc_curves, plot_feature_importance, 
    plot_correlation_heatmap, plot_target_distribution
)
from src.predictor import predict_patient_risk, explain_patient_risk, get_clinical_recommendations


# Create models directory path
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Helper function to generate gauge chart
def make_gauge_chart(prob, label):
    if prob < 0.3:
        color = "#2ECC71"  # Green
        status = "Low Risk"
    elif prob < 0.7:
        color = "#F39C12"  # Orange
        status = "Moderate Risk"
    else:
        color = "#E74C3C"  # Red
        status = "High Risk"
        
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = prob * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"Disease Likelihood Indicator", 'font': {'size': 18, 'color': "#A0A0C0"}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#8E8E9F"},
            'bar': {'color': color},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "rgba(255, 255, 255, 0.1)",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(46, 204, 113, 0.1)'},
                {'range': [30, 70], 'color': 'rgba(243, 156, 18, 0.1)'},
                {'range': [70, 100], 'color': 'rgba(231, 76, 60, 0.1)'}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': prob * 100
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "white", 'family': "Outfit"},
        margin=dict(l=30, r=30, t=50, b=20),
        height=200
    )
    return fig

# Title Banner
st.markdown('<h1 class="main-title">🧠 Advanced Disease Prediction System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Multi-model diagnostic platform leveraging Machine Learning algorithms to analyze patient parameters.</p>', unsafe_allow_html=True)

# Sidebar - Settings
st.sidebar.markdown("### ⚙️ Diagnostic Settings")
dataset_option = st.sidebar.selectbox(
    "Choose Health Concern",
    ["Breast Cancer Prediction", "Diabetes Prediction"]
)

# Map human-readable option to dataset key
dataset_key = "breast_cancer" if dataset_option == "Breast Cancer Prediction" else "diabetes"

# Navigation Sidebar
st.sidebar.markdown("### 🧭 Platform Navigation")
nav_page = st.sidebar.radio(
    "Go To:",
    ["📊 Dataset Explorer (EDA)", "🤖 Classifier comparison", "🩺 Real-Time Patient Risk Predictor"]
)

# Load data based on selection
X, y, feature_names = load_dataset(dataset_key)

# Clean dataset names
target_labels = ['Malignant', 'Benign'] if dataset_key == 'breast_cancer' else ['Non-Diabetic', 'Diabetic']

# Load or auto-train model pipeline
pipeline = load_model_pipeline(dataset_key, output_dir=MODELS_DIR)

if pipeline is None:
    with st.spinner("Training models in background... This will take a few seconds."):
        trained_models, results, scaler, splits = train_all_models(X, y, feature_names)
        save_model_pipeline(dataset_key, trained_models, results, scaler, output_dir=MODELS_DIR)
        pipeline = load_model_pipeline(dataset_key, output_dir=MODELS_DIR)
        st.success(f"Models successfully trained and cached for {dataset_option}!")

# Retrieve metrics
results = pipeline['results']
models = pipeline['models']

# Page 1: EDA Page
if nav_page == "📊 Dataset Explorer (EDA)":
    st.markdown("### 📊 Dataset Explorer & Exploratory Analysis")
    st.markdown(f"Investigate the statistical properties and characteristics of the **{dataset_option}** dataset.")
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Patients", f"{X.shape[0]}")
    with col2:
        st.metric("Clinical Features", f"{X.shape[1]}")
    with col3:
        pos_class_pct = (y == (0 if dataset_key == 'breast_cancer' else 1)).mean() * 100
        st.metric("High Risk / Positive Cases", f"{pos_class_pct:.1f}%")
    with col4:
        st.metric("Status", "Cleaned & Scaled")
        
    st.markdown("---")
    
    # Visualizations layout
    viz_col1, viz_col2 = st.columns([1, 1.2])
    
    with viz_col1:
        st.markdown("#### Class Balance")
        fig_dist = plot_target_distribution(y, target_names=['Malignant', 'Benign'] if dataset_key == 'breast_cancer' else ['Healthy', 'Diabetic'])
        st.plotly_chart(fig_dist, use_container_width=True)
        
    with viz_col2:
        st.markdown("#### Clinical Feature Correlations")
        fig_corr = plot_correlation_heatmap(X, title="Features Correlation Grid")
        st.plotly_chart(fig_corr, use_container_width=True)
        
    st.markdown("---")
    
    # Feature Distributions
    st.markdown("#### Feature Distribution Profiler")
    selected_feat = st.selectbox("Select clinical feature to view profile distribution:", feature_names)
    
    dist_col1, dist_col2 = st.columns([1, 2])
    
    with dist_col1:
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.markdown(f"**Statistical Summary of `{selected_feat}`**")
        stats_df = X[selected_feat].describe().to_frame()
        st.dataframe(stats_df, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with dist_col2:
        fig_hist = px.histogram(
            X, 
            x=selected_feat, 
            color=y.map(lambda val: target_labels[int(val)]),
            labels={'color': 'Outcome'},
            barmode='overlay',
            title=f"Distribution of {selected_feat} colored by class",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig_hist.update_layout(template="plotly_dark")
        st.plotly_chart(fig_hist, use_container_width=True)

# Page 2: Model Comparison Dashboard
elif nav_page == "🤖 Classifier comparison":
    st.markdown("### 🤖 Classifier Performance Comparison Dashboard")
    st.markdown("Analyze how the ML classifiers perform relative to each other on cross-validation sets.")
    
    # Model retrain button
    if st.sidebar.button("🔄 Force Re-train Models"):
        with st.spinner("Retraining classifiers..."):
            trained_models, results, scaler, splits = train_all_models(X, y, feature_names)
            save_model_pipeline(dataset_key, trained_models, results, scaler, output_dir=MODELS_DIR)
            pipeline = load_model_pipeline(dataset_key, output_dir=MODELS_DIR)
            results = pipeline['results']
            models = pipeline['models']
            st.success("Re-training finished!")
            
    # Interactive comparative graph
    st.plotly_chart(plot_model_comparison(results), use_container_width=True)
    
    st.markdown("---")
    
    # Detailed analysis column division
    det1, det2 = st.columns([1, 1])
    
    with det1:
        st.markdown("#### Confusion Matrix Heatmap")
        selected_model = st.selectbox("Select model for confusion matrix:", list(results.keys()))
        
        # Reconstruct true test split to show CM
        # To avoid splitting every page load, we retrieve predictions stored in results
        y_test_real = (y.iloc[::5] if len(results[selected_model]['y_pred']) == len(y.iloc[::5]) else y.iloc[-len(results[selected_model]['y_pred']):])
        
        # Calculate matching lengths
        n_test = len(results[selected_model]['y_pred'])
        # Split logic in models is train_test_split(..., test_size=0.2, stratify=y, random_state=42)
        from sklearn.model_selection import train_test_split
        _, _, _, y_test_split = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        fig_cm = plot_confusion_matrix_plotly(
            y_test_split, 
            results[selected_model]['y_pred'],
            labels=['Malignant', 'Benign'] if dataset_key == 'breast_cancer' else ['Non-Diabetic', 'Diabetic']
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
    with det2:
        st.markdown("#### Receiver Operating Characteristic (ROC) Comparison")
        fig_roc = plot_roc_curves(results)
        st.plotly_chart(fig_roc, use_container_width=True)
        
    st.markdown("---")
    
    # Feature Importance analysis
    st.markdown("#### Clinical Feature Influence Weights")
    importance_model = st.selectbox(
        "Select model to view Feature Importance / Coefficients:",
        [m for m in list(results.keys()) if m != "Support Vector Machine"]
    )
    
    fig_imp = plot_feature_importance(models[importance_model], importance_model, feature_names)
    if fig_imp:
        st.plotly_chart(fig_imp, use_container_width=True)
    else:
        st.info("Feature importance is not directly available for this model type.")

# Page 3: Risk Predictor
elif nav_page == "🩺 Real-Time Patient Risk Predictor":
    st.markdown("### 🩺 Clinical Risk Assessment Panel")
    st.markdown("Input patient clinical test findings below to query the ML model and receive an assessment score.")
    
    # Select which model to use for inference
    inference_model = st.selectbox(
        "Select ML Decision Engine:",
        list(results.keys())
    )
    
    st.markdown("---")
    
    # Setup inputs based on selected dataset
    input_data = {}
    
    if dataset_key == "diabetes":
        st.markdown("#### Patient Vitals & Lab Indicators")
        col_in1, col_in2, col_in3 = st.columns(3)
        
        with col_in1:
            input_data['Pregnancies'] = st.slider("Pregnancies", 0, 17, 3)
            input_data['Glucose'] = st.slider("Glucose (mg/dL)", 50, 200, 117)
            input_data['BloodPressure'] = st.slider("Diastolic Blood Pressure (mmHg)", 40, 122, 72)
            
        with col_in2:
            input_data['SkinThickness'] = st.slider("Triceps Skin Fold Thickness (mm)", 0, 99, 23)
            input_data['Insulin'] = st.slider("2-Hour Serum Insulin (mu U/ml)", 0, 846, 30)
            input_data['BMI'] = st.slider("Body Mass Index (kg/m²)", 15.0, 67.0, 32.0, 0.1)
            
        with col_in3:
            input_data['DiabetesPedigreeFunction'] = st.slider("Diabetes Pedigree Function", 0.08, 2.42, 0.37, 0.01)
            input_data['Age'] = st.slider("Age (Years)", 21, 81, 29)
            
    else:  # breast_cancer
        st.markdown("#### Patient Histopathology Metrics")
        st.markdown("> [!NOTE]\n> To facilitate diagnostic inputs, adjust the **top 8 primary clinical features** below. The remaining 22 secondary metrics will automatically use average dataset bounds.")
        
        col_in1, col_in2 = st.columns(2)
        
        # Calculate dataset means to fill in secondary values
        dataset_means = X.mean().to_dict()
        
        with col_in1:
            input_data['mean radius'] = st.slider("Mean Radius", 6.98, 28.11, 14.12, 0.01)
            input_data['mean texture'] = st.slider("Mean Texture", 9.71, 39.28, 19.28, 0.01)
            input_data['mean perimeter'] = st.slider("Mean Perimeter", 43.79, 188.5, 91.96, 0.1)
            input_data['mean area'] = st.slider("Mean Area", 143.5, 2501.0, 654.8, 1.0)
            
        with col_in2:
            input_data['mean smoothness'] = st.slider("Mean Smoothness", 0.05, 0.16, 0.096, 0.001)
            input_data['worst radius'] = st.slider("Worst Radius", 7.93, 36.04, 16.26, 0.01)
            input_data['worst texture'] = st.slider("Worst Texture", 12.02, 49.54, 25.67, 0.01)
            input_data['worst area'] = st.slider("Worst Area", 185.2, 4254.0, 880.5, 1.0)
            
        # Fill in the rest of the 22 features
        for f in feature_names:
            if f not in input_data:
                input_data[f] = dataset_means[f]
                
    st.markdown("---")
    
    # Trigger Diagnostic Calculation
    if st.button("🚀 Run Patient Risk Analysis", type="primary"):
        # Make prediction
        pred_label, risk_prob, raw_pred = predict_patient_risk(
            dataset_key, inference_model, input_data, models_dir=MODELS_DIR
        )
        
        # Show results layout
        out_col1, out_col2 = st.columns([1, 1])
        
        with out_col1:
            st.markdown("#### Diagnostic Report Summary")
            
            is_high_risk = False
            if dataset_key == 'breast_cancer':
                # Target = 0 is malignant (high risk), 1 is benign (low risk)
                is_high_risk = (raw_pred == 0)
            else:
                is_high_risk = (raw_pred == 1)
                
            if is_high_risk:
                st.markdown(
                    f'<div class="high-risk-banner">⚠️ RISK ALERT: {pred_label.upper()}</div>', 
                    unsafe_allow_html=True
                )
                st.markdown(f"The patient's clinical markers indicate an elevated likelihood of disease.")
            else:
                st.markdown(
                    f'<div class="low-risk-banner">✅ HEALTHY STATUS: {pred_label.upper()}</div>', 
                    unsafe_allow_html=True
                )
                st.markdown(f"The patient's clinical markers appear to be in the healthy range.")
                
            # Print display details card
            st.markdown(f"""
            <div class="premium-card">
                <b>Diagnostic Report Metadata</b>
                <div class="metric-container">
                    <div class="metric-card">
                        <div class="metric-lbl">Decision Engine</div>
                        <div class="metric-val" style="font-size: 1.1rem; color: #fff; padding-top: 0.5rem;">{inference_model}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-lbl">Risk Score</div>
                        <div class="metric-val">{risk_prob * 100:.1f}%</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        with out_col2:
            st.plotly_chart(make_gauge_chart(risk_prob, pred_label), use_container_width=True)

        st.markdown("---")
        st.markdown("### 🔬 Clinical Intelligence & Advanced Insights")
        
        # Calculate XAI explanations and Recommendations
        with st.spinner("Generating clinical insights..."):
            contributions = explain_patient_risk(
                dataset_key, inference_model, input_data, risk_prob, models_dir=MODELS_DIR
            )
            flags, recommendations = get_clinical_recommendations(
                dataset_key, input_data, risk_prob
            )
            
        tab_xai, tab_rec = st.tabs([
            "📊 Feature Risk Contributions (XAI)", 
            "🩺 Clinical Guidelines & Recommendations"
        ])
        
        with tab_xai:
            st.markdown("#### Local Explainable AI (XAI) Attribution")
            st.markdown(
                "This visualization explains the prediction using a *perturbation-based mean attribution method*. "
                "It measures how much each clinical parameter pushed the model towards high risk (positive/red) "
                "or pulled it back towards a healthy range (negative/green) relative to the population average."
            )
            
            # Prepare data for plotting
            df_contrib = pd.DataFrame([
                {"Feature": f, "Contribution (%)": c * 100} 
                for f, c in contributions.items()
            ])
            # Sort by absolute contribution to keep important features visible
            df_contrib["Abs_Contrib"] = df_contrib["Contribution (%)"].abs()
            df_contrib = df_contrib.sort_values(by="Abs_Contrib", ascending=True)
            df_contrib = df_contrib.drop(columns=["Abs_Contrib"])
            
            # Limit to top 10 for readability in breast cancer
            if len(df_contrib) > 10:
                df_contrib = df_contrib.tail(10)
            
            # Dynamic colors based on values (diverging scale)
            # Find the max absolute contribution to center the scale around 0
            max_abs_c = max(df_contrib["Contribution (%)"].abs().max(), 0.1)
            
            fig_contrib = px.bar(
                df_contrib,
                x="Contribution (%)",
                y="Feature",
                orientation='h',
                title=f"Top Features Driving the Assessment ({inference_model})",
                color="Contribution (%)",
                color_continuous_scale="RdYlGn_r", # Green for negative contribution (good), Red for positive (bad)
                color_continuous_midpoint=0,
                range_color=[-max_abs_c, max_abs_c],
                text_auto=".1f"
            )
            fig_contrib.update_layout(
                template="plotly_dark",
                margin=dict(l=40, r=40, t=50, b=40),
                xaxis_title="Contribution to Risk Score (%)",
                yaxis_title=""
            )
            st.plotly_chart(fig_contrib, use_container_width=True)
            
        with tab_rec:
            st.markdown("#### Clinical Recommendations & Flags")
            
            # Display flagged metrics
            if flags:
                st.markdown("##### ⚠️ Out-of-Range Clinical Parameters")
                
                # Render flagged metrics using stylized HTML badges
                for param, (severity, msg) in flags.items():
                    color = "#E74C3C" if severity == "Critical" else "#F39C12" if severity == "High" else "#F1C40F"
                    badge_style = f"background: {color}22; border: 1px solid {color}; color: {color}; padding: 0.3rem 0.6rem; border-radius: 4px; font-weight: 600; display: inline-block; margin-right: 0.5rem;"
                    st.markdown(
                        f'<div style="margin-bottom: 0.8rem;"><span style="{badge_style}">{severity.upper()}</span> <b>{param}</b>: {msg}</div>', 
                        unsafe_allow_html=True
                    )
                st.markdown("")
                
            # Display general and specific recommendations
            st.markdown("##### 📋 Actionable Guidelines")
            for rec in recommendations:
                st.markdown(f"- {rec}")

